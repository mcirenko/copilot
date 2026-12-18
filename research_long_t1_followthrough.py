r"""
Dev vs. Lockbox Study: t+1 (+15s Follow-Through) Long Burst Trigger off 1m EMA 9
================================================================================

Tests the exact hypothesis discovered from the 261-day 1-second order-flow anatomy:
  - Bar `t` prints a 1-minute EMA 9 long bounce (`low` near 1m EMA9, green close > EMA9).
  - Instead of blindly entering at bar `t` close (proven negative EV across all slices),
    wait 15 seconds into bar `t+1` (`sec_end_et in (bar_end_et, bar_end_et + 15s]`) to
    verify whether aggressive buying continues (`t1_dlt_15s`, `es_t1_dlt_15s`, price hold)
    rather than flipping negative at `t+1` open.

Zero-Lookahead & Strict Validation Discipline (AGENTS.md §4):
  - Entry price = exact 1-second close at `t_entry = bar_end_et + 15s` (plus `+2s` latency check).
  - Triple-barrier SL / TP / Timeout evaluated on exact 1-second bars strictly AFTER `t_entry`
    (same-1s-bar SL tie-break priority, 0.50 pt / 2-tick slippage).
  - Dev (230 days: 2025-11-24..2026-10-15) vs. Lockbox (31 days: 2026-10-16..2026-11-27).
  - Reports EV(R), EV(ATR), TotATR, PF, AvgPts, and Top-1 Day concentration.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import duckdb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from intraday_levels import add_intraday_level_columns
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")
SLIPPAGE_PTS = 0.50


def summarize_trades(sub: pd.DataFrame, r_col: str, stop_atr: float) -> dict[str, float]:
    valid = sub.dropna(subset=[r_col])
    n = len(valid)
    if n == 0:
        return {
            "n": 0, "wr": np.nan, "ev_r": np.nan, "pf": np.nan,
            "ev_atr": np.nan, "tot_atr": 0.0, "avg_pts": np.nan, "top1_pct": np.nan,
        }
    r = valid[r_col].to_numpy(dtype=np.float64)
    atr_v = r * stop_atr
    pts_v = valid[r_col.replace("net_r", "net_pts")].to_numpy(dtype=np.float64)
    gw = r[r > 0].sum()
    gl = -r[r < 0].sum()
    tot_r = float(r.sum())
    day_sums = valid.groupby("trading_day")[r_col].sum()
    top1 = float(day_sums.max() / tot_r * 100.0) if (tot_r > 0 and len(day_sums) > 0) else np.nan
    return {
        "n": int(n),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "ev_r": round(float(r.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "ev_atr": round(float(atr_v.mean()), 4),
        "tot_atr": round(float(atr_v.sum()), 1),
        "avg_pts": round(float(pts_v.mean()), 2),
        "top1_pct": round(top1, 1) if np.isfinite(top1) else np.nan,
    }


def main() -> None:
    print("[1/4] Loading 261-day 1m features and identifying 1m EMA9 long-bounce anchors...")
    df = load_and_join_data()
    df, feat_cols = engineer_features(df)
    df, v3_cols = add_v3_features(df)
    df = add_intraday_level_columns(df)

    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df["mod"] = mod
    df = df[(mod >= 6 * 60) & (mod <= 15 * 60 + 40)].reset_index(drop=True)

    atr = df["atr_14"].clip(lower=0.25)
    df["bar_ret_atr"] = (df["close"] - df["open"]) / atr
    df["prior5_box_atr"] = (df["high"].shift(1).rolling(5).max() - df["low"].shift(1).rolling(5).min()) / atr
    df["breaks_prior5_hi"] = (df["close"] > df["high"].shift(1).rolling(5).max()).astype(float)
    df["above_vwap"] = (df["close"] > df["vwap"]).astype(float)

    touch = (
        (df["low"] <= df["ema9_1m"] + 0.20 * atr)
        & (df["low"] >= df["ema9_1m"] - 0.60 * atr)
        & (df["close"] > df["open"])
        & (df["close"] > df["ema9_1m"])
        & (df["atr_14"] >= 8.0)
    )
    raw_idxs = np.flatnonzero(touch.to_numpy())
    dedup = []
    last_i = -999
    for idx in raw_idxs:
        if idx - last_i >= 5:
            dedup.append(idx)
            last_i = idx

    ev = df.iloc[dedup].copy().reset_index(drop=True)
    ev["ev_id"] = np.arange(len(ev), dtype=np.int64)
    print(f"      Total 1m EMA9 bounce anchors across {ev['trading_day'].nunique()} days: {len(ev):,}")

    # =========================================================================
    # [2/4] Extract exact wall-clock +15s follow-through features (NQ + ES)
    #       AND exact 1-second forward barrier outcomes via DuckDB
    # =========================================================================
    print("[2/4] Extracting exact wall-clock +15s follow-through (NQ & ES) + 1s forward barriers via DuckDB...")
    pq_nq = str(DATA_DIR / "NQ_1s_micro.parquet").replace("\\", "/")
    pq_es = str(DATA_DIR / "ES_1s_micro.parquet").replace("\\", "/")

    anchors = ev[["ev_id", "trading_day", "bar_end_et", "close", "high", "atr_14"]].rename(
        columns={"close": "bar_t_close", "high": "bar_t_high"}
    )
    con = duckdb.connect()
    con.register("anc", anchors)

    # 2a. Wall-clock +0..+15s NQ follow-through features + +17s (+2s latency) entry price
    q_nq_ft = f"""
    WITH w15 AS (
        SELECT
            a.ev_id,
            a.bar_end_et,
            a.bar_t_close,
            a.bar_t_high,
            a.atr_14,
            m.sec_end_et,
            m.h, m.l, m.c,
            m.buy_v, m.sell_v, m.ntr, m.large_ntr, m.spread_mean
        FROM anc a
        JOIN '{pq_nq}' m
          ON m.trading_day = a.trading_day
         AND m.sec_end_et > a.bar_end_et
         AND m.sec_end_et <= a.bar_end_et + INTERVAL '17 seconds'
    ),
    agg15 AS (
        SELECT
            ev_id,
            SUM(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN buy_v - sell_v ELSE 0 END)
                / NULLIF(SUM(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN buy_v + sell_v ELSE 0 END), 0) AS t1_dlt_15s,
            SUM(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN buy_v + sell_v ELSE 0 END) AS t1_vol_15s,
            SUM(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN large_ntr ELSE 0 END) AS t1_lrg_15s,
            SUM(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN ntr ELSE 0 END) AS t1_ntr_15s,
            AVG(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN spread_mean END) AS t1_spd_15s,
            MAX(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN h END) AS t1_hi_15s,
            MIN(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN l END) AS t1_lo_15s,
            ARG_MAX(c, CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN sec_end_et END) AS entry_px_15s,
            ARG_MAX(c, sec_end_et) AS entry_px_17s,
            MAX(CASE WHEN sec_end_et <= bar_end_et + INTERVAL '15 seconds' THEN sec_end_et END) AS entry_ts_15s,
            MAX(sec_end_et) AS entry_ts_17s
        FROM w15
        GROUP BY ev_id
    )
    SELECT * FROM agg15
    """
    nq_ft = con.execute(q_nq_ft).df()

    # 2b. Wall-clock +0..+15s ES follow-through delta
    q_es_ft = f"""
    SELECT
        a.ev_id,
        SUM(m.buy_v - m.sell_v) / NULLIF(SUM(m.buy_v + m.sell_v), 0) AS es_t1_dlt_15s
    FROM anc a
    JOIN '{pq_es}' m
      ON m.trading_day = a.trading_day
     AND m.sec_end_et > a.bar_end_et
     AND m.sec_end_et <= a.bar_end_et + INTERVAL '15 seconds'
    GROUP BY a.ev_id
    """
    es_ft = con.execute(q_es_ft).df()

    ev = ev.merge(nq_ft, on="ev_id", how="inner").merge(es_ft, on="ev_id", how="left")
    ev = ev.dropna(subset=["entry_px_15s", "t1_dlt_15s"]).reset_index(drop=True)
    ev["t1_ret_15s_atr"] = (ev["entry_px_15s"] - ev["close"]) / ev["atr_14"].clip(lower=0.25)
    ev["t1_broke_hi"] = (ev["t1_hi_15s"] > ev["high"]).astype(float)
    ev["t1_hold_above_open"] = (ev["entry_px_15s"] > ev["close"]).astype(float)
    ev["t1_dlt_accel"] = ev["t1_dlt_15s"] - ev["nq_b_dlt_ratio_15s"].fillna(0.0)

    # 2c. Exact 1-second forward triple-barrier outcomes strictly AFTER bar_end_et + 15s (and +17s)
    #     Using 3 geometries:
    #       G1: 1.0 / 1.5 ATR, 15m (900s)
    #       G2: 1.5 / 2.0 ATR, 20m (1200s)
    #       G3: 1.5 / 2.5 ATR, 30m (1800s)
    ent_df = ev[["ev_id", "trading_day", "bar_end_et", "atr_14", "entry_px_15s", "entry_px_17s"]].copy()
    con.register("ent", ent_df)

    def _eval_1s_barrier(
        entry_col: str,
        offset_sec: int,
        horizon_sec: int,
        stop_atr: float,
        tgt_atr: float,
        prefix: str,
    ) -> pd.DataFrame:
        q = f"""
        WITH fwd AS (
            SELECT
                e.ev_id,
                e.{entry_col} AS entry_px,
                GREATEST({stop_atr} * e.atr_14, 0.25) AS stop_dist,
                e.{entry_col} - GREATEST({stop_atr} * e.atr_14, 0.25) AS stop_px,
                e.{entry_col} + ({tgt_atr} * e.atr_14) AS tgt_px,
                m.sec_end_et,
                m.h, m.l, m.c
            FROM ent e
            JOIN '{pq_nq}' m
              ON m.trading_day = e.trading_day
             AND m.sec_end_et > e.bar_end_et + INTERVAL '{offset_sec} seconds'
             AND m.sec_end_et <= e.bar_end_et + INTERVAL '{offset_sec + horizon_sec} seconds'
        ),
        hits AS (
            SELECT
                ev_id,
                ANY_VALUE(entry_px) AS entry_px,
                ANY_VALUE(stop_dist) AS stop_dist,
                MIN(CASE WHEN l <= stop_px THEN sec_end_et END) AS sl_ts,
                MIN(CASE WHEN h >= tgt_px THEN sec_end_et END) AS tp_ts,
                ARG_MAX(c, sec_end_et) AS last_c
            FROM fwd
            GROUP BY ev_id
        )
        SELECT
            ev_id,
            CASE
                WHEN sl_ts IS NOT NULL AND (tp_ts IS NULL OR sl_ts <= tp_ts)
                    THEN -1.0 - ({SLIPPAGE_PTS} / stop_dist)
                WHEN tp_ts IS NOT NULL
                    THEN ({tgt_atr / stop_atr}) - ({SLIPPAGE_PTS} / stop_dist)
                ELSE ((last_c - entry_px) / stop_dist) - ({SLIPPAGE_PTS} / stop_dist)
            END AS {prefix}_net_r,
            CASE
                WHEN sl_ts IS NOT NULL AND (tp_ts IS NULL OR sl_ts <= tp_ts)
                    THEN -stop_dist - {SLIPPAGE_PTS}
                WHEN tp_ts IS NOT NULL
                    THEN (stop_dist * {tgt_atr / stop_atr}) - {SLIPPAGE_PTS}
                ELSE (last_c - entry_px) - {SLIPPAGE_PTS}
            END AS {prefix}_net_pts
        FROM hits
        """
        return con.execute(q).df()

    g1 = _eval_1s_barrier("entry_px_15s", 15, 900, 1.0, 1.5, "g1_10_15")
    g2 = _eval_1s_barrier("entry_px_15s", 15, 1200, 1.5, 2.0, "g2_15_20")
    g3 = _eval_1s_barrier("entry_px_15s", 15, 1800, 1.5, 2.5, "g3_15_25")
    g2_lat = _eval_1s_barrier("entry_px_17s", 17, 1200, 1.5, 2.0, "g2_lat2s")
    ev = ev.merge(g1, on="ev_id", how="left").merge(g2, on="ev_id", how="left").merge(g3, on="ev_id", how="left").merge(g2_lat, on="ev_id", how="left")

    udays = sorted(ev["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])
    ev_dev = ev[ev["trading_day"].isin(dev_days)].reset_index(drop=True)
    ev_lkb = ev[ev["trading_day"].isin(lkb_days)].reset_index(drop=True)
    print(f"      1s-matched events: Dev={len(ev_dev):,} ({len(dev_days)}d) | Lockbox={len(ev_lkb):,} ({len(lkb_days)}d)")

    # =========================================================================
    # [3/4] Rule-Based Slice Matrix (Dev vs. Untouched 31-Day Lockbox)
    # =========================================================================
    print("\n[3/4] Rule-Based t+1 (+15s Follow-Through) Matrix — DEV vs. LOCKBOX:")
    slices = [
        ("ALL 1m EMA9 Bounces @ t+15s", lambda d: pd.Series(True, index=d.index)),
        ("FT1: t1_dlt_15s >= +0.08", lambda d: d["t1_dlt_15s"] >= 0.08),
        ("FT2: t1_dlt_15s >= +0.15", lambda d: d["t1_dlt_15s"] >= 0.15),
        ("FT3: t1_dlt_15s >= +0.25", lambda d: d["t1_dlt_15s"] >= 0.25),
        ("FT4: t1_dlt_15s >= +0.10 & Price Held (> bar t close)", lambda d: (d["t1_dlt_15s"] >= 0.10) & (d["t1_hold_above_open"] == 1)),
        ("FT5: t1_dlt_15s >= +0.10 & Modest Hold (0..0.40 ATR)", lambda d: (d["t1_dlt_15s"] >= 0.10) & (d["t1_ret_15s_atr"] > 0.0) & (d["t1_ret_15s_atr"] <= 0.40)),
        ("FT6: t1_dlt_15s >= +0.10 & Broke bar t High", lambda d: (d["t1_dlt_15s"] >= 0.10) & (d["t1_broke_hi"] == 1)),
        ("FT7: NQ+ES Follow (nq>=+0.10 & es>=+0.10)", lambda d: (d["t1_dlt_15s"] >= 0.10) & (d["es_t1_dlt_15s"] >= 0.10)),
        ("FT8: Delta Accel (t1_dlt >= +0.10 & accel > 0)", lambda d: (d["t1_dlt_15s"] >= 0.10) & (d["t1_dlt_accel"] > 0.0)),
        ("FT9: Low-Ext + 2m Up + NQ>ES + t1_dlt>=+0.10", lambda d: (d["t1_dlt_15s"] >= 0.10) & (d["ema9_slope10_2m"] > 0) & (d["dist_ema9_5m"] < 2.0) & (d["nq_minus_es_5"] > 0)),
        ("FT10: RTH + Low-Ext + 2m Up + t1_dlt>=+0.15", lambda d: (d["is_rth"] == 1) & (d["t1_dlt_15s"] >= 0.15) & (d["ema9_slope10_2m"] > 0) & (d["dist_ema9_5m"] < 2.0) & (d["vwap_z"] < 1.5)),
        ("FT11: Active Tape (ATR>=18, RTH) + t1_dlt>=+0.15", lambda d: (d["is_rth"] == 1) & (d["atr_14"] >= 18.0) & (d["t1_dlt_15s"] >= 0.15)),
        ("FT12: Vol Surge (t1_lrg_15s>=2) + t1_dlt>=+0.10", lambda d: (d["t1_lrg_15s"] >= 2) & (d["t1_dlt_15s"] >= 0.10)),
        ("CONTROL (NEGATIVE): t1_dlt_15s <= -0.10 (fade fail)", lambda d: d["t1_dlt_15s"] <= -0.10),
    ]

    for g_lbl, r_col, sl_atr in [
        ("1.0/1.5 ATR (15m)", "g1_10_15_net_r", 1.0),
        ("1.5/2.0 ATR (20m)", "g2_15_20_net_r", 1.5),
        ("1.5/2.5 ATR (30m)", "g3_15_25_net_r", 1.5),
    ]:
        print(f"\n  --- Geometry: {g_lbl} ---")
        rows = []
        for name, fn in slices:
            sd = summarize_trades(ev_dev[fn(ev_dev)], r_col, sl_atr)
            sl = summarize_trades(ev_lkb[fn(ev_lkb)], r_col, sl_atr)
            rows.append({
                "Slice": name,
                "DevN": sd["n"], "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevPF": sd["pf"],
                "LkbN": sl["n"], "LkbWR": sl["wr"], "LkbEV": sl["ev_r"], "LkbPF": sl["pf"],
                "LkbTotATR": sl["tot_atr"], "LkbAvgP": sl["avg_pts"], "Top1%": sl["top1_pct"],
            })
        print(pd.DataFrame(rows).to_string(index=False))

    # =========================================================================
    # [4/4] ML Filter on FT1 (`t1_dlt_15s >= +0.08`): Purged Dev OOF -> Lockbox
    # =========================================================================
    print("\n[4/4] Purged Dev OOF -> Single-Shot Lockbox ML Check (StdLogReg on t1_dlt_15s >= +0.08):")
    ml_feats = [
        "t1_dlt_15s", "t1_vol_15s", "t1_lrg_15s", "t1_ntr_15s", "t1_spd_15s",
        "t1_ret_15s_atr", "t1_broke_hi", "t1_hold_above_open", "t1_dlt_accel", "es_t1_dlt_15s",
        "atr_14", "atr_rel_30", "bar_ret_atr", "bar_range_atr", "close_pos_in_bar",
        "lower_wick_ratio", "prior5_box_atr", "breaks_prior5_hi",
        "ema_spread_1m", "ema_spread_2m", "ema_spread_5m",
        "ema9_slope10_1m", "ema9_slope10_2m", "ema9_slope10_5m",
        "dist_ema9_2m", "dist_ema9_5m", "above_vwap", "vwap_z", "vwap_z_slope5",
        "overlap_ratio_5", "overlap_ratio_15", "er_5", "er_10",
        "nq_m_delta_ratio_1m", "nq_m_delta_ratio_5m", "nq_m_delta_ratio_15m",
        "nq_b_dlt_ratio_15s", "es_b_dlt_ratio_30s", "ym_m_delta_ratio_15m",
        "nq_minus_es_5", "nq_minus_es_burst_15s", "idx_align_5m", "is_rth", "mod",
    ]
    ml_feats = [c for c in ml_feats if c in ev.columns]

    sub_dev = ev_dev[ev_dev["t1_dlt_15s"] >= 0.08].reset_index(drop=True)
    sub_lkb = ev_lkb[ev_lkb["t1_dlt_15s"] >= 0.08].reset_index(drop=True)

    ml_rows = []
    for g_lbl, r_col, sl_atr, lat_col in [
        ("1.0/1.5 (15m)", "g1_10_15_net_r", 1.0, None),
        ("1.5/2.0 (20m)", "g2_15_20_net_r", 1.5, "g2_lat2s_net_r"),
        ("1.5/2.5 (30m)", "g3_15_25_net_r", 1.5, None),
    ]:
        d_ok = sub_dev.dropna(subset=[r_col]).reset_index(drop=True)
        l_ok = sub_lkb.dropna(subset=[r_col]).reset_index(drop=True)
        X_d = d_ok[ml_feats].replace([np.inf, -np.inf], np.nan)
        X_l = l_ok[ml_feats].replace([np.inf, -np.inf], np.nan)
        y_d = (d_ok[r_col].to_numpy() > 0).astype(int)

        dd = sorted(d_ok["trading_day"].unique())
        bounds = np.linspace(0, len(dd), 7, dtype=int)
        oof = np.full(len(d_ok), np.nan)
        for f in range(1, 6):
            tr_m = d_ok["trading_day"].isin(set(dd[:max(1, bounds[f] - 1)])).to_numpy()
            va_m = d_ok["trading_day"].isin(set(dd[bounds[f]:bounds[f + 1]])).to_numpy()
            if tr_m.sum() < 150 or va_m.sum() == 0:
                continue
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.02, max_iter=300, class_weight="balanced")),
            ])
            pipe.fit(X_d.loc[tr_m], y_d[tr_m])
            oof[va_m] = pipe.predict_proba(X_d.loc[va_m])[:, 1]

        v_oof = np.isfinite(oof)
        final_p = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.02, max_iter=300, class_weight="balanced")),
        ])
        final_p.fit(X_d, y_d)
        p_lkb = final_p.predict_proba(X_l)[:, 1]

        for q_lbl, q in [("p75", 0.75), ("p80", 0.80), ("p85", 0.85)]:
            thr = float(np.nanquantile(oof[v_oof], q))
            sd = summarize_trades(d_ok[v_oof & (oof >= thr)], r_col, sl_atr)
            sl = summarize_trades(l_ok[p_lkb >= thr], r_col, sl_atr)
            lat_ev = np.nan
            if lat_col is not None and (p_lkb >= thr).sum() > 0:
                lat_ev = summarize_trades(l_ok[p_lkb >= thr], lat_col, sl_atr)["ev_r"]
            ml_rows.append({
                "Geom": g_lbl, "Tier": q_lbl,
                "DevN": sd["n"], "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevPF": sd["pf"],
                "LkbN": sl["n"], "LkbWR": sl["wr"], "LkbEV": sl["ev_r"], "LkbPF": sl["pf"],
                "Lkb+2sEV": lat_ev, "LkbTotATR": sl["tot_atr"], "Top1%": sl["top1_pct"],
            })
    print(pd.DataFrame(ml_rows).to_string(index=False))


if __name__ == "__main__":
    main()
