r"""
Deep-Dive Follow-Up: 1m EMA 9 Long Bursts — Wider Geometries, ML Predictability (Dev vs Lockbox),
and Exact 1-Second Intrabar Order-Flow Trajectory (-60s .. +60s)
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
from research_long_ema9_bursts import compute_forward_outcomes, summarize_slice
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")


def main() -> None:
    print("[1/3] Loading 261-day dataset & testing wider SL/TP geometries + 15m/30m/45m horizons...")
    df = load_and_join_data()
    df, feat_cols = engineer_features(df)
    df, v3_cols = add_v3_features(df)
    df = add_intraday_level_columns(df)

    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df["mod"] = mod
    df = df[(mod >= 6 * 60) & (mod <= 15 * 60 + 45)].reset_index(drop=True)

    atr = df["atr_14"].clip(lower=0.25)
    df["bar_ret_atr"] = (df["close"] - df["open"]) / atr
    df["prior5_box_atr"] = (df["high"].shift(1).rolling(5).max() - df["low"].shift(1).rolling(5).min()) / atr
    df["breaks_prior5_hi"] = (df["close"] > df["high"].shift(1).rolling(5).max()).astype(float)
    df["above_vwap"] = (df["close"] > df["vwap"]).astype(float)
    df["dist_onh_atr"] = (df["lvl_onh"] - df["close"]) / atr
    df["dist_ibh_atr"] = (df["lvl_ibh"] - df["close"]) / atr
    df["dist_pdh_atr"] = (df["lvl_eth_pdh"] - df["close"]) / atr

    touch_1m_ema9 = (
        (df["low"] <= df["ema9_1m"] + 0.20 * atr)
        & (df["low"] >= df["ema9_1m"] - 0.60 * atr)
        & (df["close"] > df["open"])
        & (df["close"] > df["ema9_1m"])
        & (df["atr_14"] >= 8.0)
    )
    raw_idxs = np.flatnonzero(touch_1m_ema9.to_numpy())
    dedup_mask = np.zeros(len(df), dtype=bool)
    last_i = -999
    for idx in raw_idxs:
        if idx - last_i >= 5:
            dedup_mask[idx] = True
            last_i = idx

    udays = sorted(df["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])

    geoms = [
        ("1.0/1.5 (10m)", 10, 1.0, 1.5),
        ("1.5/1.5 (15m)", 15, 1.5, 1.5),
        ("1.5/2.0 (20m)", 20, 1.5, 2.0),
        ("1.5/2.5 (30m)", 30, 1.5, 2.5),
        ("1.5/3.0 (45m)", 45, 1.5, 3.0),
        ("2.0/3.0 (45m)", 45, 2.0, 3.0),
    ]

    # Collect numeric ML features available on df
    ml_feats = sorted(set(
        [c for c in (feat_cols + v3_cols) if c in df.columns]
        + ["bar_ret_atr", "prior5_box_atr", "breaks_prior5_hi", "above_vwap",
           "dist_onh_atr", "dist_ibh_atr", "dist_pdh_atr", "mod"]
    ))
    ml_feats = [c for c in ml_feats if pd.api.types.is_numeric_dtype(df[c])]

    print(f"      ML feature pool: {len(ml_feats)} numeric features")
    geom_rows = []
    for gname, hor, sl, tp in geoms:
        fwd = compute_forward_outcomes(df, horizon_bars=hor, stop_atr=sl, target_atr=tp)
        ev = df[dedup_mask].copy()
        ev["net_r_tb"] = fwd.loc[dedup_mask, "net_r_tb"].values
        ev["net_pts_tb"] = fwd.loc[dedup_mask, "net_pts_tb"].values
        ev["fwd_mfe_pts"] = fwd.loc[dedup_mask, "fwd_mfe_pts"].values
        ev = ev.dropna(subset=["net_r_tb"]).reset_index(drop=True)

        d_sub = ev[ev["trading_day"].isin(dev_days)].reset_index(drop=True)
        l_sub = ev[ev["trading_day"].isin(lkb_days)].reset_index(drop=True)
        sd_all = summarize_slice(d_sub)
        sl_all = summarize_slice(l_sub)

        # Purged chronological OOF on Dev -> single-shot Lockbox p85 check
        X_dev = d_sub[ml_feats].replace([np.inf, -np.inf], np.nan)
        X_lkb = l_sub[ml_feats].replace([np.inf, -np.inf], np.nan)
        y_dev = (d_sub["net_r_tb"].to_numpy() > 0).astype(int)

        d_days = sorted(d_sub["trading_day"].unique())
        bounds = np.linspace(0, len(d_days), 7, dtype=int)
        oof = np.full(len(d_sub), np.nan)
        for f in range(1, 6):
            tr_m = d_sub["trading_day"].isin(set(d_days[:max(1, bounds[f] - 1)])).to_numpy()
            va_m = d_sub["trading_day"].isin(set(d_days[bounds[f]:bounds[f + 1]])).to_numpy()
            if tr_m.sum() < 200 or va_m.sum() == 0:
                continue
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.01, max_iter=300, class_weight="balanced")),
            ])
            pipe.fit(X_dev.loc[tr_m], y_dev[tr_m])
            oof[va_m] = pipe.predict_proba(X_dev.loc[va_m])[:, 1]

        valid_oof = np.isfinite(oof)
        thr85 = float(np.nanquantile(oof[valid_oof], 0.85))
        sd85 = summarize_slice(d_sub[valid_oof & (oof >= thr85)])

        final_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.01, max_iter=300, class_weight="balanced")),
        ])
        final_pipe.fit(X_dev, y_dev)
        p_lkb = final_pipe.predict_proba(X_lkb)[:, 1]
        sl85 = summarize_slice(l_sub[p_lkb >= thr85])

        geom_rows.append({
            "Geometry": gname,
            "DevAll_EV": sd_all["ev_r"], "LkbAll_EV": sl_all["ev_r"],
            "DevP85_N": sd85["n"], "DevP85_EV": sd85["ev_r"],
            "LkbP85_N": sl85["n"], "LkbP85_WR": sl85["wr"],
            "LkbP85_EV": sl85["ev_r"], "LkbP85_PF": sl85["pf"], "LkbP85_Pts": sl85["avg_pts"],
        })

        # Print top positive & negative weights for 1.5/2.5 (30m)
        if gname == "1.5/2.5 (30m)":
            coefs = final_pipe.named_steps["clf"].coef_.ravel()
            order = np.argsort(coefs)
            print("\n      [Top Negative Coefs for 1m EMA9 Long Continuation (1.5/2.5 30m) — What KILLS it]:")
            for idx in order[:8]:
                print(f"        {ml_feats[idx]:30s} coef={coefs[idx]:+.4f}")
            print("      [Top Positive Coefs for 1m EMA9 Long Continuation (1.5/2.5 30m) — What HELPS it]:")
            for idx in order[-8:][::-1]:
                print(f"        {ml_feats[idx]:30s} coef={coefs[idx]:+.4f}")

    print("\n[2/3] Geometry & ML Filter Matrix (1m EMA9 Long Bounces, Dev OOF vs Untouched Lockbox):")
    print(pd.DataFrame(geom_rows).to_string(index=False))

    # =========================================================================
    # STUDY E: 1-SECOND INTRABAR ORDER-FLOW ANATOMY (-60s .. +60s) on Lockbox
    #          Comparing Big Bursts (fwd 5m MFE >= 30p, MAE <= 0.75 ATR) vs.
    #          Immediate Reversals (SL HIT within 5m) on exact 1-second tape!
    # =========================================================================
    print("\n[3/3] 1-Second Intrabar Order-Flow Anatomy (-60s .. +60s around Bounce Bar t) on NQ_1s_micro.parquet:")
    fwd5 = compute_forward_outcomes(df, horizon_bars=5, stop_atr=1.0, target_atr=1.5)
    ev5 = df[dedup_mask].copy()
    ev5["fwd_mfe_pts"] = fwd5.loc[dedup_mask, "fwd_mfe_pts"].values
    ev5["fwd_mae_atr"] = fwd5.loc[dedup_mask, "fwd_mae_atr"].values
    ev5["fwd_ret_5m_pts"] = fwd5.loc[dedup_mask, "fwd_ret_5m_pts"].values
    ev5["net_r_tb"] = fwd5.loc[dedup_mask, "net_r_tb"].values

    # Use last 60 days where NQ_1s_micro.parquet has full 1s coverage
    pq_1s = str(DATA_DIR / "NQ_1s_micro.parquet").replace("\\", "/")
    con = duckdb.connect()
    d_range = con.execute(f"SELECT MIN(sec_end_et), MAX(sec_end_et) FROM '{pq_1s}'").fetchall()[0]
    print(f"      NQ_1s_micro.parquet coverage: {d_range[0]} .. {d_range[1]}")

    # Filter events inside 1s coverage (last 40 days for fast exact query)
    sample_days = sorted(ev5["trading_day"].unique())[-45:]
    ev_s = ev5[ev5["trading_day"].isin(sample_days)].copy()
    ev_s["is_burst"] = (
        (ev_s["fwd_mfe_pts"] >= 30.0) & (ev_s["fwd_mae_atr"] <= 0.75) & (ev_s["fwd_ret_5m_pts"] >= 20.0)
    )
    ev_s["is_fail"] = ev_s["net_r_tb"] <= -1.0
    anchors = ev_s[ev_s["is_burst"] | ev_s["is_fail"]][["bar_end_et", "is_burst", "atr_14"]].copy()
    # bar_end_et is end of bar t; bar t spans [bar_end_et - 60s, bar_end_et]
    anchors["t0_start"] = anchors["bar_end_et"] - pd.Timedelta(seconds=60)
    print(f"      Matched sample anchors (last 45d): Big Bursts={int(anchors['is_burst'].sum())} | Fast SL Fails={int((~anchors['is_burst']).sum())}")

    con.register("anchors_df", anchors)
    q = f"""
    WITH joined AS (
        SELECT
            a.is_burst,
            CAST(FLOOR(EXTRACT(EPOCH FROM (m.sec_end_et - a.t0_start)) / 15.0) * 15 AS INTEGER) AS bin_s,
            m.buy_v,
            m.sell_v,
            m.ntr,
            m.large_ntr,
            m.max_sz,
            m.spread_mean
        FROM anchors_df a
        JOIN '{pq_1s}' m
          ON m.sec_end_et > a.t0_start - INTERVAL '60 seconds'
         AND m.sec_end_et <= a.t0_start + INTERVAL '120 seconds'
    )
    SELECT
        bin_s,
        is_burst,
        COUNT(*) AS sec_rows,
        ROUND(SUM(buy_v - sell_v) / NULLIF(SUM(buy_v + sell_v), 0), 4) AS dlt_ratio,
        ROUND(AVG(buy_v + sell_v), 2) AS avg_vol_per_s,
        ROUND(AVG(ntr), 2) AS avg_ntr_per_s,
        ROUND(AVG(large_ntr), 3) AS avg_lrg_per_s,
        ROUND(AVG(max_sz), 2) AS avg_max_sz,
        ROUND(AVG(spread_mean), 3) AS avg_spread
    FROM joined
    WHERE bin_s BETWEEN -60 AND 105
    GROUP BY bin_s, is_burst
    ORDER BY bin_s, is_burst DESC
    """
    res_1s = con.execute(q).df()
    piv_rows = []
    for b in sorted(res_1s["bin_s"].unique()):
        wb = res_1s[(res_1s["bin_s"] == b) & (res_1s["is_burst"] == True)]
        lb = res_1s[(res_1s["bin_s"] == b) & (res_1s["is_burst"] == False)]
        if wb.empty or lb.empty:
            continue
        w, l = wb.iloc[0], lb.iloc[0]
        phase = "PRE (t-1)" if b < 0 else ("BOUNCE (bar t)" if b < 60 else "FOLLOW (t+1)")
        piv_rows.append({
            "Window_s": f"{b:+4d}..{b+15:+4d}s",
            "Phase": phase,
            "Burst_Dlt": w["dlt_ratio"], "Fail_Dlt": l["dlt_ratio"],
            "Burst_Vol/s": w["avg_vol_per_s"], "Fail_Vol/s": l["avg_vol_per_s"],
            "Burst_Lrg/s": w["avg_lrg_per_s"], "Fail_Lrg/s": l["avg_lrg_per_s"],
            "Burst_MaxSz": w["avg_max_sz"], "Fail_MaxSz": l["avg_max_sz"],
            "Burst_Spd": w["avg_spread"], "Fail_Spd": l["avg_spread"],
        })
    print(pd.DataFrame(piv_rows).to_string(index=False))


if __name__ == "__main__":
    main()
