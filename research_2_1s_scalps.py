r"""
Feruza Phase 6 — #2 Exact 1-Second Intrabar Scalp Backtest & EMA 9 ML Discovery
===============================================================================

Fixes:
  * Converts timestamps to integer Unix seconds (immune to us/ms/ns Parquet units),
    ensuring exact 180s cooldown and 900s (15m) scalp horizon.
  * Reports exact date overlap between 1m and 1s files and aligns Dev/Lockbox
    cleanly without data leakage.

Usage:
  python research_2_1s_scalps.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from research_voice_hypotheses import build_features, load_nq_1m

warnings.filterwarnings("ignore", category=UserWarning)

FRICTION_PTS = 0.75
HORIZON_SEC = 900       # 15-minute scalp horizon
COOLDOWN_SEC = 180      # 3-minute cooldown between same-trigger entries

GEOMETRIES = [
    ("0.5/0.5", 0.5, 0.5),
    ("0.5/0.75", 0.5, 0.75),
    ("0.75/0.75", 0.75, 0.75),
    ("0.75/1.0", 0.75, 1.0),
]


def to_unix_seconds(series_dt: pd.Series) -> np.ndarray:
    r"""Unit-proof conversion from tz-aware Datetime Series to int64 Unix seconds."""
    utc = series_dt.dt.tz_convert("UTC")
    return ((utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)


def summarize_r(r_vals: np.ndarray) -> dict[str, float]:
    if len(r_vals) == 0:
        return {"n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan}
    gw = r_vals[r_vals > 0].sum()
    gl = -r_vals[r_vals < 0].sum()
    return {
        "n": int(len(r_vals)),
        "win_pct": round(100.0 * (r_vals > 0).mean(), 1),
        "ev_r": round(float(r_vals.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
    }


def resolve_1s_geometries(
    i: int,
    side: int,
    c: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    ts_sec: np.ndarray,
    atr: float,
) -> dict[str, float]:
    r"""Resolve exact 1-second SL/TP hit order over the next 900 seconds."""
    entry = float(c[i])
    end_sec = ts_sec[i] + HORIZON_SEC
    j_end = int(np.searchsorted(ts_sec, end_sec, side="right"))
    if j_end <= i + 1:
        return {}

    fut_h = h[i + 1:j_end]
    fut_l = l[i + 1:j_end]
    last_c = float(c[j_end - 1])

    out = {}
    for gname, s_atr, t_atr in GEOMETRIES:
        risk = s_atr * atr
        reward = t_atr * atr
        if risk <= 0.25:
            out[gname] = np.nan
            continue

        if side == 1:
            sl_hits = np.flatnonzero(fut_l <= entry - risk)
            tp_hits = np.flatnonzero(fut_h >= entry + reward)
        else:
            sl_hits = np.flatnonzero(fut_h >= entry + risk)
            tp_hits = np.flatnonzero(fut_l <= entry - reward)

        sl_i = int(sl_hits[0]) if len(sl_hits) else 999999
        tp_i = int(tp_hits[0]) if len(tp_hits) else 999999

        if sl_i == 999999 and tp_i == 999999:
            pnl = (last_c - entry) * side
        elif sl_i <= tp_i:
            pnl = -risk
        else:
            pnl = reward

        out[gname] = (pnl - FRICTION_PTS) / risk
    return out


def main():
    p1m = Path("data/NQ_1min_features.parquet")
    p1s = Path("data/NQ_1s_micro.parquet")

    print("[1/3] Building zero-lookahead 1-minute structural levels...")
    df_1m = build_features(load_nq_1m(p1m))
    lvl_cols = [
        "atr_14", "ema9_1m", "ema20_1m", "ema9_2m", "ema20_2m", "ema9_5m", "ema20_5m",
        "bear_stack", "bull_stack", "bear_1m2m", "bull_1m2m", "in_5m_sma54_chop",
        "vwap", "vwap_std", "vwap_z", "rsi_14", "bull_rsi_div_recent", "bear_rsi_div_recent",
        "er_10", "is_open_buffer", "atr_used_pct", "datr_80_lo", "datr_80_hi", "datr_100_lo", "datr_100_hi",
    ]
    df_lvl = df_1m[lvl_cols].reset_index().rename(columns={df_1m.index.name or "index": "bar_end_et"})
    df_lvl["bar_end_et"] = pd.to_datetime(df_lvl["bar_end_et"])
    df_lvl = df_lvl.sort_values("bar_end_et")

    print("[2/3] Loading 1-second microstructure columns from NQ_1s_micro.parquet...")
    use_cols = ["sec_end_et", "trading_day", "o", "h", "l", "c", "v", "buy_v", "sell_v", "large_ntr"]
    df_1s = pd.read_parquet(p1s, columns=use_cols)
    ts1 = pd.DatetimeIndex(pd.to_datetime(df_1s["sec_end_et"]))
    ts1 = ts1.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts1.tz is None else ts1.tz_convert("America/New_York")
    df_1s["sec_end_et"] = ts1
    df_1s = df_1s[~df_1s["sec_end_et"].isna()]

    hhmm = df_1s["sec_end_et"].dt.hour * 100 + df_1s["sec_end_et"].dt.minute
    df_1s = df_1s[(hhmm >= 555) & (hhmm <= 1605)].sort_values("sec_end_et")
    print(f"[2/3] Active-hours 1s rows: {len(df_1s):,} | "
          f"{df_1s['sec_end_et'].iloc[0]} -> {df_1s['sec_end_et'].iloc[-1]} | "
          f"dtype: {df_1s['sec_end_et'].dtype}")

    # Align merge_asof datetime resolution explicitly
    df_lvl["bar_end_et"] = df_lvl["bar_end_et"].astype(df_1s["sec_end_et"].dtype)

    print("[3/3] Scanning day-by-day for 1s intrabar touches & exact SL/TP outcomes...")
    events: list[dict] = []

    for _, grp in df_1s.groupby("trading_day", sort=True):
        if len(grp) < 120:
            continue
        grp = grp.sort_values("sec_end_et").reset_index(drop=True)
        t_start = grp["sec_end_et"].iloc[0] - pd.Timedelta(minutes=5)
        t_end = grp["sec_end_et"].iloc[-1]

        lvl_slice = df_lvl[(df_lvl["bar_end_et"] >= t_start) & (df_lvl["bar_end_et"] <= t_end)]
        if lvl_slice.empty:
            continue

        m = pd.merge_asof(
            grp, lvl_slice, left_on="sec_end_et", right_on="bar_end_et",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta(minutes=3),
        )
        m = m.dropna(subset=["atr_14", "ema9_1m"]).reset_index(drop=True)
        if len(m) < 60:
            continue

        dlt = (m["buy_v"].values - m["sell_v"].values).astype(np.float32)
        tot = (m["buy_v"].values + m["sell_v"].values).astype(np.float32)
        lrg = m["large_ntr"].values.astype(np.float32)

        s_dlt = pd.Series(dlt)
        s_tot = pd.Series(tot)
        dlt_5s = (s_dlt.rolling(5, min_periods=1).sum() / s_tot.rolling(5, min_periods=1).sum().replace(0, np.nan)).fillna(0.0).values
        dlt_15s = (s_dlt.rolling(15, min_periods=1).sum() / s_tot.rolling(15, min_periods=1).sum().replace(0, np.nan)).fillna(0.0).values
        dlt_60s = (s_dlt.rolling(60, min_periods=1).sum() / s_tot.rolling(60, min_periods=1).sum().replace(0, np.nan)).fillna(0.0).values
        lrg_15s = pd.Series(lrg).rolling(15, min_periods=1).sum().values

        o = m["o"].values
        h = m["h"].values
        l = m["l"].values
        c = m["c"].values
        atr = m["atr_14"].values
        ema9 = m["ema9_1m"].values
        ema20 = m["ema20_1m"].values
        ts_sec = to_unix_seconds(m["sec_end_et"])
        hhmm_m = (m["sec_end_et"].dt.hour * 100 + m["sec_end_et"].dt.minute).values
        in_entry_win = (hhmm_m >= 600) & (hhmm_m <= 1545)
        tday_str = (m["sec_end_et"].iloc[0] + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")

        triggers = [
            (
                "1s_Short_EMA9_Touch_BearStack", -1,
                in_entry_win & (m["bear_stack"].values == 1) &
                (h >= ema9 - 0.10 * atr) & (c <= ema9 + 0.05 * atr) &
                (dlt_5s <= -0.15) & (c < o),
            ),
            (
                "1s_Short_EMA9_Touch_Any1m2m", -1,
                in_entry_win & (m["bear_1m2m"].values == 1) &
                (h >= ema9 - 0.10 * atr) & (c <= ema9 + 0.05 * atr) &
                (dlt_5s <= -0.15) & (c < o),
            ),
            (
                "1s_Short_EMA20_Touch_BearStack", -1,
                in_entry_win & (m["bear_stack"].values == 1) &
                (h >= ema20 - 0.10 * atr) & (c <= ema20 + 0.05 * atr) &
                (dlt_5s <= -0.15) & (c < o),
            ),
            (
                "1s_Long_EMA9_Touch_BullStack", 1,
                in_entry_win & (m["bull_stack"].values == 1) &
                (l <= ema9 + 0.10 * atr) & (c >= ema9 - 0.05 * atr) &
                (dlt_5s >= 0.15) & (c > o),
            ),
            (
                "1s_Long_DATR100_Lo_Sweep", 1,
                in_entry_win & np.isfinite(m["datr_100_lo"].values) &
                (l <= m["datr_100_lo"].values + 0.10 * atr) & (c > m["datr_100_lo"].values) &
                (dlt_15s >= 0.10),
            ),
            (
                "1s_Short_DATR100_Hi_Sweep", -1,
                in_entry_win & np.isfinite(m["datr_100_hi"].values) &
                (h >= m["datr_100_hi"].values - 0.10 * atr) & (c < m["datr_100_hi"].values) &
                (dlt_15s <= -0.10),
            ),
            (
                "1s_Long_DATR80_Lo_Sweep", 1,
                in_entry_win & np.isfinite(m["datr_80_lo"].values) &
                (l <= m["datr_80_lo"].values + 0.10 * atr) & (c > m["datr_80_lo"].values) &
                (dlt_15s >= 0.10),
            ),
            (
                "1s_Short_DATR80_Hi_Sweep", -1,
                in_entry_win & np.isfinite(m["datr_80_hi"].values) &
                (h >= m["datr_80_hi"].values - 0.10 * atr) & (c < m["datr_80_hi"].values) &
                (dlt_15s <= -0.10),
            ),
        ]

        for trig_name, side, mask in triggers:
            hits = np.flatnonzero(mask)
            last_sec = -1
            for i in hits:
                if last_sec > 0 and (ts_sec[i] - last_sec) < COOLDOWN_SEC:
                    continue
                res = resolve_1s_geometries(i, side, c, h, l, ts_sec, float(atr[i]))
                if not res:
                    continue
                last_sec = int(ts_sec[i])
                events.append({
                    "trigger": trig_name,
                    "side": side,
                    "tday": tday_str,
                    "dlt_5s": float(dlt_5s[i]),
                    "dlt_15s": float(dlt_15s[i]),
                    "dlt_60s": float(dlt_60s[i]),
                    "lrg_15s": float(lrg_15s[i]),
                    "atr_14": float(atr[i]),
                    "er_10": float(m["er_10"].iloc[i]),
                    "rsi_14": float(m["rsi_14"].iloc[i]),
                    "vwap_std": float(m["vwap_std"].iloc[i]),
                    "vwap_z": float(m["vwap_z"].iloc[i]),
                    "atr_used_pct": float(m["atr_used_pct"].iloc[i]),
                    "in_5m_sma54_chop": float(m["in_5m_sma54_chop"].iloc[i]),
                    "is_open_buffer": float(m["is_open_buffer"].iloc[i]),
                    "bull_rsi_div_recent": float(m["bull_rsi_div_recent"].iloc[i]),
                    "bear_rsi_div_recent": float(m["bear_rsi_div_recent"].iloc[i]),
                    "ema_spread_1m_atr": float((ema9[i] - ema20[i]) / atr[i]),
                    "ema_spread_5m_atr": float((m["ema9_5m"].iloc[i] - m["ema20_5m"].iloc[i]) / atr[i]),
                    **res,
                })

    ev_df = pd.DataFrame(events)
    if ev_df.empty:
        print("No 1-second events triggered.")
        return

    # 75/25 chronological split across the ACTUAL 1-second overlap days
    all_1s_days = sorted(ev_df["tday"].unique())
    split_idx = int(len(all_1s_days) * 0.75)
    dev_days = set(all_1s_days[:split_idx])
    lkb_days = set(all_1s_days[split_idx:])
    print(f"[1s Split] Total 1s days: {len(all_1s_days)} | "
          f"Dev: {len(dev_days)} ({all_1s_days[0]}..{all_1s_days[split_idx-1]}) | "
          f"Lockbox: {len(lkb_days)} ({all_1s_days[split_idx]}..{all_1s_days[-1]})")

    print("\n" + "=" * 100)
    print("EXACT 1-SECOND INTRABAR SCALP RESULTS (Dev 75% vs. Untouched Lockbox 25%)")
    print("=" * 100)
    rows = []
    for trig in ev_df["trigger"].unique():
        sub = ev_df[ev_df["trigger"] == trig]
        d_sub = sub[sub["tday"].isin(dev_days)]
        l_sub = sub[sub["tday"].isin(lkb_days)]
        for gname, _, _ in GEOMETRIES:
            ds = summarize_r(d_sub[gname].dropna().values)
            ls = summarize_r(l_sub[gname].dropna().values)
            rows.append({
                "Trigger": trig, "Geom": gname,
                "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_PF": ds["pf"],
                "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"],
            })
    rep = pd.DataFrame(rows)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.width", 160)
    print(rep.to_string(index=False))

    ml_cols = [
        "dlt_5s", "dlt_15s", "dlt_60s", "lrg_15s", "atr_14", "er_10", "rsi_14",
        "vwap_std", "vwap_z", "atr_used_pct", "in_5m_sma54_chop", "is_open_buffer",
        "bull_rsi_div_recent", "bear_rsi_div_recent", "ema_spread_1m_atr", "ema_spread_5m_atr",
    ]
    for trig in ("1s_Short_EMA9_Touch_BearStack", "1s_Long_EMA9_Touch_BullStack", "1s_Short_EMA20_Touch_BearStack"):
        sub = ev_df[ev_df["trigger"] == trig].dropna(subset=["0.75/0.75"]).reset_index(drop=True)
        d_sub = sub[sub["tday"].isin(dev_days)].reset_index(drop=True)
        l_sub = sub[sub["tday"].isin(lkb_days)].reset_index(drop=True)
        if len(d_sub) < 120 or len(l_sub) < 30:
            continue

        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=500, class_weight="balanced")),
        ])
        udays = sorted(d_sub["tday"].unique())
        bounds = np.linspace(0, len(udays), 7, dtype=int)
        oof = np.full(len(d_sub), np.nan)
        y_dev = (d_sub["0.75/0.75"].values > 0).astype(int)
        for f in range(1, 6):
            tr_m = d_sub["tday"].isin(set(udays[:max(1, bounds[f] - 1)])).values
            va_m = d_sub["tday"].isin(set(udays[bounds[f]:bounds[f + 1]])).values
            if tr_m.sum() < 40 or va_m.sum() == 0:
                continue
            pipe.fit(d_sub.loc[tr_m, ml_cols], y_dev[tr_m])
            oof[va_m] = pipe.predict_proba(d_sub.loc[va_m, ml_cols])[:, 1]

        pipe.fit(d_sub[ml_cols], y_dev)
        lkb_p = pipe.predict_proba(l_sub[ml_cols])[:, 1]

        print(f"\n=== ML Condition Filter on {trig} (0.75/0.75 ATR Scalp) ===")
        t_rows = []
        valid_oof = np.isfinite(oof)
        for tag, q in [("All", 0.0), ("Top 30% (p70)", 0.70), ("Top 20% (p80)", 0.80), ("Top 15% (p85)", 0.85)]:
            thr = -1.0 if q == 0.0 else float(np.nanquantile(oof[valid_oof], q))
            ds = summarize_r(d_sub.loc[valid_oof & (oof >= thr), "0.75/0.75"].values)
            ls = summarize_r(l_sub.loc[lkb_p >= thr, "0.75/0.75"].values)
            t_rows.append({
                "Tier": tag, "Thr": round(thr, 3),
                "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_PF": ds["pf"],
                "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"],
            })
        print(pd.DataFrame(t_rows).to_string(index=False))
        coefs = pipe.named_steps["clf"].coef_[0]
        order = np.argsort(np.abs(coefs))[::-1][:8]
        print("Top EMA9 Scalp Drivers:", ", ".join(f"{ml_cols[k]} ({coefs[k]:+.3f})" for k in order))

    out_csv = Path("data/scalps_1s_report.csv")
    rep.to_csv(out_csv, index=False)
    print(f"\n[Saved] {out_csv}")


if __name__ == "__main__":
    main()