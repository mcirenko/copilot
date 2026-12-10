r"""
Feruza Phase 6 — Task #2B: Execution Cadence (1s vs 15s vs 1m) & Reaction-Delay Stress Test
===========================================================================================

Compares three execution cadences for `Short EMA9 Pullback (BearStack + TransitionBear)`
on the exact same 3-index 120-day overlap (06:00–16:00 ET, 1.0 / 1.5 ATR, 20m horizon):
  1. 1-Second Intrabar Touch  (evaluated at 0s, +2s, and +4s reaction delay)
  2. 15-Second Closed Bar     (evaluated at 0s, +2s, and +4s reaction delay)
  3. 1-Minute Closed Bar      (evaluated at 0s, +2s, and +4s reaction delay)

All three cadences:
  * Reference the PRIOR closed 1m EMA 9 (zero lookahead; avoids retroactive EMA drag).
  * Use exact 1-second SL/TP hit resolution and 0.75-pt round-trip friction.
  * Report average adverse price drift (in points) during +2s and +4s reaction delays.
  * Report % of p85 alerts occurring in `TransitionBear` (zero overlap with `short_fb_stop1.0`).

Usage:
  python research_task2b_latency_and_tf.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from research_task2_1s_transition_ema9 import build_1m_context, summarize_r, to_unix_seconds

warnings.filterwarnings("ignore", category=UserWarning)

FRICTION_PTS = 0.75
HORIZON_SEC = 1200
COOLDOWN_SEC = 180
STOP_ATR = 1.0
TARGET_ATR = 1.5
DELAYS = (0, 2, 4)

ML_COLS = [
    "dlt_5s", "dlt_15s", "dlt_60s", "lrg_15s", "atr_14",
    "is_transition_bear", "in_5m_sma54_chop", "res_confluence",
    "vwap_std", "vwap_z", "rsi_14", "bull_rsi_div_recent", "er_10",
    "is_open_buffer", "is_rth", "min_from_open", "atr_used_pct",
    "ema_spread_1m_atr", "ema_spread_2m_atr", "ema_spread_5m_atr", "ema_spread_5m_chg5",
    "dist_ema9_5m", "es_dist_ema9_5m", "es_ema_spread_5m", "ym_dist_ema9_5m", "ym_ema_spread_5m",
    "nq_minus_es_5", "idx_align_5m", "es_b_dlt_ratio_15s", "es_m_delta_ratio_5m",
    "ym_b_dlt_ratio_15s", "ym_m_delta_ratio_5m",
    "room_to_support_atr", "ema9_touch_cnt_15m",
]


def resolve_delayed_1s(
    i_trig: int,
    side: int,
    c: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    ts_sec: np.ndarray,
    atr: float,
    delay_sec: int,
) -> tuple[float, float]:
    r"""
    Resolve 1.0/1.5 ATR outcome entering `delay_sec` seconds after `i_trig`.
    Returns (net_r, adverse_drift_pts), where positive drift = price ran away.
    """
    n = len(c)
    if delay_sec == 0:
        i_ent = i_trig
    else:
        i_ent = int(np.searchsorted(ts_sec, ts_sec[i_trig] + delay_sec, side="left"))
        if i_ent >= n - 1 or (ts_sec[i_ent] - ts_sec[i_trig]) > delay_sec + 15:
            return np.nan, np.nan

    trig_px = float(c[i_trig])
    entry = float(c[i_ent])
    adverse_drift = (entry - trig_px) * side

    risk = STOP_ATR * atr
    reward = TARGET_ATR * atr
    if risk <= 0.25:
        return np.nan, np.nan

    end_sec = ts_sec[i_ent] + HORIZON_SEC
    j_end = int(np.searchsorted(ts_sec, end_sec, side="right"))
    if j_end <= i_ent + 1:
        return np.nan, np.nan

    fut_h = h[i_ent + 1:j_end]
    fut_l = l[i_ent + 1:j_end]
    last_c = float(c[j_end - 1])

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

    return (pnl - FRICTION_PTS) / risk, adverse_drift


def build_event_row(
    cadence: str,
    tday_str: str,
    i: int,
    m: pd.DataFrame,
    c: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    ts_sec: np.ndarray,
    dlt_5s: np.ndarray,
    dlt_15s: np.ndarray,
    dlt_60s: np.ndarray,
    lrg_15s: np.ndarray,
) -> dict | None:
    atr = float(m["atr_14"].iloc[i])
    res_d = {}
    for d in DELAYS:
        net_r, drift = resolve_delayed_1s(i, -1, c, h, l, ts_sec, atr, d)
        res_d[f"r_{d}s"] = net_r
        res_d[f"drift_{d}s"] = drift

    if not np.isfinite(res_d["r_0s"]):
        return None

    row_m = m.iloc[i]
    return {
        "cadence": cadence,
        "tday": tday_str,
        "dlt_5s": float(dlt_5s[i]),
        "dlt_15s": float(dlt_15s[i]),
        "dlt_60s": float(dlt_60s[i]),
        "lrg_15s": float(lrg_15s[i]),
        "atr_14": atr,
        **{col: float(row_m[col]) for col in ML_COLS if col not in ("dlt_5s", "dlt_15s", "dlt_60s", "lrg_15s", "atr_14")},
        **res_d,
    }


def evaluate_cadence_ml(sub: pd.DataFrame, dev_days: set[str], lkb_days: set[str], cadence: str) -> None:
    d_sub = sub[sub["tday"].isin(dev_days)].reset_index(drop=True)
    l_sub = sub[sub["tday"].isin(lkb_days)].reset_index(drop=True)
    if len(d_sub) < 120 or len(l_sub) < 30:
        print(f"\n[{cadence}] Too few events (Dev={len(d_sub)}, Lkb={len(l_sub)}).")
        return

    def _make_pipe():
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.03, max_iter=500, class_weight="balanced")),
        ])

    # Fit strictly on 0s outcome (model learns clean setup quality; delays stress-test execution)
    udays = sorted(d_sub["tday"].unique())
    bounds = np.linspace(0, len(udays), 7, dtype=int)
    oof = np.full(len(d_sub), np.nan)
    y_dev = (d_sub["r_0s"].values > 0).astype(int)

    for f in range(1, 6):
        tr_m = d_sub["tday"].isin(set(udays[:max(1, bounds[f] - 1)])).values
        va_m = d_sub["tday"].isin(set(udays[bounds[f]:bounds[f + 1]])).values
        if tr_m.sum() < 40 or va_m.sum() == 0 or len(np.unique(y_dev[tr_m])) < 2:
            continue
        pipe = _make_pipe()
        pipe.fit(d_sub.loc[tr_m, ML_COLS], y_dev[tr_m])
        oof[va_m] = pipe.predict_proba(d_sub.loc[va_m, ML_COLS])[:, 1]

    final_pipe = _make_pipe()
    final_pipe.fit(d_sub[ML_COLS], y_dev)
    lkb_p = final_pipe.predict_proba(l_sub[ML_COLS])[:, 1]

    valid_oof = np.isfinite(oof)
    thr_80 = float(np.nanquantile(oof[valid_oof], 0.80))
    thr_85 = float(np.nanquantile(oof[valid_oof], 0.85))

    print(f"\n{'=' * 112}")
    print(f"CADENCE: {cadence} | 1.0 / 1.5 ATR | 06:00–16:00 ET")
    print(f"{'=' * 112}")

    rows = []
    for tier_lbl, thr in [("All (Raw)", -1.0), ("Top 20% (p80)", thr_80), ("Top 15% (p85)", thr_85)]:
        dm = valid_oof & (oof >= thr)
        lm = lkb_p >= thr
        tb_pct_lkb = round(100.0 * l_sub.loc[lm, "is_transition_bear"].mean(), 1) if lm.sum() > 0 else np.nan
        for d in DELAYS:
            r_col = f"r_{d}s"
            dr_col = f"drift_{d}s"
            ds = summarize_r(d_sub.loc[dm, r_col].dropna().values)
            ls = summarize_r(l_sub.loc[lm, r_col].dropna().values)
            avg_drift = round(float(l_sub.loc[lm, dr_col].dropna().mean()), 2) if lm.sum() > 0 else np.nan
            rows.append({
                "Tier": tier_lbl,
                "Delay": f"+{d}s",
                "Lkb_Drift_Pts": avg_drift,
                "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_PF": ds["pf"],
                "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"],
                "Lkb_TotR": ls["tot_r"],
                "Lkb_%Trans": tb_pct_lkb if d == 0 else "",
            })
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    data_dir = Path("data")
    df_lvl = build_1m_context(data_dir)

    print("[3/4] Loading NQ_1s_micro.parquet (05:55–16:25 ET)...")
    use_cols = ["sec_end_et", "trading_day", "o", "h", "l", "c", "buy_v", "sell_v", "large_ntr"]
    df_1s = pd.read_parquet(data_dir / "NQ_1s_micro.parquet", columns=use_cols)
    ts1 = pd.DatetimeIndex(pd.to_datetime(df_1s["sec_end_et"]))
    ts1 = ts1.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts1.tz is None else ts1.tz_convert("America/New_York")
    df_1s["sec_end_et"] = ts1
    df_1s = df_1s[~df_1s["sec_end_et"].isna()]

    hhmm = df_1s["sec_end_et"].dt.hour * 100 + df_1s["sec_end_et"].dt.minute
    df_1s = df_1s[(hhmm >= 555) & (hhmm <= 1625)].sort_values("sec_end_et")
    df_lvl["bar_end_et"] = df_lvl["bar_end_et"].astype(df_1s["sec_end_et"].dtype)

    print("[4/4] Extracting 1s Intrabar, 15s Bar-Close, and 1m Bar-Close triggers...")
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
        m = m.dropna(subset=["atr_14", "ema9_1m", "es_dist_ema9_5m"]).reset_index(drop=True)
        if len(m) < 60:
            continue

        dlt = (m["buy_v"].values - m["sell_v"].values).astype(np.float32)
        tot = (m["buy_v"].values + m["sell_v"].values).astype(np.float32)
        lrg = m["large_ntr"].values.astype(np.float32)

        s_dlt, s_tot = pd.Series(dlt), pd.Series(tot)
        dlt_5s = (s_dlt.rolling(5, min_periods=1).sum() / s_tot.rolling(5, min_periods=1).sum().replace(0, np.nan)).fillna(0.0).values
        dlt_15s = (s_dlt.rolling(15, min_periods=1).sum() / s_tot.rolling(15, min_periods=1).sum().replace(0, np.nan)).fillna(0.0).values
        dlt_60s = (s_dlt.rolling(60, min_periods=1).sum() / s_tot.rolling(60, min_periods=1).sum().replace(0, np.nan)).fillna(0.0).values
        lrg_15s = pd.Series(lrg).rolling(15, min_periods=1).sum().values

        o, h, l, c = m["o"].values, m["h"].values, m["l"].values, m["c"].values
        atr = m["atr_14"].values
        ema9 = m["ema9_1m"].values
        ts_sec = to_unix_seconds(m["sec_end_et"])
        hhmm_m = (m["sec_end_et"].dt.hour * 100 + m["sec_end_et"].dt.minute).values
        in_win = (hhmm_m >= 600) & (hhmm_m <= 1600)
        is_comb = (m["bear_stack"].values == 1) | (m["is_transition_bear"].values == 1)
        tday_str = (m["sec_end_et"].iloc[0] + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")

        # --- CADENCE 1: 1-Second Intrabar Touch ---
        mask_1s = in_win & is_comb & (h >= ema9 - 0.15 * atr) & (c <= ema9 + 0.05 * atr) & (dlt_5s <= -0.15) & (c < o)
        last_sec = -1
        for i in np.flatnonzero(mask_1s):
            if last_sec > 0 and (ts_sec[i] - last_sec) < COOLDOWN_SEC:
                continue
            ev = build_event_row("1_1s_Intrabar", tday_str, int(i), m, c, h, l, ts_sec, dlt_5s, dlt_15s, dlt_60s, lrg_15s)
            if ev is not None:
                events.append(ev)
                last_sec = int(ts_sec[i])

        # --- CADENCE 2: 15-Second Bar-Close ---
        b15 = ((ts_sec - 1) // 15) * 15 + 15
        # Indices where each 15s bucket ends
        end_idx_15 = np.flatnonzero(np.r_[b15[:-1] != b15[1:], True])
        start_idx_15 = np.r_[0, end_idx_15[:-1] + 1]
        last_sec = -1
        for s_i, e_i in zip(start_idx_15, end_idx_15):
            if not (in_win[e_i] and is_comb[e_i]):
                continue
            if last_sec > 0 and (ts_sec[e_i] - last_sec) < COOLDOWN_SEC:
                continue
            bar_h = h[s_i:e_i + 1].max()
            bar_o = o[s_i]
            bar_c = c[e_i]
            # 15s bar wicked/touched into prior 1m EMA9 zone, closed bearish below it
            if (bar_h >= ema9[e_i] - 0.15 * atr[e_i]) and (bar_c <= ema9[e_i] + 0.05 * atr[e_i]) and (bar_c < bar_o) and (dlt_15s[e_i] <= -0.05):
                ev = build_event_row("2_15s_BarClose", tday_str, int(e_i), m, c, h, l, ts_sec, dlt_5s, dlt_15s, dlt_60s, lrg_15s)
                if ev is not None:
                    events.append(ev)
                    last_sec = int(ts_sec[e_i])

        # --- CADENCE 3: 1-Minute Bar-Close ---
        b60 = ((ts_sec - 1) // 60) * 60 + 60
        end_idx_60 = np.flatnonzero(np.r_[b60[:-1] != b60[1:], True])
        start_idx_60 = np.r_[0, end_idx_60[:-1] + 1]
        last_sec = -1
        for s_i, e_i in zip(start_idx_60, end_idx_60):
            if not (in_win[e_i] and is_comb[e_i]):
                continue
            if last_sec > 0 and (ts_sec[e_i] - last_sec) < COOLDOWN_SEC:
                continue
            bar_h = h[s_i:e_i + 1].max()
            bar_c = c[e_i]
            if (bar_h >= ema9[e_i] - 0.15 * atr[e_i]) and (bar_c < ema9[e_i]):
                ev = build_event_row("3_1m_BarClose", tday_str, int(e_i), m, c, h, l, ts_sec, dlt_5s, dlt_15s, dlt_60s, lrg_15s)
                if ev is not None:
                    events.append(ev)
                    last_sec = int(ts_sec[e_i])

    ev_df = pd.DataFrame(events)
    if ev_df.empty:
        print("No events found.")
        return

    all_days = sorted(ev_df["tday"].unique())
    split_idx = int(len(all_days) * 0.75)
    dev_days, lkb_days = set(all_days[:split_idx]), set(all_days[split_idx:])
    print(f"[Split] 3-Index Days: {len(all_days)} | Dev: {len(dev_days)} ({all_days[0]}..{all_days[split_idx-1]}) | "
          f"Lockbox: {len(lkb_days)} ({all_days[split_idx]}..{all_days[-1]})")

    pd.set_option("display.max_rows", 100)
    pd.set_option("display.width", 165)
    for cad in ("1_1s_Intrabar", "2_15s_BarClose", "3_1m_BarClose"):
        evaluate_cadence_ml(ev_df[ev_df["cadence"] == cad], dev_days, lkb_days, cad)


if __name__ == "__main__":
    main()