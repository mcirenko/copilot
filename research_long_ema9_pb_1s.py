r"""
Feruza Pillar 3 — 1-Second Long EMA 9 & Transition-Bull Pullback Study (06:00-16:00 ET)
=======================================================================================

Exact bull-side mirror of `research_task2_1s_transition_ema9.py` + `research_task2b_latency_and_tf.py`:
  * Exact 1-second intrabar execution & SL/TP hit resolution on `NQ_1s_micro.parquet`
  * Zero-lookahead 1-minute structural levels (`allow_exact_matches=False` backward merge_asof)
    for NQ + ES + YM + Dynamic Daily ATR + ETH levels
  * Symmetric bull features: `bull_stack`, `is_transition_bull`, `sup_confluence`,
    `bear_rsi_div_recent`, `room_to_resistance_atr`, `ema9_touch_cnt_15m`,
    `ema_spread_5m_chg5`, `min_from_open`, and ES/YM cross-index alignment & delta
  * Strict chronological split: 75% Dev / 25% Untouched Lockbox (~30 days)
  * Reports BOTH `EV(R)` / `TotR` AND `EV(ATR)` / `TotATR` across geometries
  * Execution-delay stress test at `+0s`, `+2s`, and `+4s` latency (matching `short_ema9_pb_1s`)
  * Conservative same-second SL/TP tie-break (`sl_i <= tp_i` -> SL HIT) + 0.75-pt friction

Usage:
  python research_long_ema9_pb_1s.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from research_task1_live_mr_veto import compute_symbol_1m_basics, roll_1s_to_1m
from research_voice_hypotheses import build_features, load_nq_1m

warnings.filterwarnings("ignore", category=UserWarning)

FRICTION_PTS = 0.75     # Conservative 3-tick round-trip friction (matches short_ema9_pb_1s)
HORIZON_SEC = 1200      # 20-minute horizon
COOLDOWN_SEC = 180      # 3-minute cooldown between same-trigger entries
DELAYS = (0, 2, 4)

GEOMETRIES = [
    ("0.75/0.75", 0.75, 0.75),
    ("0.75/1.0", 0.75, 1.0),
    ("1.0/1.0", 1.0, 1.0),
    ("1.0/1.5", 1.0, 1.5),
    ("1.0/2.0", 1.0, 2.0),
]

ML_COLS = [
    "dlt_5s", "dlt_15s", "dlt_60s", "lrg_15s", "atr_14",
    "is_transition_bull", "in_5m_sma54_chop", "sup_confluence",
    "vwap_std", "vwap_z", "rsi_14", "bear_rsi_div_recent", "er_10",
    "is_open_buffer", "is_rth", "min_from_open", "atr_used_pct",
    "ema_spread_1m_atr", "ema_spread_2m_atr", "ema_spread_5m_atr", "ema_spread_5m_chg5",
    "dist_ema9_5m", "es_dist_ema9_5m", "es_ema_spread_5m", "ym_dist_ema9_5m", "ym_ema_spread_5m",
    "nq_minus_es_5", "idx_align_5m", "es_b_dlt_ratio_15s", "es_m_delta_ratio_5m",
    "ym_b_dlt_ratio_15s", "ym_m_delta_ratio_5m",
    "room_to_resistance_atr", "ema9_touch_cnt_15m",
]


def to_unix_seconds(series_dt: pd.Series) -> np.ndarray:
    r"""Unit-proof conversion from tz-aware Datetime Series to int64 Unix seconds."""
    utc = series_dt.dt.tz_convert("UTC")
    return ((utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)


def summarize_metrics(r_vals: np.ndarray, stop_atr: float) -> dict[str, float]:
    r"""Compute N, Win%, EV(R), PF, TotR, EV(ATR), and TotATR."""
    if len(r_vals) == 0:
        return {
            "n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan,
            "tot_r": 0.0, "ev_atr": np.nan, "tot_atr": 0.0,
        }
    gw = r_vals[r_vals > 0].sum()
    gl = -r_vals[r_vals < 0].sum()
    atr_vals = r_vals * stop_atr
    return {
        "n": int(len(r_vals)),
        "win_pct": round(100.0 * (r_vals > 0).mean(), 1),
        "ev_r": round(float(r_vals.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "tot_r": round(float(r_vals.sum()), 2),
        "ev_atr": round(float(atr_vals.mean()), 4),
        "tot_atr": round(float(atr_vals.sum()), 2),
    }


def resolve_1s_single(
    i_trig: int,
    side: int,
    c: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    ts_sec: np.ndarray,
    atr: float,
    stop_atr: float,
    target_atr: float,
    delay_sec: int = 0,
) -> tuple[float, float]:
    r"""
    Resolve exact 1-second SL/TP outcome entering `delay_sec` seconds after `i_trig`.
    Returns `(net_r, adverse_drift_pts)` where positive drift = price moved against entry.
    Conservative tie-break: same-second SL + TP touch -> SL HIT.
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

    risk = stop_atr * atr
    reward = target_atr * atr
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


def resolve_1s_geometries(
    i_trig: int,
    side: int,
    c: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    ts_sec: np.ndarray,
    atr: float,
) -> dict[str, float]:
    r"""Resolve all geometries at 0s plus +2s / +4s latency on primary 1.0/1.5 & 1.0/2.0."""
    out: dict[str, float] = {}
    for gname, s_atr, t_atr in GEOMETRIES:
        r0, _ = resolve_1s_single(i_trig, side, c, h, l, ts_sec, atr, s_atr, t_atr, delay_sec=0)
        out[gname] = r0

    if not np.isfinite(out.get("1.0/1.5", np.nan)):
        return {}

    for d in (2, 4):
        r_15, dr_15 = resolve_1s_single(i_trig, side, c, h, l, ts_sec, atr, 1.0, 1.5, delay_sec=d)
        r_20, _ = resolve_1s_single(i_trig, side, c, h, l, ts_sec, atr, 1.0, 2.0, delay_sec=d)
        r_075, _ = resolve_1s_single(i_trig, side, c, h, l, ts_sec, atr, 0.75, 1.0, delay_sec=d)
        out[f"1.0/1.5_+{d}s"] = r_15
        out[f"1.0/2.0_+{d}s"] = r_20
        out[f"0.75/1.0_+{d}s"] = r_075
        out[f"drift_+{d}s"] = dr_15

    return out


def build_1m_bull_context(data_dir: Path) -> pd.DataFrame:
    r"""Build zero-lookahead 1m bull structural + cross-index (ES/YM) context."""
    print("[1/4] Building 1-minute NQ bull structural levels + ES/YM cross-index context...")
    df_1m = build_features(load_nq_1m(data_dir / "NQ_1min_features.parquet"))
    es_1m = compute_symbol_1m_basics(load_nq_1m(data_dir / "ES_1min_features.parquet")).reindex(df_1m.index, method="ffill")
    ym_1m = compute_symbol_1m_basics(load_nq_1m(data_dir / "YM_1min_features.parquet")).reindex(df_1m.index, method="ffill")

    # Cross-index 1m structure
    df_1m["dist_ema9_5m"] = (df_1m["close"] - df_1m["ema9_5m"]) / df_1m["atr_14"]
    df_1m["ema_spread_1m_atr"] = (df_1m["ema9_1m"] - df_1m["ema20_1m"]) / df_1m["atr_14"]
    df_1m["ema_spread_2m_atr"] = (df_1m["ema9_2m"] - df_1m["ema20_2m"]) / df_1m["atr_14"]
    df_1m["ema_spread_5m_atr"] = (df_1m["ema9_5m"] - df_1m["ema20_5m"]) / df_1m["atr_14"]
    df_1m["ema_spread_5m_chg5"] = df_1m["ema_spread_5m_atr"] - df_1m["ema_spread_5m_atr"].shift(5)

    df_1m["es_dist_ema9_5m"] = es_1m["dist_ema9_5m"]
    df_1m["es_ema_spread_5m"] = es_1m["ema_spread_5m"]
    df_1m["ym_dist_ema9_5m"] = ym_1m["dist_ema9_5m"]
    df_1m["ym_ema_spread_5m"] = ym_1m["ema_spread_5m"]
    df_1m["ret_5_atr"] = (df_1m["close"] - df_1m["close"].shift(5)) / df_1m["atr_14"]
    df_1m["nq_minus_es_5"] = df_1m["ret_5_atr"] - es_1m["ret_5_atr"]
    df_1m["idx_align_5m"] = (
        np.sign(df_1m["dist_ema9_5m"])
        + np.sign(df_1m["es_dist_ema9_5m"])
        + np.sign(df_1m["ym_dist_ema9_5m"])
    )

    # Transition-Bull state (exact mirror of Transition-Bear):
    # 1m & 2m bull-stacked, 5m NOT yet bull-stacked, and either 5m spread is turning up
    # (> +0.05 ATR over 5 bars) OR price already broke above 5m EMA 9.
    is_1m2m_bull = (df_1m["ema9_1m"] > df_1m["ema20_1m"]) & (df_1m["ema9_2m"] > df_1m["ema20_2m"])
    df_1m["is_transition_bull"] = (
        is_1m2m_bull
        & (df_1m["bull_stack"] == 0)
        & ((df_1m["ema_spread_5m_chg5"] > 0.05) | (df_1m["close"] > df_1m["ema9_5m"]))
    ).astype(int)

    # Room to nearest opposing resistance ABOVE price (in ATR)
    res_cols = [
        "ema20_1m", "ema9_2m", "ema20_2m", "ema9_5m", "ema20_5m", "ema40_5m",
        "vwap", "vwap_up1", "vwap_up2", "eth_pdh", "eth_pdl", "datr_80_hi", "datr_100_hi",
    ]
    c_arr = df_1m["close"].to_numpy(np.float64)[:, None]
    atr_arr = df_1m["atr_14"].to_numpy(np.float64)[:, None]
    lv_mat = df_1m[res_cols].to_numpy(np.float64)
    dist_mat = (lv_mat - c_arr) / atr_arr
    dist_mat = np.where((dist_mat > 0.05) & np.isfinite(dist_mat), dist_mat, np.inf)
    min_dist = np.min(dist_mat, axis=1)
    df_1m["room_to_resistance_atr"] = np.where(np.isfinite(min_dist), np.minimum(min_dist, 8.0), 8.0)

    # Prior 15-minute bullish EMA 9 dip/touch count
    touched_ema9 = (
        (df_1m["low"] <= df_1m["ema9_1m"] + 0.15 * df_1m["atr_14"])
        & (df_1m["close"] >= df_1m["ema9_1m"] - 0.10 * df_1m["atr_14"])
    ).astype(int)
    df_1m["ema9_touch_cnt_15m"] = touched_ema9.rolling(15, min_periods=1).sum()

    # Continuous time-of-day (minutes from 09:30 ET) & RTH flag
    mod = df_1m.index.hour * 60 + df_1m.index.minute
    df_1m["min_from_open"] = (mod - 570).astype(float)
    df_1m["is_rth"] = ((mod >= 570) & (mod <= 960)).astype(int)

    # Add ES & YM 1m-closed microstructure rollups (15s burst & 5m delta)
    print("[2/4] Rolling up ES & YM 1s microstructure for cross-index order-flow features...")
    es_m = roll_1s_to_1m(data_dir / "ES_1s_micro.parquet", "es")[["es_b_dlt_ratio_15s", "es_m_delta_ratio_5m"]]
    ym_m = roll_1s_to_1m(data_dir / "YM_1s_micro.parquet", "ym")[["ym_b_dlt_ratio_15s", "ym_m_delta_ratio_5m"]]
    df_1m = pd.concat([df_1m, es_m.reindex(df_1m.index), ym_m.reindex(df_1m.index)], axis=1)

    keep_cols = [
        "atr_14", "ema9_1m", "ema20_1m", "ema9_5m", "ema20_5m",
        "bull_stack", "is_transition_bull", "in_5m_sma54_chop", "sup_confluence",
        "vwap_std", "vwap_z", "rsi_14", "bear_rsi_div_recent", "er_10",
        "is_open_buffer", "is_rth", "min_from_open", "atr_used_pct",
        "ema_spread_1m_atr", "ema_spread_2m_atr", "ema_spread_5m_atr", "ema_spread_5m_chg5",
        "dist_ema9_5m", "es_dist_ema9_5m", "es_ema_spread_5m", "ym_dist_ema9_5m", "ym_ema_spread_5m",
        "nq_minus_es_5", "idx_align_5m", "es_b_dlt_ratio_15s", "es_m_delta_ratio_5m",
        "ym_b_dlt_ratio_15s", "ym_m_delta_ratio_5m",
        "room_to_resistance_atr", "ema9_touch_cnt_15m",
    ]
    df_lvl = df_1m[keep_cols].reset_index().rename(columns={df_1m.index.name or "index": "bar_end_et"})
    df_lvl["bar_end_et"] = pd.to_datetime(df_lvl["bar_end_et"])
    return df_lvl.sort_values("bar_end_et")


def run_walk_forward_ml_with_latency(
    sub: pd.DataFrame,
    geom: str,
    stop_atr: float,
    ml_cols: list[str],
    dev_days: set[str],
    lkb_days: set[str],
    title: str,
) -> None:
    sub = sub.dropna(subset=[geom]).reset_index(drop=True)
    d_sub = sub[sub["tday"].isin(dev_days)].reset_index(drop=True)
    l_sub = sub[sub["tday"].isin(lkb_days)].reset_index(drop=True)
    if len(d_sub) < 120 or len(l_sub) < 30:
        print(f"[{title}] Too few samples (Dev={len(d_sub)}, Lkb={len(l_sub)}).")
        return

    def _make_pipe():
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.03, max_iter=500, class_weight="balanced")),
        ])

    udays = sorted(d_sub["tday"].unique())
    bounds = np.linspace(0, len(udays), 7, dtype=int)
    oof = np.full(len(d_sub), np.nan)
    y_dev = (d_sub[geom].values > 0).astype(int)

    for f in range(1, 6):
        tr_m = d_sub["tday"].isin(set(udays[:max(1, bounds[f] - 1)])).values
        va_m = d_sub["tday"].isin(set(udays[bounds[f]:bounds[f + 1]])).values
        if tr_m.sum() < 40 or va_m.sum() == 0 or len(np.unique(y_dev[tr_m])) < 2:
            continue
        pipe = _make_pipe()
        pipe.fit(d_sub.loc[tr_m, ml_cols], y_dev[tr_m])
        oof[va_m] = pipe.predict_proba(d_sub.loc[va_m, ml_cols])[:, 1]

    final_pipe = _make_pipe()
    final_pipe.fit(d_sub[ml_cols], y_dev)
    lkb_p = final_pipe.predict_proba(l_sub[ml_cols])[:, 1]

    valid_oof = np.isfinite(oof)
    print(f"\n=== {title} ({geom} ATR) ===")
    rows = []
    for tag, q in [("All (Raw)", 0.0), ("Top 30% (p70)", 0.70), ("Top 20% (p80)", 0.80), ("Top 15% (p85)", 0.85)]:
        thr = -1.0 if q == 0.0 else float(np.nanquantile(oof[valid_oof], q))
        dm = valid_oof & (oof >= thr)
        lm = lkb_p >= thr
        tb_pct = round(100.0 * l_sub.loc[lm, "is_transition_bull"].mean(), 1) if lm.sum() > 0 else np.nan
        for d in DELAYS:
            col = geom if d == 0 else f"{geom}_+{d}s"
            if col not in sub.columns:
                continue
            ds = summarize_metrics(d_sub.loc[dm, col].dropna().values, stop_atr)
            ls = summarize_metrics(l_sub.loc[lm, col].dropna().values, stop_atr)
            avg_drift = (
                round(float(l_sub.loc[lm, f"drift_+{d}s"].dropna().mean()), 2)
                if d > 0 and f"drift_+{d}s" in l_sub.columns and lm.sum() > 0
                else 0.0
            )
            rows.append({
                "Tier": tag,
                "Delay": f"+{d}s",
                "Drift": avg_drift,
                "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_EV_ATR": ds["ev_atr"], "Dev_TotATR": ds["tot_atr"],
                "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"], "Lkb_EV_ATR": ls["ev_atr"], "Lkb_TotATR": ls["tot_atr"],
                "Lkb_%Trans": tb_pct if d == 0 else "",
            })
    print(pd.DataFrame(rows).to_string(index=False))

    coefs = final_pipe.named_steps["clf"].coef_[0]
    order = np.argsort(np.abs(coefs))[::-1][:10]
    print("Top Drivers:", ", ".join(f"{ml_cols[k]} ({coefs[k]:+.3f})" for k in order))


def main():
    data_dir = Path("data")
    df_lvl = build_1m_bull_context(data_dir)

    print("[3/4] Loading NQ_1s_micro.parquet (05:55-16:25 ET)...")
    use_cols = ["sec_end_et", "trading_day", "o", "h", "l", "c", "buy_v", "sell_v", "large_ntr"]
    df_1s = pd.read_parquet(data_dir / "NQ_1s_micro.parquet", columns=use_cols)
    ts1 = pd.DatetimeIndex(pd.to_datetime(df_1s["sec_end_et"]))
    ts1 = ts1.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts1.tz is None else ts1.tz_convert("America/New_York")
    df_1s["sec_end_et"] = ts1
    df_1s = df_1s[~df_1s["sec_end_et"].isna()]

    hhmm = df_1s["sec_end_et"].dt.hour * 100 + df_1s["sec_end_et"].dt.minute
    df_1s = df_1s[(hhmm >= 555) & (hhmm <= 1625)].sort_values("sec_end_et")
    df_lvl["bar_end_et"] = df_lvl["bar_end_et"].astype(df_1s["sec_end_et"].dtype)
    print(f"[3/4] Loaded {len(df_1s):,} active 1s rows ({df_1s['sec_end_et'].iloc[0]} -> {df_1s['sec_end_et'].iloc[-1]})")

    print("[4/4] Scanning day-by-day for 1s EMA 9 BullStack & TransitionBull pullbacks (06:00-16:00 ET)...")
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

        # Strict zero-lookahead join: strictly prior closed 1m bar
        m = pd.merge_asof(
            grp, lvl_slice, left_on="sec_end_et", right_on="bar_end_et",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta(minutes=3),
        )
        m = m.dropna(subset=["atr_14", "ema9_1m", "es_dist_ema9_5m"]).reset_index(drop=True)
        if len(m) < 60:
            continue

        dlt = (m["buy_v"].values - m["sell_v"].values).astype(np.float64)
        tot = (m["buy_v"].values + m["sell_v"].values).astype(np.float64)
        lrg = m["large_ntr"].values.astype(np.float64)

        # Wall-clock time-based rolling ("5s"/"15s"/"60s") matching Live1sSpecialistEngine deque
        idx_1s = pd.DatetimeIndex(m["sec_end_et"])
        s_dlt = pd.Series(dlt, index=idx_1s)
        s_tot = pd.Series(tot, index=idx_1s)
        s_lrg = pd.Series(lrg, index=idx_1s)
        dlt_5s = (s_dlt.rolling("5s").sum() / s_tot.rolling("5s").sum().replace(0, np.nan)).fillna(0.0).to_numpy()
        dlt_15s = (s_dlt.rolling("15s").sum() / s_tot.rolling("15s").sum().replace(0, np.nan)).fillna(0.0).to_numpy()
        dlt_60s = (s_dlt.rolling("60s").sum() / s_tot.rolling("60s").sum().replace(0, np.nan)).fillna(0.0).to_numpy()
        lrg_15s = s_lrg.rolling("15s").sum().to_numpy()

        o, h, l, c = m["o"].values, m["h"].values, m["l"].values, m["c"].values
        atr = m["atr_14"].values
        ema9 = m["ema9_1m"].values
        ts_sec = to_unix_seconds(m["sec_end_et"])
        hhmm_m = (m["sec_end_et"].dt.hour * 100 + m["sec_end_et"].dt.minute).values
        in_win = (hhmm_m >= 600) & (hhmm_m <= 1600)
        tday_str = (m["sec_end_et"].iloc[0] + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")

        # Bull mirror of 1s EMA 9 pullback bounce:
        # 1s bar dips into prior closed 1m EMA9 zone (l <= ema9 + 0.15*atr),
        # closes bullish above/near EMA9 (c >= ema9 - 0.05*atr, c > o),
        # with positive 5s order-flow delta flip (dlt_5s >= +0.15).
        ema9_bounce = in_win & (l <= ema9 + 0.15 * atr) & (c >= ema9 - 0.05 * atr) & (dlt_5s >= 0.15) & (c > o)
        is_bs = m["bull_stack"].values == 1
        is_tb = m["is_transition_bull"].values == 1
        is_comb = is_bs | is_tb
        is_conf = is_comb & (m["sup_confluence"].values >= 2)

        triggers = [
            ("1s_Long_EMA9_BullStack", 1, ema9_bounce & is_bs),
            ("1s_Long_EMA9_TransitionBull", 1, ema9_bounce & is_tb),
            ("1s_Long_EMA9_Combined", 1, ema9_bounce & is_comb),
            ("1s_Long_EMA9_Confluence>=2", 1, ema9_bounce & is_conf),
        ]

        for trig_name, side, mask in triggers:
            hits = np.flatnonzero(mask)
            last_sec = -1
            for i in hits:
                if last_sec > 0 and (ts_sec[i] - last_sec) < COOLDOWN_SEC:
                    continue
                res = resolve_1s_geometries(int(i), side, c, h, l, ts_sec, float(atr[i]))
                if not res:
                    continue
                last_sec = int(ts_sec[i])
                row_m = m.iloc[i]
                events.append({
                    "trigger": trig_name,
                    "tday": tday_str,
                    "sec_end_et": str(row_m["sec_end_et"]),
                    "dlt_5s": float(dlt_5s[i]),
                    "dlt_15s": float(dlt_15s[i]),
                    "dlt_60s": float(dlt_60s[i]),
                    "lrg_15s": float(lrg_15s[i]),
                    "atr_14": float(atr[i]),
                    "is_transition_bull": float(row_m["is_transition_bull"]),
                    "in_5m_sma54_chop": float(row_m["in_5m_sma54_chop"]),
                    "sup_confluence": float(row_m["sup_confluence"]),
                    "vwap_std": float(row_m["vwap_std"]),
                    "vwap_z": float(row_m["vwap_z"]),
                    "rsi_14": float(row_m["rsi_14"]),
                    "bear_rsi_div_recent": float(row_m["bear_rsi_div_recent"]),
                    "er_10": float(row_m["er_10"]),
                    "is_open_buffer": float(row_m["is_open_buffer"]),
                    "is_rth": float(row_m["is_rth"]),
                    "min_from_open": float(row_m["min_from_open"]),
                    "atr_used_pct": float(row_m["atr_used_pct"]),
                    "ema_spread_1m_atr": float(row_m["ema_spread_1m_atr"]),
                    "ema_spread_2m_atr": float(row_m["ema_spread_2m_atr"]),
                    "ema_spread_5m_atr": float(row_m["ema_spread_5m_atr"]),
                    "ema_spread_5m_chg5": float(row_m["ema_spread_5m_chg5"]),
                    "dist_ema9_5m": float(row_m["dist_ema9_5m"]),
                    "es_dist_ema9_5m": float(row_m["es_dist_ema9_5m"]),
                    "es_ema_spread_5m": float(row_m["es_ema_spread_5m"]),
                    "ym_dist_ema9_5m": float(row_m["ym_dist_ema9_5m"]),
                    "ym_ema_spread_5m": float(row_m["ym_ema_spread_5m"]),
                    "nq_minus_es_5": float(row_m["nq_minus_es_5"]),
                    "idx_align_5m": float(row_m["idx_align_5m"]),
                    "es_b_dlt_ratio_15s": float(row_m["es_b_dlt_ratio_15s"]),
                    "es_m_delta_ratio_5m": float(row_m["es_m_delta_ratio_5m"]),
                    "ym_b_dlt_ratio_15s": float(row_m["ym_b_dlt_ratio_15s"]),
                    "ym_m_delta_ratio_5m": float(row_m["ym_m_delta_ratio_5m"]),
                    "room_to_resistance_atr": float(row_m["room_to_resistance_atr"]),
                    "ema9_touch_cnt_15m": float(row_m["ema9_touch_cnt_15m"]),
                    **res,
                })

    ev_df = pd.DataFrame(events)
    if ev_df.empty:
        print("No events found.")
        return

    all_days = sorted(ev_df["tday"].unique())
    split_idx = int(len(all_days) * 0.75)
    dev_days, lkb_days = set(all_days[:split_idx]), set(all_days[split_idx:])
    print(f"[Split] 3-Index 1s Days: {len(all_days)} | "
          f"Dev: {len(dev_days)} ({all_days[0]}..{all_days[split_idx - 1]}) | "
          f"Lockbox: {len(lkb_days)} ({all_days[split_idx]}..{all_days[-1]})")

    pd.set_option("display.max_rows", 120)
    pd.set_option("display.width", 200)

    # --- TABLE 1: Raw Trigger x Geometry Matrix (EV_R + EV_ATR + TotATR) ---
    print("\n" + "=" * 125)
    print("TABLE 1: 1-SECOND EMA 9 BULLSTACK vs. TRANSITION-BULL (06:00-16:00 ET, +0s)")
    print("=" * 125)
    rows = []
    for trig in ev_df["trigger"].unique():
        sub = ev_df[ev_df["trigger"] == trig]
        d_sub, l_sub = sub[sub["tday"].isin(dev_days)], sub[sub["tday"].isin(lkb_days)]
        for gname, s_atr, _ in GEOMETRIES:
            ds = summarize_metrics(d_sub[gname].dropna().values, s_atr)
            ls = summarize_metrics(l_sub[gname].dropna().values, s_atr)
            rows.append({
                "Trigger": trig, "Geom": gname,
                "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_EV_ATR": ds["ev_atr"], "Dev_TotATR": ds["tot_atr"],
                "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"], "Lkb_EV_ATR": ls["ev_atr"], "Lkb_TotATR": ls["tot_atr"],
            })
    print(pd.DataFrame(rows).to_string(index=False))

    # --- TABLE 2: Structural Slices on 1s_Long_EMA9_Combined (1.0/1.5 ATR) ---
    comb = ev_df[ev_df["trigger"] == "1s_Long_EMA9_Combined"].copy()
    d_c, l_c = comb[comb["tday"].isin(dev_days)], comb[comb["tday"].isin(lkb_days)]
    print("\n" + "=" * 125)
    print("TABLE 2: STRUCTURAL SLICES ON 1s_Long_EMA9_Combined (1.0/1.5 ATR, +0s)")
    print("=" * 125)
    h_rows = []
    for label, cond_fn in [
        ("State: Full BullStack", lambda x: x["is_transition_bull"] == 0),
        ("State: Transition-Bull", lambda x: x["is_transition_bull"] == 1),
        ("Touch Count: 1st touch (cnt == 0)", lambda x: x["ema9_touch_cnt_15m"] == 0),
        ("Touch Count: 2nd touch (cnt == 1)", lambda x: x["ema9_touch_cnt_15m"] == 1),
        ("Touch Count: 3rd+ touch (cnt >= 2)", lambda x: x["ema9_touch_cnt_15m"] >= 2),
        ("Room to Resist: Tight (< 0.5 ATR)", lambda x: x["room_to_resistance_atr"] < 0.5),
        ("Room to Resist: Open (>= 0.5 ATR)", lambda x: x["room_to_resistance_atr"] >= 0.5),
        ("Room to Resist: Wide (>= 1.0 ATR)", lambda x: x["room_to_resistance_atr"] >= 1.0),
        ("Session: Pre-Market (06:00-09:29)", lambda x: x["is_rth"] == 0),
        ("Session: RTH (09:30-16:00)", lambda x: x["is_rth"] == 1),
    ]:
        ds = summarize_metrics(d_c.loc[cond_fn(d_c), "1.0/1.5"].dropna().values, 1.0)
        ls = summarize_metrics(l_c.loc[cond_fn(l_c), "1.0/1.5"].dropna().values, 1.0)
        h_rows.append({
            "Slice": label,
            "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_PF": ds["pf"], "Dev_TotATR": ds["tot_atr"],
            "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"], "Lkb_TotATR": ls["tot_atr"],
        })
    print(pd.DataFrame(h_rows).to_string(index=False))

    # --- TABLE 3: Walk-Forward ML Scorer + Latency Stress Test (+0s, +2s, +4s) ---
    for geom, s_atr in (("0.75/1.0", 0.75), ("1.0/1.5", 1.0), ("1.0/2.0", 1.0)):
        run_walk_forward_ml_with_latency(
            comb, geom, s_atr, ML_COLS, dev_days, lkb_days,
            "ML Scorer: 1s_Long_EMA9_Combined"
        )

    # Also test BullStack-only vs Combined on 1.0/1.5 just to check if Transition-Bull helps or hurts on longs
    bs_only = ev_df[ev_df["trigger"] == "1s_Long_EMA9_BullStack"].copy()
    run_walk_forward_ml_with_latency(
        bs_only, "1.0/1.5", 1.0, ML_COLS, dev_days, lkb_days,
        "ML Scorer: 1s_Long_EMA9_BullStack_ONLY"
    )

    out_csv = Path("data/task3_1s_long_ema9.csv")
    ev_df.to_csv(out_csv, index=False)
    print(f"\n[Saved] {out_csv} ({len(ev_df):,} events)")


if __name__ == "__main__":
    main()
