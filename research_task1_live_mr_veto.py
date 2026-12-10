r"""
Feruza Phase 6 — Task #1: Exact 3-Index Validation of bear_stack Veto on long_mr_stop1.5
========================================================================================

Joins NQ, ES, and YM (1m bars + 1s microstructure rollups) from data\ to reconstruct
the full live feature vector, scores `copilot_live_bundle.joblib`'s actual
`long_mr_stop1.5` specialist across 06:00–16:00 ET, and tests:
  * Baseline: All `long_mr_stop1.5` alerts
  * Veto A:   Block when `bear_stack == 1` (1m/2m/5m all bear-stacked)
  * Veto B:   Block when `bear_1m2m == 1` (1m/2m bear-stacked & below 5m EMA 9)
  * Veto C:   Block when `in_5m_sma54_chop == 1` (trapped between 5m EMA 9 & SMA 54)

Usage:
  python research_task1_live_mr_veto.py
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from research_voice_hypotheses import load_nq_1m

warnings.filterwarnings("ignore", category=UserWarning)

FRICTION_PTS = 0.75
COOLDOWN_BARS = 5
HORIZON_BARS = 20


def roll_1s_to_1m(pq_path: Path, prefix: str) -> pd.DataFrame:
    r"""Vectorized 1-second -> 1-minute microstructure rollup (5s/15s/30s/1m/3m/5m/15m)."""
    avail = set(pq.ParquetFile(pq_path).schema.names)
    want = ["sec_end_et", "v", "ntr", "avg_sz", "large_ntr", "buy_v", "sell_v", "spread", "avg_spread"]
    cols = [c for c in want if c in avail]
    print(f"[Micro] Rolling up {pq_path.name} ({len(cols)} cols)...")
    df = pd.read_parquet(pq_path, columns=cols)

    ts = pd.DatetimeIndex(pd.to_datetime(df["sec_end_et"]))
    ts = ts.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts.tz is None else ts.tz_convert("America/New_York")
    valid = ~ts.isna()
    df = df.loc[valid].copy()
    ts = ts[valid]

    # Map 09:30:01..09:31:00 -> bar_end_et = 09:31:00 (matches closed='right', label='right')
    bar_end = ts.ceil("1min")
    sec_in_min = ((ts.second - 1) % 60) + 1  # 1..60

    buy_v = pd.to_numeric(df["buy_v"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    sell_v = pd.to_numeric(df["sell_v"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    dlt = buy_v - sell_v
    tot = buy_v + sell_v
    ntr = pd.to_numeric(df["ntr"], errors="coerce").fillna(0.0).to_numpy(np.float64) if "ntr" in df else np.zeros(len(df))
    lrg = pd.to_numeric(df["large_ntr"], errors="coerce").fillna(0.0).to_numpy(np.float64) if "large_ntr" in df else np.zeros(len(df))
    avg_sz = pd.to_numeric(df["avg_sz"], errors="coerce").to_numpy(np.float64) if "avg_sz" in df else np.full(len(df), np.nan)
    sp_col = "spread" if "spread" in df else ("avg_spread" if "avg_spread" in df else None)
    spr = pd.to_numeric(df[sp_col], errors="coerce").to_numpy(np.float64) if sp_col else np.full(len(df), np.nan)

    m5 = sec_in_min >= 56
    m15 = sec_in_min >= 46
    m30 = sec_in_min >= 31

    tmp = pd.DataFrame({
        "bar_end": bar_end,
        "dlt": dlt,
        "tot": tot,
        "ntr": ntr,
        "lrg": lrg,
        "avg_sz": avg_sz,
        "spr": spr,
        "dlt_5s": np.where(m5, dlt, 0.0),
        "tot_5s": np.where(m5, tot, 0.0),
        "dlt_15s": np.where(m15, dlt, 0.0),
        "tot_15s": np.where(m15, tot, 0.0),
        "dlt_30s": np.where(m30, dlt, 0.0),
        "tot_30s": np.where(m30, tot, 0.0),
        "ntr_15s": np.where(m15, ntr, 0.0),
        "lrg_15s": np.where(m15, lrg, 0.0),
        "spr_15s": np.where(m15, spr, np.nan),
        "pos_sec": (dlt > 0).astype(np.float64),
        "neg_sec": (dlt < 0).astype(np.float64),
        "n_sec": np.ones(len(df), dtype=np.float64),
    })

    g = tmp.groupby("bar_end", sort=True).agg({
        "dlt": "sum", "tot": "sum", "ntr": "sum", "lrg": "sum",
        "avg_sz": "mean", "spr": "mean",
        "dlt_5s": "sum", "tot_5s": "sum",
        "dlt_15s": "sum", "tot_15s": "sum",
        "dlt_30s": "sum", "tot_30s": "sum",
        "ntr_15s": "sum", "lrg_15s": "sum", "spr_15s": "mean",
        "pos_sec": "sum", "neg_sec": "sum", "n_sec": "sum",
    })

    out = pd.DataFrame(index=g.index)
    p = prefix.lower()

    out[f"{p}_b_dlt_ratio_5s"] = g["dlt_5s"] / g["tot_5s"].replace(0, np.nan)
    out[f"{p}_b_dlt_ratio_15s"] = g["dlt_15s"] / g["tot_15s"].replace(0, np.nan)
    out[f"{p}_b_dlt_ratio_30s"] = g["dlt_30s"] / g["tot_30s"].replace(0, np.nan)
    out[f"{p}_m_delta_ratio_1m"] = g["dlt"] / g["tot"].replace(0, np.nan)
    out[f"{p}_b_dlt_accel_15s_vs_60s"] = out[f"{p}_b_dlt_ratio_15s"] - out[f"{p}_m_delta_ratio_1m"]
    out[f"{p}_b_large_ntr_15s"] = g["lrg_15s"]
    out[f"{p}_b_ntr_share_15s"] = g["ntr_15s"] / g["ntr"].replace(0, np.nan)
    out[f"{p}_b_spread_15s"] = g["spr_15s"]

    for win in (3, 5, 15):
        r_dlt = g["dlt"].rolling(win, min_periods=1).sum()
        r_tot = g["tot"].rolling(win, min_periods=1).sum().replace(0, np.nan)
        ratio = r_dlt / r_tot
        out[f"{p}_m_delta_ratio_{win}m"] = ratio
        out[f"{p}_m_abs_delta_ratio_{win}m"] = ratio.abs()

    out[f"{p}_m_delta_accel"] = out[f"{p}_m_delta_ratio_3m"] - out[f"{p}_m_delta_ratio_15m"]
    out[f"{p}_m_sec_flow_bias"] = (g["pos_sec"] - g["neg_sec"]).abs() / g["n_sec"].replace(0, np.nan)

    # 20-bar relative microstructure ratios
    out[f"{p}_m_ntr_rel_20"] = g["ntr"] / g["ntr"].rolling(20, min_periods=5).median().replace(0, np.nan)
    out[f"{p}_m_large_ntr_rel_20"] = g["lrg"] / g["lrg"].rolling(20, min_periods=5).median().replace(0, np.nan)
    out[f"{p}_m_avg_sz_rel_20"] = g["avg_sz"] / g["avg_sz"].rolling(20, min_periods=5).median().replace(0, np.nan)
    out[f"{p}_m_spread_rel_20"] = g["spr"] / g["spr"].rolling(20, min_periods=5).median().replace(0, np.nan)
    out[f"{p}_m_burst_rel_20"] = g["ntr_15s"] / g["ntr_15s"].rolling(20, min_periods=5).median().replace(0, np.nan)
    return out


def compute_symbol_1m_basics(df: pd.DataFrame) -> pd.DataFrame:
    r"""Compute ATR(14), 5m EMA 9/20, and 5/15-bar ATR returns for ES/YM."""
    out = pd.DataFrame(index=df.index)
    prev_c = df["close"].shift(1)
    tr = pd.concat([(df["high"] - df["low"]).abs(), (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().clip(lower=0.25)

    c5 = df["close"].resample("5min", closed="right", label="right").last().dropna()
    ema9_5m = c5.ewm(span=9, adjust=False).mean().reindex(df.index, method="ffill")
    ema20_5m = c5.ewm(span=20, adjust=False).mean().reindex(df.index, method="ffill")

    out["dist_ema9_5m"] = (df["close"] - ema9_5m) / atr
    out["ema_spread_5m"] = (ema9_5m - ema20_5m) / atr
    out["abs_ema_spread_5m"] = out["ema_spread_5m"].abs()
    out["ret_5_atr"] = (df["close"] - df["close"].shift(5)) / atr
    out["ret_15_atr"] = (df["close"] - df["close"].shift(15)) / atr
    return out


def build_full_3index_matrix(data_dir: Path) -> pd.DataFrame:
    r"""Construct the full 137-feature matrix across NQ, ES, YM (1m + 1s micro)."""
    nq = load_nq_1m(data_dir / "NQ_1min_features.parquet")
    es = load_nq_1m(data_dir / "ES_1min_features.parquet")
    ym = load_nq_1m(data_dir / "YM_1min_features.parquet")

    df = nq.copy()
    df["tday"] = (df.index + pd.Timedelta(hours=6)).normalize()
    df["tday_str"] = df["tday"].dt.strftime("%Y-%m-%d")

    # 1m ATR & Volatility
    prev_c = df["close"].shift(1)
    tr = pd.concat([(df["high"] - df["low"]).abs(), (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().clip(lower=0.25)
    df["atr_rel_30"] = df["atr_14"] / df["atr_14"].rolling(30, min_periods=10).mean().replace(0, np.nan)
    df["vol_rel_20"] = df["volume"] / df["volume"].rolling(20, min_periods=5).median().replace(0, np.nan)
    df["is_low_vol"] = (df["atr_rel_30"] < 0.95).astype(float)

    hhmm = df.index.hour * 100 + df.index.minute
    df["is_rth"] = ((hhmm >= 930) & (hhmm < 1600)).astype(float)
    df["in_6_to_16"] = ((hhmm >= 600) & (hhmm <= 1600)).astype(int)

    # Candle geometry
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["bar_range_atr"] = (df["high"] - df["low"]) / df["atr_14"]
    df["body_ratio"] = ((df["close"] - df["open"]).abs() / rng).fillna(0.0)
    df["upper_wick_ratio"] = ((df["high"] - df[["open", "close"]].max(axis=1)) / rng).fillna(0.0)
    df["lower_wick_ratio"] = ((df[["open", "close"]].min(axis=1) - df["low"]) / rng).fillna(0.0)

    # 1m / 2m / 5m EMAs + 5m SMA 54
    ema9_1m = df["close"].ewm(span=9, adjust=False).mean()
    ema20_1m = df["close"].ewm(span=20, adjust=False).mean()

    c2 = df["close"].resample("2min", closed="right", label="right").last().dropna()
    ema9_2m = c2.ewm(span=9, adjust=False).mean().reindex(df.index, method="ffill")
    ema20_2m = c2.ewm(span=20, adjust=False).mean().reindex(df.index, method="ffill")

    agg5 = df[["high", "low", "close"]].resample("5min", closed="right", label="right").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    ema9_5m = agg5["close"].ewm(span=9, adjust=False).mean().reindex(df.index, method="ffill")
    ema20_5m = agg5["close"].ewm(span=20, adjust=False).mean().reindex(df.index, method="ffill")
    sma54_5m = agg5["close"].rolling(54).mean().reindex(df.index, method="ffill")

    for tf_lbl, e9, e20 in [("1m", ema9_1m, ema20_1m), ("2m", ema9_2m, ema20_2m), ("5m", ema9_5m, ema20_5m)]:
        df[f"dist_ema9_{tf_lbl}"] = (df["close"] - e9) / df["atr_14"]
        df[f"dist_ema20_{tf_lbl}"] = (df["close"] - e20) / df["atr_14"]
        df[f"ema_spread_{tf_lbl}"] = (e9 - e20) / df["atr_14"]
        df[f"abs_ema_spread_{tf_lbl}"] = df[f"ema_spread_{tf_lbl}"].abs()
        df[f"ema9_slope3_{tf_lbl}"] = (e9 - e9.shift(3)) / df["atr_14"]
        df[f"ema9_slope10_{tf_lbl}"] = (e9 - e9.shift(10)) / df["atr_14"]

    # EMA stacks & streak counters
    df["bear_stack"] = ((ema9_1m < ema20_1m) & (ema9_2m < ema20_2m) & (ema9_5m < ema20_5m)).astype(float)
    df["bull_stack"] = ((ema9_1m > ema20_1m) & (ema9_2m > ema20_2m) & (ema9_5m > ema20_5m)).astype(float)
    df["any_stack"] = ((df["bear_stack"] == 1) | (df["bull_stack"] == 1)).astype(float)
    df["bear_1m2m"] = ((ema9_1m < ema20_1m) & (ema9_2m < ema20_2m) & (df["close"] < ema9_5m)).astype(float)

    # Consecutive bars in stack
    b_grp = (df["bear_stack"] != df["bear_stack"].shift(1)).cumsum()
    df["bars_in_bear_stack"] = df.groupby(b_grp).cumcount() + 1
    df.loc[df["bear_stack"] == 0, "bars_in_bear_stack"] = 0.0
    u_grp = (df["bull_stack"] != df["bull_stack"].shift(1)).cumsum()
    df["bars_in_bull_stack"] = df.groupby(u_grp).cumcount() + 1
    df.loc[df["bull_stack"] == 0, "bars_in_bull_stack"] = 0.0

    # 5m SMA 54 chop zone
    df["in_5m_sma54_chop"] = ((df["close"] >= np.minimum(ema9_5m, sma54_5m)) & (df["close"] <= np.maximum(ema9_5m, sma54_5m))).astype(float)

    # 5m breakout flags
    hi_5 = df["high"].rolling(5).max()
    lo_5 = df["low"].rolling(5).min()
    df["at_5m_high"] = (df["high"] >= hi_5).astype(float)
    df["at_5m_low"] = (df["low"] <= lo_5).astype(float)
    df["fresh_bull_5m_break"] = ((df["close"] > df["high"].shift(1).rolling(5).max()) & (df["close"].shift(1) <= df["high"].shift(2).rolling(5).max())).astype(float)
    df["fresh_bear_5m_break"] = ((df["close"] < df["low"].shift(1).rolling(5).min()) & (df["close"].shift(1) >= df["low"].shift(2).rolling(5).min())).astype(float)

    # Returns, efficiency ratios, overlap ratios
    for w in (5, 10, 15, 30):
        df[f"ret_{w}_atr"] = (df["close"] - df["close"].shift(w)) / df["atr_14"]
        df[f"abs_ret_{w}_atr"] = df[f"ret_{w}_atr"].abs()
        net = (df["close"] - df["close"].shift(w)).abs()
        path = df["close"].diff().abs().rolling(w).sum().replace(0, np.nan)
        df[f"er_{w}"] = (net / path).fillna(0.0)

    ov = (np.minimum(df["high"], df["high"].shift(1)) - np.maximum(df["low"], df["low"].shift(1))).clip(lower=0.0)
    ov_r = (ov / rng).fillna(0.0)
    df["overlap_ratio_5"] = ov_r.rolling(5).mean()
    df["overlap_ratio_15"] = ov_r.rolling(15).mean()

    # Globex VWAP & Z-score
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].clip(lower=0.0)
    cum_v = vol.groupby(df["tday_str"]).cumsum().replace(0, np.nan)
    cum_pv = (tp * vol).groupby(df["tday_str"]).cumsum()
    cum_pv2 = ((tp ** 2) * vol).groupby(df["tday_str"]).cumsum()
    vwap = (cum_pv / cum_v).ffill()
    vstd = np.sqrt(((cum_pv2 / cum_v) - (vwap ** 2)).clip(lower=0.0).fillna(0.0))
    df["vwap_z"] = (df["close"] - vwap) / vstd.replace(0, np.nan)
    df["abs_vwap_z"] = df["vwap_z"].abs()
    df["vwap_z_slope5"] = df["vwap_z"] - df["vwap_z"].shift(5)
    df["vwap_band_level"] = np.floor(df["abs_vwap_z"].fillna(0.0)).clip(upper=2.0)
    df["dist_to_vwap_atr"] = (df["close"] - vwap).abs() / df["atr_14"]

    # Cross-index ES & YM 1m features
    es_b = compute_symbol_1m_basics(es).reindex(df.index, method="ffill")
    ym_b = compute_symbol_1m_basics(ym).reindex(df.index, method="ffill")
    df["es_dist_ema9_5m"] = es_b["dist_ema9_5m"]
    df["es_ema_spread_5m"] = es_b["ema_spread_5m"]
    df["abs_es_ema_spread_5m"] = es_b["abs_ema_spread_5m"]
    df["ym_dist_ema9_5m"] = ym_b["dist_ema9_5m"]
    df["ym_ema_spread_5m"] = ym_b["ema_spread_5m"]
    df["abs_ym_ema_spread_5m"] = ym_b["abs_ema_spread_5m"]

    df["nq_minus_es_5"] = df["ret_5_atr"] - es_b["ret_5_atr"]
    df["nq_minus_es_15"] = df["ret_15_atr"] - es_b["ret_15_atr"]
    df["nq_minus_ym_5"] = df["ret_5_atr"] - ym_b["ret_5_atr"]
    df["nq_minus_ym_15"] = df["ret_15_atr"] - ym_b["ret_15_atr"]

    df["idx_align_5m"] = np.sign(df["dist_ema9_5m"]) + np.sign(df["es_dist_ema9_5m"]) + np.sign(df["ym_dist_ema9_5m"])
    df["abs_idx_align_5m"] = df["idx_align_5m"].abs()

    # 1-second microstructure rollups for NQ, ES, YM
    nq_m = roll_1s_to_1m(data_dir / "NQ_1s_micro.parquet", "nq")
    es_m = roll_1s_to_1m(data_dir / "ES_1s_micro.parquet", "es")
    ym_m = roll_1s_to_1m(data_dir / "YM_1s_micro.parquet", "ym")

    # Restrict to the overlap range where 1s microstructure exists
    m_start = max(nq_m.index.min(), es_m.index.min(), ym_m.index.min())
    m_end = min(nq_m.index.max(), es_m.index.max(), ym_m.index.max())
    df = df.loc[(df.index >= m_start) & (df.index <= m_end)].copy()

    df = pd.concat([
        df,
        nq_m.reindex(df.index),
        es_m.reindex(df.index),
        ym_m.reindex(df.index),
    ], axis=1)

    # Cross-index microstructure differentials & alignment
    df["nq_minus_es_burst_15s"] = df["nq_b_dlt_ratio_15s"] - df["es_b_dlt_ratio_15s"]
    df["nq_minus_ym_burst_15s"] = df["nq_b_dlt_ratio_15s"] - df["ym_b_dlt_ratio_15s"]
    df["nq_minus_es_delta_5m"] = df["nq_m_delta_ratio_5m"] - df["es_m_delta_ratio_5m"]
    df["nq_minus_ym_delta_5m"] = df["nq_m_delta_ratio_5m"] - df["ym_m_delta_ratio_5m"]

    df["idx_burst_align_15s"] = (
        np.sign(df["nq_b_dlt_ratio_15s"].fillna(0)) +
        np.sign(df["es_b_dlt_ratio_15s"].fillna(0)) +
        np.sign(df["ym_b_dlt_ratio_15s"].fillna(0))
    )
    df["idx_delta_align_5m"] = (
        np.sign(df["nq_m_delta_ratio_5m"].fillna(0)) +
        np.sign(df["es_m_delta_ratio_5m"].fillna(0)) +
        np.sign(df["ym_m_delta_ratio_5m"].fillna(0))
    )
    df["abs_idx_delta_align_5m"] = df["idx_delta_align_5m"].abs()

    df["delta_div_long"] = ((df["at_5m_low"] == 1) & (df["nq_b_dlt_ratio_15s"] > 0)).astype(float)
    df["delta_div_short"] = ((df["at_5m_high"] == 1) & (df["nq_b_dlt_ratio_15s"] < 0)).astype(float)

    print(f"[Matrix] Built {len(df):,} aligned 3-index 1m bars ({df.index[0]} -> {df.index[-1]})")
    return df


def attach_regime_probs(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    r"""Run the bundle's regime model (if present) to populate prob_chop/trend_up/trend_down."""
    reg = bundle.get("regime_model") or bundle.get("regime")
    if reg is None:
        return df

    model = reg.get("model") or reg.get("pipeline") if isinstance(reg, dict) else reg
    feats = (reg.get("features") if isinstance(reg, dict) else None) or bundle.get("regime_features")
    if model is None or not feats:
        return df

    missing = [f for f in feats if f not in df.columns]
    X = df.reindex(columns=feats).replace([np.inf, -np.inf], np.nan)
    print(f"[Regime] Scoring regime model ({len(feats)} feats, {len(missing)} missing)...")
    probs = model.predict_proba(X)
    classes = list(getattr(model, "classes_", []))

    # Map classes to prob_chop, prob_trend_up, prob_trend_down
    col_map = {}
    for idx_c, cls in enumerate(classes):
        s = str(cls).lower()
        if "chop" in s or cls == 0:
            col_map["prob_chop"] = idx_c
        elif "up" in s or cls == 1:
            col_map["prob_trend_up"] = idx_c
        elif "down" in s or cls == 2 or cls == -1:
            col_map["prob_trend_down"] = idx_c

    if len(col_map) == 3:
        for k, idx_c in col_map.items():
            df[k] = probs[:, idx_c]
    elif probs.shape[1] == 3:
        df["prob_chop"], df["prob_trend_up"], df["prob_trend_down"] = probs[:, 0], probs[:, 1], probs[:, 2]
    return df


def eval_mask(df: pd.DataFrame, mask: pd.Series, side: int = 1, stop_atr: float = 1.5, target_atr: float = 2.0) -> dict:
    idx = np.flatnonzero(mask.values)
    c, h, l, atr = df["close"].values, df["high"].values, df["low"].values, df["atr_14"].values
    n_tot = len(df)
    r_list = []
    last_i = -999999
    for i in idx:
        if i - last_i < COOLDOWN_BARS or i + HORIZON_BARS >= n_tot:
            continue
        risk, reward = stop_atr * atr[i], target_atr * atr[i]
        if not np.isfinite(risk) or risk <= 0.25:
            continue
        last_i = i
        entry = c[i]
        sl_px = entry - risk if side == 1 else entry + risk
        tp_px = entry + reward if side == 1 else entry - reward
        pnl = None
        for k in range(i + 1, i + HORIZON_BARS + 1):
            hit_sl = (l[k] <= sl_px) if side == 1 else (h[k] >= sl_px)
            hit_tp = (h[k] >= tp_px) if side == 1 else (l[k] <= tp_px)
            if hit_sl:
                pnl = -risk
                break
            if hit_tp:
                pnl = reward
                break
        if pnl is None:
            pnl = (c[i + HORIZON_BARS] - entry) * side
        r_list.append((pnl - FRICTION_PTS) / risk)

    if not r_list:
        return {"n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan, "tot_r": 0.0}
    arr = np.array(r_list, dtype=np.float64)
    gw, gl = arr[arr > 0].sum(), -arr[arr < 0].sum()
    return {
        "n": int(len(arr)),
        "win_pct": round(100.0 * (arr > 0).mean(), 1),
        "ev_r": round(float(arr.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "tot_r": round(float(arr.sum()), 2),
    }


def main():
    data_dir = Path("data")
    bundle_path = data_dir / "copilot_live_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing {bundle_path}")

    bundle = joblib.load(bundle_path)
    print(f"[Bundle] Loaded {bundle_path.name} | top keys: {list(bundle.keys())}")

    df = build_full_3index_matrix(data_dir)
    df = attach_regime_probs(df, bundle)

    spec_dict = bundle.get("specialists") or bundle.get("models") or bundle
    mr_key = next((k for k in spec_dict.keys() if "long_mr" in str(k).lower()), None)
    if mr_key is None:
        raise KeyError(f"No long_mr specialist found in {list(spec_dict.keys())}")

    spec = spec_dict[mr_key]
    model = spec.get("model") or spec.get("pipeline") or spec.get("estimator") if isinstance(spec, dict) else spec
    req_feats = (spec.get("features") if isinstance(spec, dict) else None) or bundle.get("required_features")
    stop_atr = float(spec.get("stop_atr", 1.5)) if isinstance(spec, dict) else 1.5
    target_atr = float(spec.get("target_atr", 2.0)) if isinstance(spec, dict) else 2.0

    # Inspect thresholds stored in bundle
    thr = None
    if isinstance(spec, dict):
        for tk in ("threshold", "p85_threshold", "p80_threshold", "alert_threshold", "thr"):
            if tk in spec and spec[tk] is not None:
                thr = float(spec[tk])
                break
        if thr is None and isinstance(spec.get("thresholds"), dict):
            thr = float(spec["thresholds"].get("p85") or spec["thresholds"].get("p80") or next(iter(spec["thresholds"].values())))

    missing = [f for f in req_feats if f not in df.columns]
    print(f"[Specialist] {mr_key} | feats={len(req_feats)} | missing={len(missing)} | stop={stop_atr} / tgt={target_atr} | bundle_thr={thr}")
    if missing:
        print(f"             Missing cols: {missing}")

    # Score full 06:00–16:00 ET window where base MR condition holds (vwap_z <= -1.25)
    base_zone = (df["in_6_to_16"] == 1) & (df["vwap_z"] <= -1.25)
    idx_zone = np.flatnonzero(base_zone.values)
    X_zone = df.reindex(columns=req_feats).iloc[idx_zone].replace([np.inf, -np.inf], np.nan)
    probs = model.predict_proba(X_zone)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_zone)

    prob_s = pd.Series(np.nan, index=df.index)
    prob_s.iloc[idx_zone] = probs

    # 75/25 chronological split by trading day
    days = sorted(df["tday_str"].unique())
    split_idx = int(len(days) * 0.75)
    dev_days, lkb_days = set(days[:split_idx]), set(days[split_idx:])
    is_dev = df["tday_str"].isin(dev_days)
    is_lkb = df["tday_str"].isin(lkb_days)
    print(f"[Split] Total 3-index days: {len(days)} | Dev: {len(dev_days)} ({days[0]}..{days[split_idx-1]}) | "
          f"Lockbox: {len(lkb_days)} ({days[split_idx]}..{days[-1]})\n")

    dev_p = prob_s[is_dev].dropna()
    eval_thrs = []
    if thr is not None:
        eval_thrs.append((f"Bundle ({thr:.3f})", thr))
    eval_thrs.append((f"Dev p80 ({dev_p.quantile(0.80):.3f})", float(dev_p.quantile(0.80))))
    eval_thrs.append((f"Dev p85 ({dev_p.quantile(0.85):.3f})", float(dev_p.quantile(0.85))))

    pd.set_option("display.width", 160)
    for t_label, t_val in eval_thrs:
        fired = prob_s >= t_val
        print(f"=== {mr_key} @ {t_label} (06:00–16:00 ET | SL {stop_atr} / TP {target_atr} ATR) ===")
        rows = []
        for rule_name, m in [
            ("1. Baseline (ALL fired)", fired),
            ("2. KEEP: Veto bear_stack == 1", fired & (df["bear_stack"] == 0)),
            ("3. BLOCKED: bear_stack == 1 only", fired & (df["bear_stack"] == 1)),
            ("4. KEEP: Veto bear_1m2m == 1", fired & (df["bear_1m2m"] == 0)),
            ("5. KEEP: Veto 5m SMA54 chop", fired & (df["in_5m_sma54_chop"] == 0)),
            ("6. Breakdown: Pre-Market (06:00-09:29) + Veto", fired & (df["bear_stack"] == 0) & (df["is_rth"] == 0)),
            ("7. Breakdown: RTH (09:30-16:00) + Veto", fired & (df["bear_stack"] == 0) & (df["is_rth"] == 1)),
        ]:
            ds = eval_mask(df, m & is_dev, side=1, stop_atr=stop_atr, target_atr=target_atr)
            ls = eval_mask(df, m & is_lkb, side=1, stop_atr=stop_atr, target_atr=target_atr)
            rows.append({
                "Rule": rule_name,
                "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_PF": ds["pf"], "Dev_TotR": ds["tot_r"],
                "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"], "Lkb_TotR": ls["tot_r"],
            })
        print(pd.DataFrame(rows).to_string(index=False))
        print()


if __name__ == "__main__":
    main()
    