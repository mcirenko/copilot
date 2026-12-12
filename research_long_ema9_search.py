r"""
Feruza Pillar 3B — Systematic Dev-Only Search for a Profitable Long EMA 9 Setup
===============================================================================

Strict Anti-Overfit Protocol (`AGENTS.md` §4):
  * Evaluates 6 distinct Long EMA 9 / Bull-Trend Pullback trigger archetypes
    across 6 stop/target geometries (1.0/1.5 up to 1.5/2.5 ATR, 20m–30m horizons),
    with 50+ zero-lookahead structural, intraday-level, cross-index, and 1s
    microstructure features, across 4 regularized model families:
      1. L2 Logistic Regression (C=0.03, binary win/loss)
      2. Ridge Regression (alpha=50, continuous Net R)
      3. Regularized LightGBM Classifier (max_depth=3, num_leaves=7, min_child=40)
      4. Regularized LightGBM Regressor (max_depth=3, num_leaves=7, continuous Net R)
  * STRICTLY DEV-ONLY (first 75% = 90 trading days) during search & selection.
    The final 31-day Lockbox is saved into `data/long_ema9_search_events.parquet`
    but NOT inspected or touched here — preventing Lockbox snooping!
  * Conservative same-second SL/TP tie-break (`sl_i <= tp_i` -> SL HIT), 0.75-pt
    round-trip friction (matching `short_ema9_pb_1s`), and +2s reaction-delay
    stress testing on every candidate.

Usage:
  python research_long_ema9_search.py
"""

from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from intraday_levels import add_intraday_level_columns
from research_task1_live_mr_veto import compute_symbol_1m_basics, roll_1s_to_1m
from research_voice_hypotheses import build_features, load_nq_1m

warnings.filterwarnings("ignore")

FRICTION_PTS = 0.75  # Conservative 3-tick friction (matches short_ema9_pb_1s)
COOLDOWN_SEC = 180

# (name, stop_atr, target_atr, horizon_sec)
GEOMETRIES = [
    ("1.0/1.5", 1.0, 1.5, 1200),
    ("1.0/2.0", 1.0, 2.0, 1200),
    ("1.25/1.75", 1.25, 1.75, 1500),
    ("1.5/1.5", 1.5, 1.5, 1800),
    ("1.5/2.0", 1.5, 2.0, 1800),
    ("1.5/2.5", 1.5, 2.5, 1800),
]

META_COLS = {
    "trigger", "tday", "sec_end_et", "drift_2s", "mae_atr", "mfe_atr",
} | {g[0] for g in GEOMETRIES} | {f"{g[0]}_+2s" for g in GEOMETRIES}


def to_unix_seconds(series_dt: pd.Series) -> np.ndarray:
    utc = series_dt.dt.tz_convert("UTC")
    return ((utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)


def summarize(r_vals: np.ndarray, stop_atr: float) -> dict[str, float]:
    r_vals = r_vals[np.isfinite(r_vals)]
    if len(r_vals) == 0:
        return {"n": 0, "win": np.nan, "ev_r": np.nan, "pf": np.nan, "ev_atr": np.nan, "tot_atr": 0.0}
    gw = r_vals[r_vals > 0].sum()
    gl = -r_vals[r_vals < 0].sum()
    av = r_vals * stop_atr
    return {
        "n": int(len(r_vals)),
        "win": round(100.0 * (r_vals > 0).mean(), 1),
        "ev_r": round(float(r_vals.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "ev_atr": round(float(av.mean()), 4),
        "tot_atr": round(float(av.sum()), 2),
    }


def resolve_long_all_geoms(
    i_trig: int,
    c: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    ts_sec: np.ndarray,
    atr: float,
) -> dict[str, float] | None:
    r"""Resolve all 6 geometries at +0s and +2s delay + 20m MAE/MFE (in ATR)."""
    n = len(c)
    if atr <= 0.25 or i_trig >= n - 2:
        return None

    # Find +2s entry index once
    i_ent_2 = int(np.searchsorted(ts_sec, ts_sec[i_trig] + 2, side="left"))
    has_2s = (i_ent_2 < n - 1) and ((ts_sec[i_ent_2] - ts_sec[i_trig]) <= 17)

    entry0 = float(c[i_trig])
    entry2 = float(c[i_ent_2]) if has_2s else np.nan
    drift_2s = (entry2 - entry0) if has_2s else np.nan

    out: dict[str, float] = {"drift_2s": drift_2s}

    # Pre-compute horizon end indices
    j_cache: dict[tuple[int, int], int] = {}
    for gname, s_atr, t_atr, h_sec in GEOMETRIES:
        risk = s_atr * atr
        reward = t_atr * atr

        for d_lbl, i_ent, ent_px in (("", i_trig, entry0), ("_+2s", i_ent_2, entry2)):
            if d_lbl and not has_2s:
                out[f"{gname}{d_lbl}"] = np.nan
                continue
            key = (i_ent, h_sec)
            if key not in j_cache:
                j_cache[key] = int(np.searchsorted(ts_sec, ts_sec[i_ent] + h_sec, side="right"))
            j_end = j_cache[key]
            if j_end <= i_ent + 1:
                out[f"{gname}{d_lbl}"] = np.nan
                continue

            fut_h = h[i_ent + 1:j_end]
            fut_l = l[i_ent + 1:j_end]
            last_c = float(c[j_end - 1])

            sl_hits = np.flatnonzero(fut_l <= ent_px - risk)
            tp_hits = np.flatnonzero(fut_h >= ent_px + reward)
            sl_i = int(sl_hits[0]) if len(sl_hits) else 999999
            tp_i = int(tp_hits[0]) if len(tp_hits) else 999999

            if sl_i == 999999 and tp_i == 999999:
                pnl = last_c - ent_px
            elif sl_i <= tp_i:
                pnl = -risk
            else:
                pnl = reward

            out[f"{gname}{d_lbl}"] = (pnl - FRICTION_PTS) / risk

            # Record 20m MAE/MFE on primary 1.0/1.5 +0s
            if gname == "1.0/1.5" and d_lbl == "":
                end_hit = min(sl_i, tp_i, len(fut_l) - 1)
                out["mae_atr"] = float(max(0.0, (ent_px - fut_l[:end_hit + 1].min()) / atr))
                out["mfe_atr"] = float(max(0.0, (fut_h[:end_hit + 1].max() - ent_px) / atr))

    if not np.isfinite(out.get("1.0/1.5", np.nan)):
        return None
    return out


def build_rich_1m_context(data_dir: Path) -> pd.DataFrame:
    r"""Build zero-lookahead 1m NQ + ES + YM + intraday level + trend quality context."""
    print("[1/4] Building enriched 1m structural, trend-quality, and intraday-level context...")
    df_1m = build_features(load_nq_1m(data_dir / "NQ_1min_features.parquet"))
    es_1m = compute_symbol_1m_basics(load_nq_1m(data_dir / "ES_1min_features.parquet")).reindex(df_1m.index, method="ffill")
    ym_1m = compute_symbol_1m_basics(load_nq_1m(data_dir / "YM_1min_features.parquet")).reindex(df_1m.index, method="ffill")

    # Add Pillar 1 zero-lookahead intraday levels (ETH PDH/PDL, ONH/ONL, IBH/IBL)
    tmp_lvl = pd.DataFrame({
        "bar_end_et": df_1m.index,
        "trading_day": df_1m["tday"].dt.strftime("%Y-%m-%d").values,
        "high": df_1m["high"].values,
        "low": df_1m["low"].values,
        "vwap": df_1m["vwap"].values,
        "vwap_std": df_1m["vwap_std"].values,
    }, index=df_1m.index)
    tmp_lvl = add_intraday_level_columns(tmp_lvl)
    for col in ("lvl_eth_pdh", "lvl_eth_pdl", "lvl_onh", "lvl_onl", "lvl_ibh", "lvl_ibl"):
        df_1m[col] = tmp_lvl[col].values

    atr = df_1m["atr_14"].clip(lower=0.25)

    # Trend structure & slopes
    df_1m["dist_ema9_1m"] = (df_1m["close"] - df_1m["ema9_1m"]) / atr
    df_1m["dist_ema20_1m"] = (df_1m["close"] - df_1m["ema20_1m"]) / atr
    df_1m["dist_ema9_2m"] = (df_1m["close"] - df_1m["ema9_2m"]) / atr
    df_1m["dist_ema9_5m"] = (df_1m["close"] - df_1m["ema9_5m"]) / atr
    df_1m["ema_spread_1m_atr"] = (df_1m["ema9_1m"] - df_1m["ema20_1m"]) / atr
    df_1m["ema_spread_2m_atr"] = (df_1m["ema9_2m"] - df_1m["ema20_2m"]) / atr
    df_1m["ema_spread_5m_atr"] = (df_1m["ema9_5m"] - df_1m["ema20_5m"]) / atr
    df_1m["ema_spread_5m_chg5"] = df_1m["ema_spread_5m_atr"] - df_1m["ema_spread_5m_atr"].shift(5)
    df_1m["ema9_slope3_1m"] = (df_1m["ema9_1m"] - df_1m["ema9_1m"].shift(3)) / atr
    df_1m["ema9_slope10_1m"] = (df_1m["ema9_1m"] - df_1m["ema9_1m"].shift(10)) / atr
    df_1m["ema9_slope3_2m"] = (df_1m["ema9_2m"] - df_1m["ema9_2m"].shift(6)) / atr
    df_1m["ema9_slope3_5m"] = (df_1m["ema9_5m"] - df_1m["ema9_5m"].shift(15)) / atr

    # Setup freshness & breakout state
    s_bs = df_1m["bull_stack"]
    df_1m["bars_in_bull_stack"] = s_bs.groupby((s_bs != s_bs.shift()).cumsum()).cumsum()
    above_5m = (df_1m["close"] > df_1m["ema9_5m"]).astype(int)
    df_1m["fresh_bull_5m_break"] = ((above_5m == 1) & (above_5m.shift(3) == 0)).astype(int)
    is_1m2m_bull = (df_1m["ema9_1m"] > df_1m["ema20_1m"]) & (df_1m["ema9_2m"] > df_1m["ema20_2m"])
    df_1m["is_transition_bull"] = (
        is_1m2m_bull
        & (df_1m["bull_stack"] == 0)
        & ((df_1m["ema_spread_5m_chg5"] > 0.05) | (df_1m["close"] > df_1m["ema9_5m"]))
    ).astype(int)
    df_1m["bull_5m_trend"] = (df_1m["ema9_5m"] > df_1m["ema20_5m"]).astype(int)

    # VWAP, returns, chop/overlap, volume
    df_1m["above_vwap"] = (df_1m["close"] > df_1m["vwap"]).astype(float)
    df_1m["vwap_z_slope5"] = df_1m["vwap_z"] - df_1m["vwap_z"].shift(5)
    df_1m["ret_5_atr"] = (df_1m["close"] - df_1m["close"].shift(5)) / atr
    df_1m["ret_15_atr"] = (df_1m["close"] - df_1m["close"].shift(15)) / atr
    df_1m["ret_30_atr"] = (df_1m["close"] - df_1m["close"].shift(30)) / atr

    # Overlap ratio (chop detector): sum of bar ranges / net high-low span
    bar_rng = (df_1m["high"] - df_1m["low"]).clip(lower=0.25)
    for w in (5, 15):
        span = (df_1m["high"].rolling(w).max() - df_1m["low"].rolling(w).min()).clip(lower=0.25)
        df_1m[f"overlap_ratio_{w}"] = (span / bar_rng.rolling(w).sum()).clip(0.0, 1.0)
    df_1m["vol_rel_20"] = df_1m["volume"] / df_1m["volume"].rolling(20, min_periods=5).median().replace(0, np.nan)
    df_1m["atr_rel_30"] = atr / atr.rolling(30, min_periods=10).median().replace(0, np.nan)

    # Intraday magnet distances (signed ATR: positive = level above price)
    df_1m["dist_onh_atr"] = (df_1m["lvl_onh"] - df_1m["close"]) / atr
    df_1m["dist_onl_atr"] = (df_1m["close"] - df_1m["lvl_onl"]) / atr
    df_1m["dist_pdh_atr"] = (df_1m["lvl_eth_pdh"] - df_1m["close"]) / atr
    df_1m["dist_pdl_atr"] = (df_1m["close"] - df_1m["lvl_eth_pdl"]) / atr
    df_1m["dist_ibh_atr"] = (df_1m["lvl_ibh"] - df_1m["close"]) / atr
    df_1m["above_onh"] = (df_1m["close"] > df_1m["lvl_onh"]).astype(float)
    df_1m["above_pdh"] = (df_1m["close"] > df_1m["lvl_eth_pdh"]).astype(float)

    # Room to nearest opposing resistance ABOVE price
    res_cols = [
        "ema20_1m", "ema9_2m", "ema20_2m", "ema9_5m", "ema20_5m", "ema40_5m",
        "vwap", "vwap_up1", "vwap_up2", "lvl_eth_pdh", "lvl_eth_pdl",
        "lvl_onh", "lvl_ibh", "datr_80_hi", "datr_100_hi",
    ]
    c_arr = df_1m["close"].to_numpy(np.float64)[:, None]
    atr_arr = atr.to_numpy(np.float64)[:, None]
    lv_mat = df_1m[res_cols].to_numpy(np.float64)
    dist_mat = (lv_mat - c_arr) / atr_arr
    dist_mat = np.where((dist_mat > 0.05) & np.isfinite(dist_mat), dist_mat, np.inf)
    min_dist = np.min(dist_mat, axis=1)
    df_1m["room_to_resistance_atr"] = np.where(np.isfinite(min_dist), np.minimum(min_dist, 8.0), 8.0)

    # Prior 15m bullish EMA9 touch count
    touched_ema9 = (
        (df_1m["low"] <= df_1m["ema9_1m"] + 0.15 * atr)
        & (df_1m["close"] >= df_1m["ema9_1m"] - 0.10 * atr)
    ).astype(int)
    df_1m["ema9_touch_cnt_15m"] = touched_ema9.rolling(15, min_periods=1).sum()

    # Cross-index 1m structure
    df_1m["es_dist_ema9_5m"] = es_1m["dist_ema9_5m"]
    df_1m["es_ema_spread_5m"] = es_1m["ema_spread_5m"]
    df_1m["ym_dist_ema9_5m"] = ym_1m["dist_ema9_5m"]
    df_1m["ym_ema_spread_5m"] = ym_1m["ema_spread_5m"]
    df_1m["nq_minus_es_5"] = df_1m["ret_5_atr"] - es_1m["ret_5_atr"]
    df_1m["nq_minus_ym_5"] = df_1m["ret_5_atr"] - ym_1m["ret_5_atr"]
    df_1m["idx_align_5m"] = (
        np.sign(df_1m["dist_ema9_5m"])
        + np.sign(df_1m["es_dist_ema9_5m"])
        + np.sign(df_1m["ym_dist_ema9_5m"])
    )

    mod = df_1m.index.hour * 60 + df_1m.index.minute
    df_1m["min_from_open"] = (mod - 570).astype(float)
    df_1m["is_rth"] = ((mod >= 570) & (mod <= 960)).astype(int)
    df_1m["is_lunch"] = ((mod >= 720) & (mod <= 840)).astype(int)  # 12:00-14:00 ET

    # Roll up NQ, ES, YM 1s microstructure for 1m-closed order-flow features
    print("[2/4] Rolling up NQ, ES & YM 1s microstructure...")
    nq_m = roll_1s_to_1m(data_dir / "NQ_1s_micro.parquet", "nq")[["nq_m_delta_ratio_1m", "nq_m_delta_ratio_5m", "nq_b_spread_15s"]]
    es_m = roll_1s_to_1m(data_dir / "ES_1s_micro.parquet", "es")[["es_b_dlt_ratio_15s", "es_m_delta_ratio_5m"]]
    ym_m = roll_1s_to_1m(data_dir / "YM_1s_micro.parquet", "ym")[["ym_b_dlt_ratio_15s", "ym_m_delta_ratio_5m"]]
    df_1m = pd.concat([df_1m, nq_m.reindex(df_1m.index), es_m.reindex(df_1m.index), ym_m.reindex(df_1m.index)], axis=1)
    df_1m["idx_delta_align_5m"] = (
        np.sign(df_1m["nq_m_delta_ratio_5m"].fillna(0))
        + np.sign(df_1m["es_m_delta_ratio_5m"].fillna(0))
        + np.sign(df_1m["ym_m_delta_ratio_5m"].fillna(0))
    )

    keep_cols = [
        "open", "high", "low", "close",
        "atr_14", "atr_rel_30", "ema9_1m", "ema20_1m", "ema9_2m", "ema20_2m", "ema9_5m", "ema20_5m",
        "bull_stack", "bull_1m2m", "bull_5m_trend", "is_transition_bull",
        "bars_in_bull_stack", "fresh_bull_5m_break", "in_5m_sma54_chop", "sup_confluence",
        "above_vwap", "vwap_std", "vwap_z", "vwap_z_slope5",
        "rsi_14", "bear_rsi_div_recent", "bull_rsi_div_recent", "er_10",
        "overlap_ratio_5", "overlap_ratio_15", "vol_rel_20",
        "ret_5_atr", "ret_15_atr", "ret_30_atr",
        "is_open_buffer", "is_rth", "is_lunch", "min_from_open", "atr_used_pct",
        "dist_ema9_1m", "dist_ema20_1m", "dist_ema9_2m", "dist_ema9_5m",
        "ema_spread_1m_atr", "ema_spread_2m_atr", "ema_spread_5m_atr", "ema_spread_5m_chg5",
        "ema9_slope3_1m", "ema9_slope10_1m", "ema9_slope3_2m", "ema9_slope3_5m",
        "dist_onh_atr", "dist_onl_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_ibh_atr",
        "above_onh", "above_pdh", "room_to_resistance_atr", "ema9_touch_cnt_15m",
        "es_dist_ema9_5m", "es_ema_spread_5m", "ym_dist_ema9_5m", "ym_ema_spread_5m",
        "nq_minus_es_5", "nq_minus_ym_5", "idx_align_5m", "idx_delta_align_5m",
        "nq_m_delta_ratio_1m", "nq_m_delta_ratio_5m", "nq_b_spread_15s",
        "es_b_dlt_ratio_15s", "es_m_delta_ratio_5m",
        "ym_b_dlt_ratio_15s", "ym_m_delta_ratio_5m",
    ]
    df_lvl = df_1m[keep_cols].reset_index().rename(columns={df_1m.index.name or "index": "bar_end_et"})
    df_lvl["bar_end_et"] = pd.to_datetime(df_lvl["bar_end_et"])
    return df_lvl.sort_values("bar_end_et")


def make_event_record(
    trig_name: str,
    tday_str: str,
    i: int,
    m: pd.DataFrame,
    dlt_5s: np.ndarray,
    dlt_15s: np.ndarray,
    dlt_60s: np.ndarray,
    lrg_15s: np.ndarray,
    res: dict[str, float],
) -> dict:
    row = m.iloc[i]
    atr = float(row["atr_14"])
    o_px, h_px, l_px, c_px = float(row["o"]), float(row["h"]), float(row["l"]), float(row["c"])
    rec = {
        "trigger": trig_name,
        "tday": tday_str,
        "sec_end_et": str(row["sec_end_et"]),
        # 1s microstructure features
        "dlt_5s": float(dlt_5s[i]),
        "dlt_15s": float(dlt_15s[i]),
        "dlt_60s": float(dlt_60s[i]),
        "dlt_accel_5v15": float(dlt_5s[i] - dlt_15s[i]),
        "dlt_accel_15v60": float(dlt_15s[i] - dlt_60s[i]),
        "lrg_15s": float(lrg_15s[i]),
        "sec_body_atr": (c_px - o_px) / atr,
        "sec_lower_wick_atr": (min(o_px, c_px) - l_px) / atr,
        "sec_dist_ema9_1m": (c_px - float(row["ema9_1m"])) / atr,
        "sec_dist_ema9_2m": (c_px - float(row["ema9_2m"])) / atr,
        "sec_dist_ema9_5m": (c_px - float(row["ema9_5m"])) / atr,
    }
    # Attach 1m structural / cross-index / magnet features (excluding raw prices)
    skip = {"bar_end_et", "open", "high", "low", "close", "ema9_1m", "ema20_1m", "ema9_2m", "ema20_2m", "ema9_5m", "ema20_5m"}
    for col in m.columns:
        if col in ("sec_end_et", "trading_day", "o", "h", "l", "c", "buy_v", "sell_v", "large_ntr") or col in skip:
            continue
        rec[col] = float(row[col]) if pd.notna(row[col]) else np.nan
    rec.update(res)
    return rec


def eval_models_dev_only(
    dev_df: pd.DataFrame,
    geom: str,
    stop_atr: float,
    feat_cols: list[str],
) -> list[dict]:
    r"""
    Purged 6-fold chronological Dev walk-forward OOF across 4 model families.
    NEVER inspects Lockbox! Returns ranked model summaries.
    """
    sub = dev_df.dropna(subset=[geom, f"{geom}_+2s"]).reset_index(drop=True)
    if len(sub) < 180:
        return []

    udays = sorted(sub["tday"].unique())
    if len(udays) < 25:
        return []

    bounds = np.linspace(0, len(udays), 7, dtype=int)
    X_all = sub[feat_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y_cls = (sub[geom].to_numpy(dtype=np.float64) > 0.0).astype(int)
    y_reg = np.clip(sub[geom].to_numpy(dtype=np.float64), -1.5, 3.0)
    r0 = sub[geom].to_numpy(dtype=np.float64)
    r2 = sub[f"{geom}_+2s"].to_numpy(dtype=np.float64)

    def _fit_pred(model_name: str, tr_m: np.ndarray, va_m: np.ndarray) -> np.ndarray:
        if model_name == "LogReg":
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.03, max_iter=500, class_weight="balanced")),
            ])
            pipe.fit(X_all.loc[tr_m], y_cls[tr_m])
            return pipe.predict_proba(X_all.loc[va_m])[:, 1]

        if model_name == "RidgeReg":
            pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
                ("reg", Ridge(alpha=50.0)),
            ])
            pipe.fit(X_all.loc[tr_m], y_reg[tr_m])
            return pipe.predict(X_all.loc[va_m])

        if model_name == "LGBM_Clf":
            clf = lgb.LGBMClassifier(
                n_estimators=120, learning_rate=0.03, num_leaves=7, max_depth=3,
                min_child_samples=35, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=10.0,
                class_weight="balanced", random_state=42, verbose=-1, n_jobs=1,
            )
            clf.fit(X_all.loc[tr_m], y_cls[tr_m])
            return clf.predict_proba(X_all.loc[va_m])[:, 1]

        if model_name == "LGBM_Reg":
            reg = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.03, num_leaves=7, max_depth=3,
                min_child_samples=35, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=10.0,
                random_state=42, verbose=-1, n_jobs=1,
            )
            reg.fit(X_all.loc[tr_m], y_reg[tr_m])
            return reg.predict(X_all.loc[va_m])

        raise ValueError(model_name)

    results = []
    for mname in ("LogReg", "RidgeReg", "LGBM_Clf", "LGBM_Reg"):
        oof = np.full(len(sub), np.nan)
        fold_ids = np.full(len(sub), -1, dtype=int)
        for f in range(1, 6):
            tr_m = sub["tday"].isin(set(udays[:max(1, bounds[f] - 1)])).values
            va_m = sub["tday"].isin(set(udays[bounds[f]:bounds[f + 1]])).values
            if tr_m.sum() < 60 or va_m.sum() == 0 or len(np.unique(y_cls[tr_m])) < 2:
                continue
            oof[va_m] = _fit_pred(mname, tr_m, va_m)
            fold_ids[va_m] = f

        valid = np.isfinite(oof)
        if valid.sum() < 80:
            continue

        for q in (0.75, 0.80, 0.85):
            thr = float(np.nanquantile(oof[valid], q))
            sel = valid & (oof >= thr)
            if sel.sum() < 30:
                continue
            s0 = summarize(r0[sel], stop_atr)
            s2 = summarize(r2[sel], stop_atr)

            # Fold consistency on +2s (out of 5 OOF folds)
            pos_folds = 0
            tot_folds = 0
            for f in range(1, 6):
                fm = sel & (fold_ids == f)
                if fm.sum() >= 3:
                    tot_folds += 1
                    if float(np.nanmean(r2[fm])) > 0:
                        pos_folds += 1

            results.append({
                "Model": mname,
                "Tier": f"p{int(q * 100)}",
                "Dev_N": s0["n"],
                "Win%_0s": s0["win"],
                "EV_R_0s": s0["ev_r"],
                "EV_R_2s": s2["ev_r"],
                "PF_2s": s2["pf"],
                "EV_ATR_2s": s2["ev_atr"],
                "TotATR_2s": s2["tot_atr"],
                "PosFolds": f"{pos_folds}/{tot_folds}",
            })
    return results


def main():
    data_dir = Path("data")
    df_lvl = build_rich_1m_context(data_dir)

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

    print("[4/4] Scanning 6 Long EMA9 archetypes across 121 days...")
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

        # Strict zero-lookahead backward join
        m = pd.merge_asof(
            grp, lvl_slice, left_on="sec_end_et", right_on="bar_end_et",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta(minutes=3),
        )
        m = m.dropna(subset=["atr_14", "ema9_1m", "ema9_2m", "ema9_5m", "es_dist_ema9_5m"]).reset_index(drop=True)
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
        ema9_1 = m["ema9_1m"].values
        ema9_2 = m["ema9_2m"].values
        ema9_5 = m["ema9_5m"].values
        ts_sec = to_unix_seconds(m["sec_end_et"])
        hhmm_m = (m["sec_end_et"].dt.hour * 100 + m["sec_end_et"].dt.minute).values
        in_win = (hhmm_m >= 600) & (hhmm_m <= 1600)
        tday_str = (m["sec_end_et"].iloc[0] + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")

        is_bs = m["bull_stack"].values == 1
        is_tb = m["is_transition_bull"].values == 1
        is_comb = is_bs | is_tb
        is_5m_bull = m["bull_5m_trend"].values == 1

        # Archetype 1: Shallow 1s EMA9 mirror (baseline)
        m1 = in_win & is_comb & (l <= ema9_1 + 0.15 * atr) & (c >= ema9_1 - 0.05 * atr) & (dlt_5s >= 0.15) & (c > o)

        # Archetype 2: 1s EMA9 Selling-Absorption Reclaim (15s negative delta swept EMA9 -> 1s bullish reclaim)
        m2 = in_win & is_comb & (l <= ema9_1 + 0.10 * atr) & (c >= ema9_1 - 0.25 * atr) & (dlt_15s <= -0.05) & (dlt_5s >= 0.0) & (c > o)

        # Archetype 3: 1s 2m-EMA9 Pullback in BullStack
        m3 = in_win & is_bs & (l <= ema9_2 + 0.15 * atr) & (c >= ema9_2 - 0.15 * atr) & (dlt_5s >= 0.05) & (c > o)

        # Archetype 4: 1s 5m-EMA9 Pullback in 5m Bull Trend
        m4 = in_win & is_5m_bull & (l <= ema9_5 + 0.20 * atr) & (c >= ema9_5 - 0.20 * atr) & (dlt_5s >= 0.05) & (c > o)

        for trig_name, mask in (
            ("L1_1s_EMA9_Shallow", m1),
            ("L2_1s_EMA9_Absorption", m2),
            ("L3_1s_EMA9_2m_Dip", m3),
            ("L4_1s_EMA9_5m_Dip", m4),
        ):
            last_sec = -1
            for i in np.flatnonzero(mask):
                if last_sec > 0 and (ts_sec[i] - last_sec) < COOLDOWN_SEC:
                    continue
                res = resolve_long_all_geoms(int(i), c, h, l, ts_sec, float(atr[i]))
                if res is None:
                    continue
                last_sec = int(ts_sec[i])
                events.append(make_event_record(trig_name, tday_str, int(i), m, dlt_5s, dlt_15s, dlt_60s, lrg_15s, res))

        # Archetype 5: 15-second bar-close EMA9 reclaim in BullStack
        b15 = ((ts_sec - 1) // 15) * 15 + 15
        end_15 = np.flatnonzero(np.r_[b15[:-1] != b15[1:], True])
        start_15 = np.r_[0, end_15[:-1] + 1]
        last_sec = -1
        for s_i, e_i in zip(start_15, end_15):
            if not (in_win[e_i] and is_bs[e_i]):
                continue
            if last_sec > 0 and (ts_sec[e_i] - last_sec) < COOLDOWN_SEC:
                continue
            bar_l = l[s_i:e_i + 1].min()
            bar_o, bar_c = o[s_i], c[e_i]
            if (bar_l <= ema9_1[e_i] + 0.10 * atr[e_i]) and (bar_c > ema9_1[e_i]) and (bar_c > bar_o) and (dlt_15s[e_i] >= 0.0):
                res = resolve_long_all_geoms(int(e_i), c, h, l, ts_sec, float(atr[e_i]))
                if res is not None:
                    last_sec = int(ts_sec[e_i])
                    events.append(make_event_record("L5_15s_EMA9_Reclaim", tday_str, int(e_i), m, dlt_5s, dlt_15s, dlt_60s, lrg_15s, res))

        # Archetype 6: 1-minute bar-close EMA9 (1m/2m) pullback in BullStack
        b60 = ((ts_sec - 1) // 60) * 60 + 60
        end_60 = np.flatnonzero(np.r_[b60[:-1] != b60[1:], True])
        start_60 = np.r_[0, end_60[:-1] + 1]
        last_sec = -1
        for s_i, e_i in zip(start_60, end_60):
            if not (in_win[e_i] and is_bs[e_i]):
                continue
            if last_sec > 0 and (ts_sec[e_i] - last_sec) < COOLDOWN_SEC:
                continue
            bar_l = l[s_i:e_i + 1].min()
            bar_o, bar_c = o[s_i], c[e_i]
            if (bar_l <= max(ema9_1[e_i], ema9_2[e_i]) + 0.10 * atr[e_i]) and (bar_c > ema9_1[e_i]) and (bar_c > bar_o):
                res = resolve_long_all_geoms(int(e_i), c, h, l, ts_sec, float(atr[e_i]))
                if res is not None:
                    last_sec = int(ts_sec[e_i])
                    events.append(make_event_record("L6_1m_EMA9_Pullback", tday_str, int(e_i), m, dlt_5s, dlt_15s, dlt_60s, lrg_15s, res))

    ev_df = pd.DataFrame(events)
    out_pq = data_dir / "long_ema9_search_events.parquet"
    ev_df.to_parquet(out_pq, index=False)
    print(f"[Saved] {out_pq} ({len(ev_df):,} total events across {ev_df['trigger'].nunique()} archetypes)")

    import sys
    if "--extract-only" in sys.argv:
        return

    # STRICT DEV-ONLY SPLIT (Lockbox untouched!)
    all_days = sorted(ev_df["tday"].unique())
    split_idx = int(len(all_days) * 0.75)
    dev_days = set(all_days[:split_idx])
    print(f"\n[DEV-ONLY EVALUATION] {len(dev_days)} Dev days ({all_days[0]}..{all_days[split_idx - 1]}) | "
          f"{len(all_days) - split_idx} Lockbox days HELD OUT UNTOUCHED")

    dev_all = ev_df[ev_df["tday"].isin(dev_days)].copy()
    feat_cols = [c for c in ev_df.columns if c not in META_COLS]
    print(f"[Features] {len(feat_cols)} zero-lookahead features")

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 200)

    # --- TABLE 1: DEV-ONLY RAW ARCHETYPE x GEOMETRY MATRIX (All-Session & RTH-Only) ---
    print("\n" + "=" * 130)
    print("STAGE 1A (DEV ONLY): ARCHETYPE x GEOMETRY BASELINES (ALL 06:00-16:00 vs. RTH 09:30-16:00)")
    print("=" * 130)
    t1_rows = []
    for trig in sorted(dev_all["trigger"].unique()):
        sub = dev_all[dev_all["trigger"] == trig]
        sub_rth = sub[sub["is_rth"] == 1]
        win_mae75 = round(float(sub.loc[sub["1.0/1.5"] > 0, "mae_atr"].quantile(0.75)), 2) if (sub["1.0/1.5"] > 0).any() else np.nan
        for gname, s_atr, _, _ in GEOMETRIES:
            s_all = summarize(sub[gname].values, s_atr)
            s_all2 = summarize(sub[f"{gname}_+2s"].values, s_atr)
            s_rth = summarize(sub_rth[gname].values, s_atr)
            s_rth2 = summarize(sub_rth[f"{gname}_+2s"].values, s_atr)
            t1_rows.append({
                "Archetype": trig, "Geom": gname,
                "All_N": s_all["n"], "All_EV_R": s_all["ev_r"], "All_2s_R": s_all2["ev_r"], "All_TotATR": s_all["tot_atr"],
                "RTH_N": s_rth["n"], "RTH_Win%": s_rth["win"], "RTH_EV_R": s_rth["ev_r"], "RTH_2s_R": s_rth2["ev_r"], "RTH_TotATR": s_rth["tot_atr"],
                "Win_p75MAE": win_mae75 if gname == "1.0/1.5" else "",
            })
    print(pd.DataFrame(t1_rows).to_string(index=False))

    # --- TABLE 2: DEV-ONLY MULTI-MODEL WALK-FORWARD OOF SEARCH ---
    print("\n" + "=" * 130)
    print("STAGE 1B (DEV ONLY): PURGED 6-FOLD OOF MULTI-MODEL SEARCH (LogReg / Ridge / LGBM_Clf / LGBM_Reg)")
    print("=" * 130)
    leaderboard = []
    for scope_lbl, scope_df in (("ALL_06-16", dev_all), ("RTH_0930-16", dev_all[dev_all["is_rth"] == 1])):
        for trig in sorted(scope_df["trigger"].unique()):
            sub = scope_df[scope_df["trigger"] == trig]
            for gname, s_atr, _, _ in (("1.0/1.5", 1.0, 1.5, 1200), ("1.25/1.75", 1.25, 1.75, 1500), ("1.5/2.0", 1.5, 2.0, 1800), ("1.5/2.5", 1.5, 2.5, 1800)):
                res_list = eval_models_dev_only(sub, gname, s_atr, feat_cols)
                for r in res_list:
                    leaderboard.append({"Scope": scope_lbl, "Archetype": trig, "Geom": gname, **r})

    lb_df = pd.DataFrame(leaderboard)
    if not lb_df.empty:
        lb_df = lb_df.sort_values(["EV_ATR_2s", "TotATR_2s"], ascending=[False, False]).reset_index(drop=True)
        print("\nTOP 30 CANDIDATES BY DEV OOF EV(ATR) AT +2s LATENCY:")
        print(lb_df.head(30).to_string(index=False))

        pos_cnt = (lb_df["EV_R_2s"] > 0).sum()
        print(f"\n[Summary] Total evaluated Dev candidates: {len(lb_df)} | Positive Dev OOF (+2s): {pos_cnt}")
        if pos_cnt > 0:
            print("\nBEST CANDIDATE PER ARCHETYPE (DEV OOF +2s):")
            best_per_arch = lb_df.sort_values("EV_ATR_2s", ascending=False).groupby(["Archetype", "Scope"], as_index=False).first()
            print(best_per_arch.sort_values("EV_ATR_2s", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
