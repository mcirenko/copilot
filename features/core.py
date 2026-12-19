r"""
Frozen Canonical Core Feature & Scoring Functions (`features/core.py`)
======================================================================

Single source of truth for Feruza's production 1-minute structural,
intermarket, 1-second rollup, and sub-minute burst feature calculations.

Production runtime (`copilot_server.py`, `live_feature_engine.py`,
`pivot_retest_features.py`) and offline research/training scripts BOTH import
from `features/` — never the other way around — so editing any research script
can never silently alter live production features.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REGIME_MODEL_PATH = DATA_DIR / "regime_model_v2.joblib"

COOLDOWN_BARS = 3
SLIPPAGE_PTS = 0.50


def rollup_1s_to_1m(symbol: str, prefix: str) -> pd.DataFrame:
    r"""Roll up `<SYMBOL>_1s_micro.parquet` to 1-minute bar-end order flow via DuckDB."""
    parquet_path = DATA_DIR / f"{symbol}_1s_micro.parquet"
    con = duckdb.connect(database=":memory:")

    # Shift sec_end_utc back 1 second before truncating to minute, then add 1 minute
    # so seconds :01 through :00 map cleanly to the exact 1-minute bar_end_utc.
    query = f"""
        SELECT
            (date_trunc('minute', sec_end_utc - INTERVAL 1 SECOND) + INTERVAL 1 MINUTE) AS bar_end_utc,
            sum(v)                                                AS {prefix}vol_1m,
            sum(delta)                                            AS {prefix}delta_1m,
            sum(delta) * 1.0 / nullif(sum(v), 0)                  AS {prefix}delta_ratio_1m,
            sum(ntr)                                              AS {prefix}ntr_1m,
            sum(v) * 1.0 / nullif(sum(ntr), 0)                    AS {prefix}avg_sz_1m,
            sum(large_ntr)                                        AS {prefix}large_ntr_1m,
            avg(spread_mean)                                      AS {prefix}spread_mean_1m,
            max(spread_max)                                       AS {prefix}spread_max_1m,
            count(*)                                              AS {prefix}active_secs_1m,
            coalesce(stddev_pop(delta), 0.0)                      AS {prefix}delta_1s_std,
            max(abs(delta))                                       AS {prefix}max_abs_delta_1s,
            sum(CASE WHEN delta > 0 THEN 1 ELSE 0 END) * 1.0 / count(*) AS {prefix}pos_delta_sec_ratio
        FROM read_parquet('{parquet_path.as_posix()}')
        GROUP BY 1
        ORDER BY 1
    """
    df = con.execute(query).df()
    con.close()

    df["bar_end_et"] = pd.to_datetime(df["bar_end_utc"], utc=True).dt.tz_convert("America/New_York")
    return df.drop(columns=["bar_end_utc"])


def load_and_join_data() -> pd.DataFrame:
    r"""Join 1-minute structural Parquet files (NQ, ES, YM) with 1-second microstructure rollups."""
    print("Loading 1-minute structural Parquet files (NQ, ES, YM)...")
    nq = pd.read_parquet(DATA_DIR / "NQ_1min_features.parquet")
    es = pd.read_parquet(DATA_DIR / "ES_1min_features.parquet")
    ym = pd.read_parquet(DATA_DIR / "YM_1min_features.parquet")

    keep_cols = ["bar_end_et", "close", "atr_14", "ema9_1m", "ema20_1m", "ema9_5m", "ema20_5m"]
    es = es[keep_cols].rename(columns={c: f"es_{c}" for c in keep_cols if c != "bar_end_et"})
    ym = ym[keep_cols].rename(columns={c: f"ym_{c}" for c in keep_cols if c != "bar_end_et"})

    df = nq.merge(es, on="bar_end_et", how="inner").merge(ym, on="bar_end_et", how="inner")

    print("Rolling up 1-second microstructure Parquet files via DuckDB...")
    nq_micro = rollup_1s_to_1m("NQ", "nq_m_")
    es_micro = rollup_1s_to_1m("ES", "es_m_")
    ym_micro = rollup_1s_to_1m("YM", "ym_m_")

    df = (
        df.merge(nq_micro, on="bar_end_et", how="inner")
        .merge(es_micro, on="bar_end_et", how="left")
        .merge(ym_micro, on="bar_end_et", how="left")
    )
    return df.sort_values("bar_end_et").reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    r"""Build frozen structural (v1_1) + 1-second microstructure (v2) feature set."""
    df = df.copy()
    atr = df["atr_14"].replace(0, np.nan)
    es_atr = df["es_atr_14"].replace(0, np.nan)
    ym_atr = df["ym_atr_14"].replace(0, np.nan)

    # --- 1. NQ MTF EMA geometry (ATR-normalized) ---
    for tf in ("1m", "2m", "5m"):
        df[f"dist_ema9_{tf}"] = (df["close"] - df[f"ema9_{tf}"]) / atr
        df[f"dist_ema20_{tf}"] = (df["close"] - df[f"ema20_{tf}"]) / atr
        df[f"ema_spread_{tf}"] = (df[f"ema9_{tf}"] - df[f"ema20_{tf}"]) / atr
        df[f"abs_ema_spread_{tf}"] = df[f"ema_spread_{tf}"].abs()
        df[f"ema9_slope3_{tf}"] = (df[f"ema9_{tf}"] - df[f"ema9_{tf}"].shift(3)) / atr
        df[f"ema9_slope10_{tf}"] = (df[f"ema9_{tf}"] - df[f"ema9_{tf}"].shift(10)) / atr

    df["bull_stack"] = (
        (df["ema9_1m"] > df["ema20_1m"])
        & (df["ema9_2m"] > df["ema20_2m"])
        & (df["ema9_5m"] > df["ema20_5m"])
        & (df["close"] > df["ema9_5m"])
    ).astype(int)
    df["bear_stack"] = (
        (df["ema9_1m"] < df["ema20_1m"])
        & (df["ema9_2m"] < df["ema20_2m"])
        & (df["ema9_5m"] < df["ema20_5m"])
        & (df["close"] < df["ema9_5m"])
    ).astype(int)
    df["any_stack"] = (df["bull_stack"] | df["bear_stack"]).astype(int)

    # --- 2. Chop vs. Trend structure ---
    abs_diff = df["close"].diff().abs()
    for w in (5, 10, 15, 30):
        net_move = (df["close"] - df["close"].shift(w)).abs()
        path_len = abs_diff.rolling(w).sum().replace(0, np.nan)
        df[f"er_{w}"] = net_move / path_len
        df[f"ret_{w}_atr"] = (df["close"] - df["close"].shift(w)) / atr
        df[f"abs_ret_{w}_atr"] = df[f"ret_{w}_atr"].abs()

    overlap = (
        np.minimum(df["high"], df["high"].shift(1))
        - np.maximum(df["low"], df["low"].shift(1))
    ).clip(lower=0)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["overlap_ratio_5"] = (overlap / bar_range).rolling(5).mean()
    df["overlap_ratio_15"] = (overlap / bar_range).rolling(15).mean()

    df["atr_rel_30"] = df["atr_14"] / df["atr_14"].rolling(30).median().replace(0, np.nan)
    df["is_low_vol"] = (df["atr_14"] < 30.0).astype(int)
    df["vwap_z"] = (df["close"] - df["vwap"]) / df["vwap_std"].replace(0, np.nan)
    df["abs_vwap_z"] = df["vwap_z"].abs()
    df["vwap_z_slope5"] = df["vwap_z"] - df["vwap_z"].shift(5)
    df["vol_rel_20"] = df["volume"] / df["volume"].rolling(20).median().replace(0, np.nan)

    # --- 3. Intermarket price confirmation (ES & YM) ---
    df["es_dist_ema9_5m"] = (df["es_close"] - df["es_ema9_5m"]) / es_atr
    df["es_ema_spread_5m"] = (df["es_ema9_5m"] - df["es_ema20_5m"]) / es_atr
    df["abs_es_ema_spread_5m"] = df["es_ema_spread_5m"].abs()
    df["ym_dist_ema9_5m"] = (df["ym_close"] - df["ym_ema9_5m"]) / ym_atr
    df["ym_ema_spread_5m"] = (df["ym_ema9_5m"] - df["ym_ema20_5m"]) / ym_atr
    df["abs_ym_ema_spread_5m"] = df["ym_ema_spread_5m"].abs()

    df["idx_align_5m"] = (
        np.sign(df["close"] - df["ema9_5m"])
        + np.sign(df["es_close"] - df["es_ema9_5m"])
        + np.sign(df["ym_close"] - df["ym_ema9_5m"])
    )
    df["abs_idx_align_5m"] = df["idx_align_5m"].abs()

    for w in (5, 15):
        es_ret = (df["es_close"] - df["es_close"].shift(w)) / es_atr
        ym_ret = (df["ym_close"] - df["ym_close"].shift(w)) / ym_atr
        df[f"nq_minus_es_{w}"] = df[f"ret_{w}_atr"] - es_ret
        df[f"nq_minus_ym_{w}"] = df[f"ret_{w}_atr"] - ym_ret

    # --- 4. Coarse session flag ---
    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df["is_rth"] = ((mod >= 9 * 60 + 30) & (mod <= 16 * 60)).astype(int)

    # --- 5. 1-Second Microstructure & Order Flow Features ---
    micro_cols = []
    for pfx in ("nq_m_", "es_m_", "ym_m_"):
        for w in (3, 5, 15):
            r_dlt = df[f"{pfx}delta_1m"].rolling(w).sum()
            r_vol = df[f"{pfx}vol_1m"].rolling(w).sum().replace(0, np.nan)
            df[f"{pfx}delta_ratio_{w}m"] = r_dlt / r_vol
            df[f"{pfx}abs_delta_ratio_{w}m"] = df[f"{pfx}delta_ratio_{w}m"].abs()
            micro_cols += [f"{pfx}delta_ratio_{w}m", f"{pfx}abs_delta_ratio_{w}m"]

        df[f"{pfx}ntr_rel_20"] = df[f"{pfx}ntr_1m"] / df[f"{pfx}ntr_1m"].rolling(20).median().replace(0, np.nan)
        df[f"{pfx}avg_sz_rel_20"] = df[f"{pfx}avg_sz_1m"] / df[f"{pfx}avg_sz_1m"].rolling(20).median().replace(0, np.nan)
        df[f"{pfx}spread_rel_20"] = df[f"{pfx}spread_mean_1m"] / df[f"{pfx}spread_mean_1m"].rolling(20).median().replace(0, np.nan)
        df[f"{pfx}large_ntr_rel_20"] = df[f"{pfx}large_ntr_1m"] / (df[f"{pfx}large_ntr_1m"].rolling(20).median() + 1.0)
        df[f"{pfx}sec_flow_bias"] = (df[f"{pfx}pos_delta_sec_ratio"] - 0.5).abs()

        micro_cols += [
            f"{pfx}delta_ratio_1m", f"{pfx}ntr_rel_20", f"{pfx}avg_sz_rel_20",
            f"{pfx}spread_rel_20", f"{pfx}large_ntr_rel_20", f"{pfx}sec_flow_bias",
        ]

    df["nq_m_delta_accel"] = df["nq_m_delta_ratio_3m"] - df["nq_m_delta_ratio_15m"]
    df["nq_m_burst_rel_20"] = df["nq_m_max_abs_delta_1s"] / (df["nq_m_max_abs_delta_1s"].rolling(20).median() + 1.0)

    df["idx_delta_align_5m"] = (
        np.sign(df["nq_m_delta_ratio_5m"].fillna(0))
        + np.sign(df["es_m_delta_ratio_5m"].fillna(0))
        + np.sign(df["ym_m_delta_ratio_5m"].fillna(0))
    )
    df["abs_idx_delta_align_5m"] = df["idx_delta_align_5m"].abs()
    df["nq_minus_es_delta_5m"] = df["nq_m_delta_ratio_5m"] - df["es_m_delta_ratio_5m"]
    df["nq_minus_ym_delta_5m"] = df["nq_m_delta_ratio_5m"] - df["ym_m_delta_ratio_5m"]

    micro_cols += [
        "nq_m_delta_accel", "nq_m_burst_rel_20",
        "idx_delta_align_5m", "abs_idx_delta_align_5m",
        "nq_minus_es_delta_5m", "nq_minus_ym_delta_5m",
    ]

    feature_cols = [
        "is_low_vol", "atr_rel_30", "is_rth", "vwap_z", "abs_vwap_z", "vwap_z_slope5", "vol_rel_20",
        "bull_stack", "bear_stack", "any_stack", "overlap_ratio_5", "overlap_ratio_15",
        "es_dist_ema9_5m", "es_ema_spread_5m", "abs_es_ema_spread_5m",
        "ym_dist_ema9_5m", "ym_ema_spread_5m", "abs_ym_ema_spread_5m",
        "idx_align_5m", "abs_idx_align_5m",
        "nq_minus_es_5", "nq_minus_es_15", "nq_minus_ym_5", "nq_minus_ym_15",
    ]
    for tf in ("1m", "2m", "5m"):
        feature_cols += [
            f"dist_ema9_{tf}", f"dist_ema20_{tf}", f"ema_spread_{tf}", f"abs_ema_spread_{tf}",
            f"ema9_slope3_{tf}", f"ema9_slope10_{tf}",
        ]
    for w in (5, 10, 15, 30):
        feature_cols += [f"er_{w}", f"ret_{w}_atr", f"abs_ret_{w}_atr"]

    feature_cols += micro_cols
    return df, feature_cols


def extract_subminute_bursts(symbol: str, prefix: str) -> pd.DataFrame:
    r"""Extract final 5s, 15s, and 30s order flow bursts per 1m bar via DuckDB."""
    parquet_path = DATA_DIR / f"{symbol}_1s_micro.parquet"
    con = duckdb.connect(database=":memory:")

    query = f"""
        WITH base AS (
            SELECT
                (date_trunc('minute', sec_end_utc - INTERVAL 1 SECOND) + INTERVAL 1 MINUTE) AS bar_end_utc,
                extract('epoch' FROM (
                    (date_trunc('minute', sec_end_utc - INTERVAL 1 SECOND) + INTERVAL 1 MINUTE) - sec_end_utc
                )) AS secs_from_end,
                v,
                delta,
                ntr,
                large_ntr,
                spread_mean
            FROM read_parquet('{parquet_path.as_posix()}')
        )
        SELECT
            bar_end_utc,
            sum(CASE WHEN secs_from_end < 5 THEN delta ELSE 0 END) * 1.0
                / nullif(sum(CASE WHEN secs_from_end < 5 THEN v ELSE 0 END), 0) AS {prefix}dlt_ratio_5s,
            sum(CASE WHEN secs_from_end < 5 THEN ntr ELSE 0 END)                AS {prefix}ntr_5s,
            sum(CASE WHEN secs_from_end < 15 THEN delta ELSE 0 END) * 1.0
                / nullif(sum(CASE WHEN secs_from_end < 15 THEN v ELSE 0 END), 0) AS {prefix}dlt_ratio_15s,
            sum(CASE WHEN secs_from_end < 15 THEN ntr ELSE 0 END)                AS {prefix}ntr_15s,
            sum(CASE WHEN secs_from_end < 15 THEN large_ntr ELSE 0 END)          AS {prefix}large_ntr_15s,
            avg(CASE WHEN secs_from_end < 15 THEN spread_mean ELSE NULL END)     AS {prefix}spread_15s,
            sum(CASE WHEN secs_from_end < 30 THEN delta ELSE 0 END) * 1.0
                / nullif(sum(CASE WHEN secs_from_end < 30 THEN v ELSE 0 END), 0) AS {prefix}dlt_ratio_30s,
            sum(CASE WHEN secs_from_end < 30 THEN ntr ELSE 0 END)                AS {prefix}ntr_30s
        FROM base
        GROUP BY 1
        ORDER BY 1
    """
    df = con.execute(query).df()
    con.close()

    df["bar_end_et"] = pd.to_datetime(df["bar_end_utc"], utc=True).dt.tz_convert("America/New_York")
    return df.drop(columns=["bar_end_utc"])


def add_v3_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    r"""Merge 5s/15s/30s sub-minute bursts and compute setup-timing, candle geometry, and regime probs."""
    print("Extracting 5s/15s/30s sub-minute order flow bursts via DuckDB...")
    for sym, pfx in [("NQ", "nq_b_"), ("ES", "es_b_"), ("YM", "ym_b_")]:
        burst_df = extract_subminute_bursts(sym, pfx)
        df = df.merge(burst_df, on="bar_end_et", how="left")

    new_data = {}
    for pfx, m_pfx in [("nq_b_", "nq_m_"), ("es_b_", "es_m_"), ("ym_b_", "ym_m_")]:
        new_data[f"{pfx}dlt_accel_15s_vs_60s"] = df[f"{pfx}dlt_ratio_15s"] - df[f"{m_pfx}delta_ratio_1m"]
        new_data[f"{pfx}ntr_share_15s"] = df[f"{pfx}ntr_15s"] / df[f"{m_pfx}ntr_1m"].replace(0, np.nan)

    new_data["idx_burst_align_15s"] = (
        np.sign(df["nq_b_dlt_ratio_15s"].fillna(0))
        + np.sign(df["es_b_dlt_ratio_15s"].fillna(0))
        + np.sign(df["ym_b_dlt_ratio_15s"].fillna(0))
    )
    new_data["nq_minus_es_burst_15s"] = df["nq_b_dlt_ratio_15s"] - df["es_b_dlt_ratio_15s"]
    new_data["nq_minus_ym_burst_15s"] = df["nq_b_dlt_ratio_15s"] - df["ym_b_dlt_ratio_15s"]

    for col, out_col in [("bull_stack", "bars_in_bull_stack"), ("bear_stack", "bars_in_bear_stack")]:
        s = df[col]
        new_data[out_col] = s.groupby((s != s.shift()).cumsum()).cumsum()

    above_5m = (df["close"] > df["ema9_5m"]).astype(int)
    new_data["fresh_bull_5m_break"] = ((above_5m == 1) & (above_5m.shift(3) == 0)).astype(int)
    new_data["fresh_bear_5m_break"] = ((above_5m == 0) & (above_5m.shift(3) == 1)).astype(int)

    bar_rng = (df["high"] - df["low"]).replace(0, np.nan)
    atr = df["atr_14"].replace(0, np.nan)
    body = (df["close"] - df["open"]).abs()
    upper_wick = df["high"] - np.maximum(df["open"], df["close"])
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]

    new_data["bar_range_atr"] = bar_rng / atr
    new_data["body_ratio"] = body / bar_rng
    new_data["upper_wick_ratio"] = upper_wick / bar_rng
    new_data["lower_wick_ratio"] = lower_wick / bar_rng
    new_data["close_pos_in_bar"] = (df["close"] - df["low"]) / bar_rng

    print(f"Scoring regime probabilities using {REGIME_MODEL_PATH.name}...")
    reg_bundle = joblib.load(REGIME_MODEL_PATH)
    reg_probs = reg_bundle["model"].predict_proba(df[reg_bundle["features"]])
    new_data["prob_chop"] = reg_probs[:, 0]
    new_data["prob_trend_up"] = reg_probs[:, 1]
    new_data["prob_trend_down"] = reg_probs[:, 2]

    df = pd.concat([df, pd.DataFrame(new_data, index=df.index)], axis=1)

    added_cols = []
    for pfx in ("nq_b_", "es_b_", "ym_b_"):
        added_cols += [
            f"{pfx}dlt_ratio_5s", f"{pfx}dlt_ratio_15s", f"{pfx}dlt_ratio_30s",
            f"{pfx}large_ntr_15s", f"{pfx}spread_15s",
        ]
    added_cols += list(new_data.keys())
    return df, added_cols


def debounce_mask_by_day(mask: pd.Series, days: pd.Series, cooldown: int) -> np.ndarray:
    r"""Enforce a minimum `cooldown` bar gap between consecutive True signals per trading_day."""
    out = np.zeros(len(mask), dtype=bool)
    mask_arr = mask.values
    day_arr = days.values

    last_day = None
    last_idx = -cooldown - 1
    for i in range(len(mask_arr)):
        if day_arr[i] != last_day:
            last_day = day_arr[i]
            last_idx = -cooldown - 1
        if mask_arr[i] and (i - last_idx) > cooldown:
            out[i] = True
            last_idx = i
    return out


def score_model(model: Any, X: pd.DataFrame, task_type: str) -> np.ndarray:
    r"""Return continuous ranking score (probability for clf, predicted Net-R for reg)."""
    X_clean = X.replace([np.inf, -np.inf], np.nan)
    if task_type == "clf":
        return model.predict_proba(X_clean)[:, 1]
    return model.predict(X_clean)
