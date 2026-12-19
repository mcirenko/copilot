r"""
Shared Feature & Trigger Pipeline for Specialist #6 (`long_pivot_retest_60m`)
=============================================================================

Single source of truth imported by:
  - `promote_specialist6_v13.py` (offline training & OOF calibration)
  - `live_feature_engine.py` (`build_latest_feature_row()` for live NT8)
  - `copilot_server.py` (`ensure_replay_data_loaded()` for historical replay)

Guarantees `< 1e-6` train/serve feature parity and strictly causal, zero-lookahead
5m SMA 54, VWAP band-width (`vwap_std_atr`), intraday magnet distances, and
swing-pivot breakout/retest-hold trigger detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from train_trend_specialists_v3 import debounce_mask_by_day


PIVOT_RETEST_COOLDOWN_BARS = 10

PIVOT_RETEST_FEATURES_52: list[str] = [
    # VWAP band width & VWAP structure
    "vwap_std", "vwap_std_atr", "vwap_z", "abs_vwap_z", "vwap_z_slope5",
    "room_to_vwap_down_atr", "room_to_vwap_up_atr",
    # 5m SMA 54 & MTF EMA structure
    "ema9_5m_below_sma54", "in_5m_sma54_chop", "dist_sma54_5m_atr",
    "ema_spread_1m", "ema_spread_2m", "ema_spread_5m",
    "ema9_slope10_1m", "ema9_slope10_2m", "ema9_slope10_5m",
    "dist_ema9_1m", "dist_ema9_2m", "dist_ema9_5m",
    "bars_in_bear_stack", "bars_in_bull_stack",
    # Bar & volatility / chop structure
    "bar_range_atr", "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_pos_in_bar",
    "overlap_ratio_5", "overlap_ratio_15", "er_5", "er_10", "atr_14", "atr_rel_30",
    # Order flow & cross-index
    "nq_m_delta_ratio_1m", "nq_m_delta_ratio_5m", "nq_b_dlt_ratio_15s",
    "nq_m_large_ntr_rel_20", "vol_rel_20",
    "idx_align_5m", "idx_delta_align_5m", "es_ema_spread_5m", "es_m_delta_ratio_5m",
    "ym_ema_spread_5m", "nq_minus_es_5",
    # Regime, intraday magnets & session time
    "prob_chop", "prob_trend_up", "prob_trend_down",
    "dist_onh_atr", "dist_onl_atr", "dist_pdh_atr", "dist_pdl_atr",
    "is_rth", "mod",
]


def add_pivot_retest_features_and_triggers(
    df: pd.DataFrame,
    cooldown_bars: int = PIVOT_RETEST_COOLDOWN_BARS,
) -> pd.DataFrame:
    r"""
    Add zero-lookahead 5m SMA 54, VWAP band-width, magnet-distance, and
    structural swing-pivot retest features + debounced `long_pivot_retest` trigger.
    Must run on the continuous 1-minute DataFrame (after `engineer_features`,
    `add_v3_features`/`_add_live_v3_features`, `add_mr_features_and_triggers`,
    and `add_intraday_level_columns`).
    """
    ts_close = df.set_index("bar_end_et")["close"]
    c5 = ts_close.resample("5min", closed="right", label="right").last().dropna()
    sma54_5m = c5.rolling(54).mean().reindex(ts_close.index, method="ffill").values

    atr = df["atr_14"].clip(lower=0.25)
    close = df["close"]
    ema9_5m = df["ema9_5m"]

    mod = (df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute).astype(float)

    # Completed prior 25-bar swing high (shifted 8 bars back -> zero lookahead)
    pivot_hi_25 = df["high"].shift(8).rolling(25).max()
    broke_pivot_hi_recent = (
        (close > pivot_hi_25 + 0.25 * atr).shift(2).rolling(14).max().fillna(0) >= 1
    ).astype(int)

    raw_trig = (
        (df["bull_stack"] == 1)
        & (broke_pivot_hi_recent == 1)
        & (df["low"] <= np.maximum(pivot_hi_25, df["ema9_2m"]) + 0.25 * atr)
        & (close > pivot_hi_25)
        & (close > df["ema9_1m"])
        & (df["atr_14"] >= 8.0)
    ).fillna(False)

    debounced = debounce_mask_by_day(raw_trig, df["trading_day"], cooldown_bars)

    new_cols = {
        "sma54_5m": sma54_5m,
        "mod": mod,
        "vwap_std_atr": df["vwap_std"] / atr,
        "room_to_vwap_down_atr": (close - df["vwap"]) / atr,
        "room_to_vwap_up_atr": (df["vwap"] - close) / atr,
        "ema9_5m_below_sma54": (ema9_5m < sma54_5m).astype(float),
        "in_5m_sma54_chop": (
            (close >= np.minimum(ema9_5m, sma54_5m))
            & (close <= np.maximum(ema9_5m, sma54_5m))
        ).astype(float),
        "dist_sma54_5m_atr": (close - sma54_5m) / atr,
        "dist_onh_atr": (df["lvl_onh"] - close) / atr,
        "dist_onl_atr": (close - df["lvl_onl"]) / atr,
        "dist_pdh_atr": (df["lvl_eth_pdh"] - close) / atr,
        "dist_pdl_atr": (close - df["lvl_eth_pdl"]) / atr,
        "pivot_hi_25": pivot_hi_25,
        "broke_pivot_hi_recent": broke_pivot_hi_recent,
        "long_pivot_retest": debounced,
    }

    # Drop any overlapping columns cleanly before concat to avoid duplicates
    drop_existing = [c for c in new_cols if c in df.columns]
    base = df.drop(columns=drop_existing) if drop_existing else df
    return pd.concat([base, pd.DataFrame(new_cols, index=df.index)], axis=1)
