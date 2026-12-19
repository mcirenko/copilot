r"""
Shared Structural Trigger & Context Features for Challenger `short_mr_v2_2sig`
==============================================================================

Pure structural Short VWAP +2.0σ Failed-Pop Challenger (zero fitted ML weights):
  - `vwap_z >= 2.0` (true +2σ close stretch, not shallow +1σ noise or wick tag)
  - `close < open` and `close_pos_in_bar <= 0.45` (bearish rejection bar)
  - `close < ema9_1m` (actual loss of 1m EMA 9 — eliminates bull-dip traps)
  - Hard regime gate enforced in `score_row()` / offline eval: `prob_trend_up < 0.65`
  - 10-bar per-day cooldown enforced strictly on non-vetoed fires (1.5 / 2.5 ATR, 30m)

Single source of truth imported identically by `promote_specialist7_v14.py`,
`live_feature_engine.py`, and `copilot_server.py` (`ensure_replay_data_loaded`).
"""

from __future__ import annotations

import pandas as pd


SHORT_MR_V2_COOLDOWN_BARS = 10
SHORT_MR_V2_MIN_VWAP_Z = 2.0
SHORT_MR_V2_MAX_P_TREND_UP = 0.65

# 24 structural context features used purely for FeedbackStore VETO cosine matching
SHORT_MR_V2_FEATURES_24: list[str] = [
    "vwap_std", "vwap_std_atr", "vwap_z", "vwap_z_slope5", "dist_to_vwap_atr",
    "ema9_5m_below_sma54", "in_5m_sma54_chop", "dist_sma54_5m_atr",
    "ema_spread_1m", "ema_spread_2m", "ema_spread_5m", "dist_ema9_1m", "dist_ema9_5m",
    "bar_range_atr", "upper_wick_ratio", "close_pos_in_bar",
    "overlap_ratio_15", "er_10", "atr_14", "atr_rel_30",
    "nq_b_dlt_ratio_15s", "nq_m_delta_ratio_5m", "idx_delta_align_5m", "prob_trend_up",
]


def add_short_mr_v2_trigger(df: pd.DataFrame) -> pd.DataFrame:
    r"""
    Compute the raw structural `short_mr_v2_raw` trigger column (before the
    Regime v2 `prob_trend_up < 0.65` gate and 10-bar post-veto cooldown).
    Must run after `engineer_features`, `_add_live_v3_features`/`add_v3_features`,
    `add_mr_features_and_triggers`, and `add_pivot_retest_features_and_triggers`.
    """
    raw_trig = (
        (df["vwap_z"] >= SHORT_MR_V2_MIN_VWAP_Z)
        & (df["close"] < df["open"])
        & (df["close_pos_in_bar"] <= 0.45)
        & (df["close"] < df["ema9_1m"])
    ).fillna(False).astype(bool)

    base = df.drop(columns=["short_mr_v2_raw"]) if "short_mr_v2_raw" in df.columns else df
    return pd.concat([base, pd.DataFrame({"short_mr_v2_raw": raw_trig}, index=df.index)], axis=1)
