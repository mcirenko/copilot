r"""
Frozen Canonical 1-Minute Specialist Triggers (`features/triggers.py`)
======================================================================

Single source of truth for discrete Fresh-Break and VWAP Mean-Reversion
features & triggers used by live inference (`live_feature_engine.py`),
replay (`copilot_server.py`), and offline research/training scripts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features.core import COOLDOWN_BARS, debounce_mask_by_day


def add_fresh_break_triggers(df: pd.DataFrame) -> pd.DataFrame:
    r"""Identify and debounce pure Fresh Break triggers (`long_fb`, `short_fb`)."""
    long_fresh = (
        (df["bull_stack"] == 1)
        & ((df["bars_in_bull_stack"] <= 2) | (df["fresh_bull_5m_break"] == 1))
        & (df["close"] > df["ema9_1m"])
        & (df["close"] > df["ema9_2m"])
    )
    short_fresh = (
        (df["bear_stack"] == 1)
        & ((df["bars_in_bear_stack"] <= 2) | (df["fresh_bear_5m_break"] == 1))
        & (df["close"] < df["ema9_1m"])
        & (df["close"] < df["ema9_2m"])
    )

    trig_df = pd.DataFrame(
        {
            "long_fb": debounce_mask_by_day(long_fresh, df["trading_day"], COOLDOWN_BARS),
            "short_fb": debounce_mask_by_day(short_fresh, df["trading_day"], COOLDOWN_BARS),
        },
        index=df.index,
    )
    return pd.concat([df, trig_df], axis=1)


def add_mr_features_and_triggers(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    r"""
    Engineer VWAP mean-reversion features (room to VWAP, band level, 1-second
    order flow absorption/divergence) and discrete debounced MR triggers.
    """
    atr = df["atr_14"].replace(0, np.nan)
    mr_data = {}

    mr_data["dist_to_vwap_atr"] = (df["close"] - df["vwap"]).abs() / atr
    mr_data["vwap_band_level"] = np.floor(df["abs_vwap_z"].clip(lower=0, upper=3.99))

    rolling_low_5 = df["low"].rolling(5).min()
    rolling_high_5 = df["high"].rolling(5).max()
    mr_data["at_5m_low"] = (df["low"] <= rolling_low_5).astype(int)
    mr_data["at_5m_high"] = (df["high"] >= rolling_high_5).astype(int)

    mr_data["delta_div_long"] = (
        (mr_data["at_5m_low"] == 1)
        & ((df["nq_b_dlt_ratio_15s"] > 0) | (df["nq_m_delta_ratio_1m"] > 0))
    ).astype(int)
    mr_data["delta_div_short"] = (
        (mr_data["at_5m_high"] == 1)
        & ((df["nq_b_dlt_ratio_15s"] < 0) | (df["nq_m_delta_ratio_1m"] < 0))
    ).astype(int)

    long_raw = (
        ((df["vwap_z"] <= -1.0) | (df["low"] <= df["vwap_dn1"]))
        & (df["close"] > df["open"])
        & (df["close_pos_in_bar"] >= 0.55)
    )
    short_raw = (
        ((df["vwap_z"] >= 1.0) | (df["high"] >= df["vwap_up1"]))
        & (df["close"] < df["open"])
        & (df["close_pos_in_bar"] <= 0.45)
    )

    mr_data["long_mr"] = debounce_mask_by_day(long_raw, df["trading_day"], COOLDOWN_BARS)
    mr_data["short_mr"] = debounce_mask_by_day(short_raw, df["trading_day"], COOLDOWN_BARS)

    df = pd.concat([df, pd.DataFrame(mr_data, index=df.index)], axis=1)
    mr_feature_cols = [
        "dist_to_vwap_atr", "vwap_band_level",
        "at_5m_low", "at_5m_high",
        "delta_div_long", "delta_div_short",
    ]
    return df, mr_feature_cols
