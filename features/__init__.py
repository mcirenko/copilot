r"""
Frozen Production Features Package (`features/`)
================================================

Canonical feature engineering, trigger construction, and model scoring
primitives shared by Feruza's live runtime and offline research scripts.
Production modules MUST import exclusively from `features/` (and standalone
runtime modules) — NEVER from `train_*`, `optimize_*`, `validate_*`,
`research_*`, or `promote_*` scripts.
"""

from features.core import (
    COOLDOWN_BARS,
    DATA_DIR,
    REGIME_MODEL_PATH,
    SLIPPAGE_PTS,
    add_v3_features,
    debounce_mask_by_day,
    engineer_features,
    extract_subminute_bursts,
    load_and_join_data,
    rollup_1s_to_1m,
    score_model,
)
from features.indicators import (
    ATR_DENOM_FLOOR,
    add_base_1m_indicators,
    compute_5m_sma54,
    compute_globex_vwap,
    compute_mtf_emas,
    compute_trading_day,
    compute_wilder_atr,
    safe_atr_denom,
)
from features.triggers import (
    add_fresh_break_triggers,
    add_mr_features_and_triggers,
)

__all__ = [
    "ATR_DENOM_FLOOR",
    "COOLDOWN_BARS",
    "DATA_DIR",
    "REGIME_MODEL_PATH",
    "SLIPPAGE_PTS",
    "add_base_1m_indicators",
    "add_fresh_break_triggers",
    "add_mr_features_and_triggers",
    "add_v3_features",
    "compute_5m_sma54",
    "compute_globex_vwap",
    "compute_mtf_emas",
    "compute_trading_day",
    "compute_wilder_atr",
    "debounce_mask_by_day",
    "engineer_features",
    "extract_subminute_bursts",
    "load_and_join_data",
    "rollup_1s_to_1m",
    "safe_atr_denom",
    "score_model",
]
