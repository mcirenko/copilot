r"""
Live Real-Time Feature Engine for NinjaTrader 8 Streams (Phase 5C)
==================================================================

Design Decisions & Lessons Learned Carried Forward:
* Zero Train/Serve Skew: Instead of re-implementing 137 indicators in C#
  (which introduces EMA, VWAP, and rolling-median drift), receives raw
  1-minute OHLCV + 1-second microstructure rollups from NinjaTrader 8 and
  executes the exact Python feature functions used in Phase 3 & Phase 4.
* Full-Session Rolling Buffer: Retains up to 1,500 1-minute bars per symbol
  (~25 hours) so Globex VWAP (resetting at 18:00 ET), 5m EMA 20, ATR-14, and
  30-bar rolling medians match historical Parquet values exactly.
* Asynchronous Multi-Symbol Sync: Triggers live inference the moment NQ's
  1-minute bar closes, joining ES and YM via backward `merge_asof` (up to
  65s tolerance) so a 1-second delay in an ES or YM print never stalls alerts.
* Warmup Compatibility: Accepts a `warmup_batch` of historical 1-minute bars
  on NT8 startup to prime structural indicators immediately; live 1-second
  order flow populates naturally bar-by-bar once `State.Realtime` begins.
* Defragmented Construction & Raw Docstrings: Uses `r " " "` docstrings and
  single-pass `pd.concat` to avoid Python 3.13 / pandas warnings.
"""

from collections import deque
from typing import Any
import numpy as np
import pandas as pd

from intraday_levels import add_intraday_level_columns
from pivot_retest_features import add_pivot_retest_features_and_triggers
from short_mr_v2_features import add_short_mr_v2_trigger
from train_regime_v2 import engineer_features
from validate_fresh_breaks import add_fresh_break_triggers
from optimize_mean_reversion import add_mr_features_and_triggers

MAX_BARS_PER_SYMBOL = 3000  # Covers 2+ full 23h Globex + RTH sessions (ensures complete ETH PDH/PDL)

MICRO_BASE_COLS = [
    "vol_1m", "delta_1m", "delta_ratio_1m", "ntr_1m", "avg_sz_1m",
    "large_ntr_1m", "spread_mean_1m", "spread_max_1m", "active_secs_1m",
    "delta_1s_std", "max_abs_delta_1s", "pos_delta_sec_ratio",
]

BURST_BASE_COLS = [
    "dlt_ratio_5s", "ntr_5s",
    "dlt_ratio_15s", "ntr_15s", "large_ntr_15s", "spread_15s",
    "dlt_ratio_30s", "ntr_30s",
]


def _compute_symbol_base_indicators(df: pd.DataFrame, is_nq: bool) -> pd.DataFrame:
    r"""
    Compute base 1-minute structural indicators (ATR-14, MTF 1m/2m/5m EMAs,
    and Globex session VWAP + std bands) matching `etl_1min.py`.
    """
    df = df.sort_values("bar_end_et").drop_duplicates(subset=["bar_end_et"], keep="last").reset_index(drop=True)

    # Globex trading_day: +6h shift maps 18:00 ET open to the next calendar day
    df["trading_day"] = (df["bar_end_et"] + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")

    # Wilder's 14-period ATR
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=1).mean()

    # 1-minute EMAs
    df["ema9_1m"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema20_1m"] = df["close"].ewm(span=20, adjust=False).mean()

    # Zero-lookahead higher-timeframe EMAs (2m for NQ, 5m for all symbols)
    ts_close = df.set_index("bar_end_et")["close"]
    tfs = (2, 5) if is_nq else (5,)
    for tf in tfs:
        htf = ts_close.resample(f"{tf}min", closed="right", label="right").last().dropna()
        e9 = htf.ewm(span=9, adjust=False).mean().reindex(ts_close.index, method="ffill")
        e20 = htf.ewm(span=20, adjust=False).mean().reindex(ts_close.index, method="ffill")
        df[f"ema9_{tf}m"] = e9.bfill().values
        df[f"ema20_{tf}m"] = e20.bfill().values

    # Globex VWAP & volume-weighted standard deviation bands (NQ only)
    if is_nq:
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        vol = df["volume"].clip(lower=0.0)
        pv = tp * vol
        pv2 = (tp ** 2) * vol

        cum_v = vol.groupby(df["trading_day"]).cumsum().replace(0, np.nan)
        cum_pv = pv.groupby(df["trading_day"]).cumsum()
        cum_pv2 = pv2.groupby(df["trading_day"]).cumsum()

        vwap = (cum_pv / cum_v).ffill().fillna(df["close"])
        var = ((cum_pv2 / cum_v) - (vwap ** 2)).clip(lower=0.0).fillna(0.0)
        vwap_std = np.sqrt(var)

        df["vwap"] = vwap
        df["vwap_std"] = vwap_std
        df["vwap_up1"] = vwap + vwap_std
        df["vwap_dn1"] = vwap - vwap_std
        df["vwap_up2"] = vwap + 2.0 * vwap_std
        df["vwap_dn2"] = vwap - 2.0 * vwap_std
        df = add_intraday_level_columns(df)

    return df


def _add_live_v3_features(df: pd.DataFrame) -> pd.DataFrame:
    r"""
    Compute v3 burst-acceleration, setup-freshness, and trigger-candle geometry
    features directly from the live merged DataFrame (mirroring `add_v3_features`
    without reading historical Parquet files).
    """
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

    return pd.concat([df, pd.DataFrame(new_data, index=df.index)], axis=1)


class LiveFeatureEngine:
    r"""Maintains rolling NQ, ES, and YM 1-minute buffers and builds live feature rows."""

    def __init__(self):
        self.buffers: dict[str, deque[dict[str, Any]]] = {
            "NQ": deque(maxlen=MAX_BARS_PER_SYMBOL),
            "ES": deque(maxlen=MAX_BARS_PER_SYMBOL),
            "YM": deque(maxlen=MAX_BARS_PER_SYMBOL),
        }

    def _normalize_bar(self, bar: dict[str, Any]) -> dict[str, Any]:
        r"""Parse timestamp to America/New_York and guarantee all micro/burst keys exist."""
        ts_et = pd.to_datetime(bar["bar_end_utc"], utc=True).tz_convert("America/New_York")
        row = {
            "bar_end_et": ts_et,
            "open": float(bar["o"]),
            "high": float(bar["h"]),
            "low": float(bar["l"]),
            "close": float(bar["c"]),
            "volume": float(bar["v"]),
        }
        # Populate 1m microstructure and sub-minute burst fields (NaN on historical warmup)
        for c in MICRO_BASE_COLS + BURST_BASE_COLS:
            val = bar.get(c, np.nan)
            row[c] = float(val) if val is not None else np.nan
        return row

    def ingest_warmup(self, bars: list[dict[str, Any]]) -> dict[str, int]:
        r"""Load a batch of historical warmup bars sent by NinjaTrader on connect."""
        for b in bars:
            sym = str(b.get("symbol", "")).upper()
            if sym in self.buffers:
                self.buffers[sym].append(self._normalize_bar(b))
        return {k: len(v) for k, v in self.buffers.items()}

    def append_live_bar(self, bar: dict[str, Any]) -> tuple[str, pd.Timestamp] | None:
        r"""Append a single closed 1-minute bar without triggering feature inference yet."""
        sym = str(bar.get("symbol", "")).upper()
        if sym not in self.buffers:
            return None
        norm = self._normalize_bar(bar)
        self.buffers[sym].append(norm)
        return sym, norm["bar_end_et"]

    def is_ready(self) -> bool:
        r"""Return True once NQ, ES, and YM all hold at least 35 rolling 1-minute bars."""
        return min(len(self.buffers["NQ"]), len(self.buffers["ES"]), len(self.buffers["YM"])) >= 35

    def has_symbol_bar_at(self, sym: str, ts_et: pd.Timestamp) -> bool:
        r"""Return True if `sym` has already ingested a 1-minute bar at or after `ts_et`."""
        buf = self.buffers.get(sym)
        if not buf:
            return False
        return pd.Timestamp(buf[-1]["bar_end_et"]) >= pd.Timestamp(ts_et)

    def ingest_live_bar(self, bar: dict[str, Any]) -> pd.DataFrame | None:
        r"""
        Append a single closed 1-minute bar. When an NQ bar arrives and all
        three buffers have at least 35 bars, compute and return the latest
        fully-featured 1-row DataFrame ready for `score_row()`.
        """
        res = self.append_live_bar(bar)
        if res is None:
            return None
        sym, _ = res

        # Only fire inference on NQ bar close once minimum rolling history exists
        if sym != "NQ" or not self.is_ready():
            return None

        return self.build_latest_feature_row()

    def build_latest_feature_row(self) -> pd.DataFrame | None:
        r"""Join rolling NQ/ES/YM buffers and run the exact Phase 3/4 feature pipeline."""
        nq = _compute_symbol_base_indicators(pd.DataFrame(list(self.buffers["NQ"])), is_nq=True)
        es = _compute_symbol_base_indicators(pd.DataFrame(list(self.buffers["ES"])), is_nq=False)
        ym = _compute_symbol_base_indicators(pd.DataFrame(list(self.buffers["YM"])), is_nq=False)

        # Prefix microstructure & burst columns to match Phase 3/4 naming exactly
        nq = nq.rename(columns={
            **{c: f"nq_m_{c}" for c in MICRO_BASE_COLS},
            **{c: f"nq_b_{c}" for c in BURST_BASE_COLS},
        })

        es_keep = ["bar_end_et", "close", "atr_14", "ema9_1m", "ema20_1m", "ema9_5m", "ema20_5m"]
        micro_cols = MICRO_BASE_COLS + BURST_BASE_COLS

        es_struct = es[es_keep].rename(columns={c: f"es_{c}" for c in es_keep if c != "bar_end_et"})
        es_flow = es[["bar_end_et"] + micro_cols].rename(columns={
            **{c: f"es_m_{c}" for c in MICRO_BASE_COLS},
            **{c: f"es_b_{c}" for c in BURST_BASE_COLS},
        })

        ym_struct = ym[es_keep].rename(columns={c: f"ym_{c}" for c in es_keep if c != "bar_end_et"})
        ym_flow = ym[["bar_end_et"] + micro_cols].rename(columns={
            **{c: f"ym_m_{c}" for c in MICRO_BASE_COLS},
            **{c: f"ym_b_{c}" for c in BURST_BASE_COLS},
        })

        # Structural price/EMA state persists across thin pre-market minutes (up to 15m gap),
        # whereas instantaneous 1m/15s order-flow stays strictly within a 65s tolerance.
        df = pd.merge_asof(nq, es_struct, on="bar_end_et", direction="backward", tolerance=pd.Timedelta(minutes=15))
        df = pd.merge_asof(df, es_flow, on="bar_end_et", direction="backward", tolerance=pd.Timedelta(seconds=65))
        df = pd.merge_asof(df, ym_struct, on="bar_end_et", direction="backward", tolerance=pd.Timedelta(minutes=15))
        df = pd.merge_asof(df, ym_flow, on="bar_end_et", direction="backward", tolerance=pd.Timedelta(seconds=65))

        if len(df) < 35:
            return None

        # Run exact Phase 3 & Phase 4 feature and discrete-trigger functions
        df, _ = engineer_features(df)
        df = _add_live_v3_features(df)
        df = add_fresh_break_triggers(df)
        df, _ = add_mr_features_and_triggers(df)
        df = add_pivot_retest_features_and_triggers(df)
        df = add_short_mr_v2_trigger(df)

        return df.iloc[[-1]].copy()