r"""
Frozen Canonical 1-Minute Base Indicators (`features/indicators.py`)
====================================================================

Single source of truth for base 1-minute structural indicators shared by:
  - `etl_1min.py` (offline historical ETL)
  - `live_feature_engine.py` (real-time 1m multi-index engine)
  - `live_1s_engine.py` (real-time 1s intrabar engine prior-1m context)
  - `pivot_retest_features.py` (5m SMA 54 & safe ATR denominator)

Guarantees zero divergence in Wilder's ATR(14), 1m/2m/5m EMAs, 5m SMA 54,
and Globex (18:00 ET) session VWAP + volume-weighted standard deviation bands.

Design rules:
  - `compute_wilder_atr()` returns the raw unfloored Wilder EWM (`alpha=1/14`,
    `adjust=False`, `min_periods=1`) across all engines.
  - Use `safe_atr_denom()` (`clip(lower=0.25)`) strictly as a division-by-zero
    denominator guard when normalizing distances/ratios, never to distort raw
    `atr_14`.
  - Higher-timeframe (`2m`, `5m`) indicators always resample with
    `closed="right", label="right"` on `bar_end_et` and forward-fill (`ffill`)
    for strict zero-lookahead causality.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ATR_DENOM_FLOOR = 0.25


def compute_trading_day(bar_end_et: pd.Series) -> pd.Series:
    r"""Map bar-end ET timestamps to Globex trading day (`18:00 ET` rolls to next date)."""
    return (bar_end_et + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")


def compute_wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    r"""
    Compute canonical Wilder's ATR (`alpha = 1 / period`, `adjust=False`,
    `min_periods=1`, unfloored).
    """
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / float(period), adjust=False, min_periods=1).mean()


def safe_atr_denom(atr: pd.Series, floor: float = ATR_DENOM_FLOOR) -> pd.Series:
    r"""Return a positive denominator-safe copy of `atr` without altering raw `atr_14`."""
    return atr.clip(lower=float(floor))


def compute_5m_sma54(df: pd.DataFrame) -> pd.Series:
    r"""
    Compute zero-lookahead 5-minute 54-bar SMA resampled on `bar_end_et`
    (`closed="right", label="right"`, forward-filled only, never backfilled).
    """
    ts_close = df.set_index("bar_end_et")["close"]
    c5 = ts_close.resample("5min", closed="right", label="right").last().dropna()
    sma54 = c5.rolling(54).mean().reindex(ts_close.index, method="ffill")
    return pd.Series(sma54.to_numpy(), index=df.index, name="sma54_5m")


def compute_mtf_emas(
    df: pd.DataFrame,
    tfs: tuple[int, ...] = (1, 2, 5),
    spans: tuple[int, ...] = (9, 20),
    extra_5m_spans: tuple[int, ...] = (),
    include_5m_sma54: bool = False,
    bfill_htf: bool = True,
) -> dict[str, pd.Series]:
    r"""
    Compute zero-lookahead 1m and resampled HTF (`2m`, `5m`, ...) EMAs on `bar_end_et`.

    Parameters
    ----------
    tfs : tuple[int, ...]
        Timeframes in minutes (e.g. `(1, 2, 5)` for NQ, `(1, 5)` for ES/YM).
    spans : tuple[int, ...]
        EMA spans computed for every timeframe in `tfs`.
    extra_5m_spans : tuple[int, ...]
        Additional 5-minute EMA spans (e.g. `(40,)` for `ema40_5m`).
    include_5m_sma54 : bool
        If True, also compute `sma54_5m` (never backfilled).
    bfill_htf : bool
        If True, backfill leading NaNs on HTF EMAs prior to the first completed
        HTF bar boundary (safe for live rolling buffers).
    """
    out: dict[str, pd.Series] = {}
    if 1 in tfs:
        for span in spans:
            out[f"ema{span}_1m"] = df["close"].ewm(span=span, adjust=False).mean()

    htf_tfs = [tf for tf in tfs if tf > 1]
    need_5m = (5 in htf_tfs) or bool(extra_5m_spans) or include_5m_sma54
    if not htf_tfs and not need_5m:
        return out

    ts_close = df.set_index("bar_end_et")["close"]

    for tf in htf_tfs:
        htf = ts_close.resample(f"{tf}min", closed="right", label="right").last().dropna()
        tf_spans = list(spans)
        if tf == 5:
            for sp in extra_5m_spans:
                if sp not in tf_spans:
                    tf_spans.append(sp)
        for sp in tf_spans:
            ema_s = htf.ewm(span=sp, adjust=False).mean().reindex(ts_close.index, method="ffill")
            if bfill_htf:
                ema_s = ema_s.bfill()
            out[f"ema{sp}_{tf}m"] = pd.Series(ema_s.to_numpy(), index=df.index)
        if tf == 5 and include_5m_sma54:
            sma54 = htf.rolling(54).mean().reindex(ts_close.index, method="ffill")
            out["sma54_5m"] = pd.Series(sma54.to_numpy(), index=df.index)

    if (5 not in htf_tfs) and (extra_5m_spans or include_5m_sma54):
        c5 = ts_close.resample("5min", closed="right", label="right").last().dropna()
        for sp in extra_5m_spans:
            ema_s = c5.ewm(span=sp, adjust=False).mean().reindex(ts_close.index, method="ffill")
            if bfill_htf:
                ema_s = ema_s.bfill()
            out[f"ema{sp}_5m"] = pd.Series(ema_s.to_numpy(), index=df.index)
        if include_5m_sma54:
            sma54 = c5.rolling(54).mean().reindex(ts_close.index, method="ffill")
            out["sma54_5m"] = pd.Series(sma54.to_numpy(), index=df.index)

    return out


def compute_globex_vwap(
    df: pd.DataFrame,
    trading_day: pd.Series | None = None,
    bands: tuple[int, ...] = (1, 2, 3),
    fill_zero_vol: bool = True,
    warn_missing_vol_label: str | None = None,
) -> dict[str, pd.Series]:
    r"""
    Compute Globex session-reset (18:00 ET) VWAP and volume-weighted std bands.

    Supports both `"volume"` (canonical/ETL) and `"v"` (raw NT8 stream) columns.
    If neither column exists, logs a warning when `warn_missing_vol_label` is
    provided and falls back to unit weight (`1.0`).
    """
    tday = trading_day if trading_day is not None else compute_trading_day(df["bar_end_et"])
    tp = (df["high"] + df["low"] + df["close"]) / 3.0

    if "volume" in df.columns:
        vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)
    elif "v" in df.columns:
        vol = pd.to_numeric(df["v"], errors="coerce").fillna(0.0).clip(lower=0.0)
    else:
        if warn_missing_vol_label:
            print(
                f"{warn_missing_vol_label} Missing volume column ('volume'/'v') "
                "in nq_bars; falling back to unweighted VWAP."
            )
        vol = pd.Series(1.0, index=df.index, dtype=float)

    cum_v = vol.groupby(tday, sort=False).cumsum().replace(0, np.nan)
    cum_pv = (tp * vol).groupby(tday, sort=False).cumsum()
    cum_pv2 = ((tp ** 2) * vol).groupby(tday, sort=False).cumsum()

    vwap = cum_pv / cum_v
    if fill_zero_vol:
        vwap = vwap.ffill().fillna(df["close"])

    var = ((cum_pv2 / cum_v) - (vwap ** 2)).clip(lower=0.0)
    if fill_zero_vol:
        var = var.fillna(0.0)
    vwap_std = np.sqrt(var)

    out: dict[str, pd.Series] = {
        "vwap": vwap,
        "vwap_std": vwap_std,
    }
    for k in bands:
        out[f"vwap_up{k}"] = vwap + float(k) * vwap_std
        out[f"vwap_dn{k}"] = vwap - float(k) * vwap_std
    return out


def add_base_1m_indicators(
    df: pd.DataFrame,
    *,
    tfs: tuple[int, ...] = (1, 2, 5),
    spans: tuple[int, ...] = (9, 20),
    extra_5m_spans: tuple[int, ...] = (),
    include_5m_sma54: bool = False,
    bfill_htf: bool = True,
    include_vwap: bool = True,
    vwap_bands: tuple[int, ...] = (1, 2, 3),
    fill_zero_vol: bool = True,
    warn_missing_vol_label: str | None = None,
) -> pd.DataFrame:
    r"""
    Attach canonical `trading_day`, Wilder `atr_14`, MTF EMAs (+ optional 5m extras),
    and optional Globex VWAP + std bands to a bar-end-sorted 1-minute DataFrame.
    """
    tday = compute_trading_day(df["bar_end_et"])
    cols: dict[str, pd.Series] = {
        "trading_day": tday,
        "atr_14": compute_wilder_atr(df, period=14),
    }
    cols.update(
        compute_mtf_emas(
            df,
            tfs=tfs,
            spans=spans,
            extra_5m_spans=extra_5m_spans,
            include_5m_sma54=include_5m_sma54,
            bfill_htf=bfill_htf,
        )
    )
    if include_vwap:
        cols.update(
            compute_globex_vwap(
                df,
                trading_day=tday,
                bands=vwap_bands,
                fill_zero_vol=fill_zero_vol,
                warn_missing_vol_label=warn_missing_vol_label,
            )
        )

    drop_existing = [c for c in cols if c in df.columns]
    base = df.drop(columns=drop_existing) if drop_existing else df
    return pd.concat([base, pd.DataFrame(cols, index=df.index)], axis=1)
