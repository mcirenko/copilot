r"""
Intraday Magnet Levels, Blocking-Magnet Detection & Pre-Open Scalp Tagging (Pillar 1)
=====================================================================================

Shared by Live 1m (`live_feature_engine.py`), Live 1s (`live_1s_engine.py`), and
Historical Replay (`copilot_server.py`) so live trading and replay use identical
zero-lookahead level calculations:

* ETH PDH / PDL : Full prior Globex trading day (18:00-17:00 ET) high & low.
* ONH / ONL     : Current Globex overnight session (18:00-09:30 ET bar close)
                  running high/low pre-open, locked at 09:30 ET for RTH.
* IBH / IBL     : Current 60-minute Initial Balance (09:31-10:30 ET bar closes),
                  active once the 10:30 ET bar completes (`mod >= 630`).
* VWAP & Bands  : Globex VWAP, ±1σ VWAP, and ±2σ VWAP.
"""

from typing import Any

import numpy as np
import pandas as pd

TP1_TREND_SHORT_SPECS = frozenset({"short_ema9_pb_1s", "short_fb_stop1.0"})


def round_tick(price: float, tick: float = 0.25) -> float:
    r"""Round an NQ price to the nearest 0.25-point tick."""
    return round(round(float(price) / tick) * tick, 2)


def _finite_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def is_pre_open_scalp(ts_et: pd.Timestamp) -> bool:
    r"""Return True for alerts firing in the 09:15-09:29 ET pre-open scalp window."""
    mod = int(ts_et.hour) * 60 + int(ts_et.minute)
    return 9 * 60 + 15 <= mod <= 9 * 60 + 29


def add_intraday_level_columns(df: pd.DataFrame) -> pd.DataFrame:
    r"""
    Add zero-lookahead intraday reference level columns to an NQ 1-minute DataFrame
    (sorted by `bar_end_et` with `trading_day`, `high`, `low`, `vwap`, `vwap_std`).

    Added columns:
      - `lvl_eth_pdh`, `lvl_eth_pdl`
      - `lvl_onh`, `lvl_onl`
      - `lvl_ibh`, `lvl_ibl`
      - `vwap_up2`, `vwap_dn2` (if not already present)
    """
    if df.empty:
        return df

    ts = pd.to_datetime(df["bar_end_et"])
    mod = ts.dt.hour * 60 + ts.dt.minute
    tday = df["trading_day"].astype(str)

    # 1. Prior Globex ETH day High / Low (strictly prior trading_day)
    daily_hi = df.groupby(tday, sort=True)["high"].max()
    daily_lo = df.groupby(tday, sort=True)["low"].min()
    prev_hi_map = daily_hi.shift(1)
    prev_lo_map = daily_lo.shift(1)
    lvl_eth_pdh = tday.map(prev_hi_map).astype(float)
    lvl_eth_pdl = tday.map(prev_lo_map).astype(float)

    # 2. Overnight High / Low (18:00-09:30 ET bar closes; running pre-open, locked in RTH)
    is_on = (mod >= 18 * 60) | (mod <= 9 * 60 + 30)
    on_hi_raw = df["high"].where(is_on, np.nan)
    on_lo_raw = df["low"].where(is_on, np.nan)
    lvl_onh = on_hi_raw.groupby(tday).cummax().groupby(tday).ffill()
    lvl_onl = on_lo_raw.groupby(tday).cummin().groupby(tday).ffill()

    # 3. 60m Initial Balance High / Low (09:31-10:30 ET bar closes; active once >= 10:30 ET)
    is_ib_bar = (mod > 9 * 60 + 30) & (mod <= 10 * 60 + 30)
    is_post_ib = (mod >= 10 * 60 + 30) & (mod < 18 * 60)
    ib_hi_map = df["high"].where(is_ib_bar).groupby(tday).max()
    ib_lo_map = df["low"].where(is_ib_bar).groupby(tday).min()
    lvl_ibh = tday.map(ib_hi_map).where(is_post_ib, np.nan).astype(float)
    lvl_ibl = tday.map(ib_lo_map).where(is_post_ib, np.nan).astype(float)

    extra: dict[str, Any] = {
        "lvl_eth_pdh": lvl_eth_pdh,
        "lvl_eth_pdl": lvl_eth_pdl,
        "lvl_onh": lvl_onh,
        "lvl_onl": lvl_onl,
        "lvl_ibh": lvl_ibh,
        "lvl_ibl": lvl_ibl,
    }
    if "vwap" in df.columns and "vwap_std" in df.columns:
        if "vwap_up1" not in df.columns:
            extra["vwap_up1"] = df["vwap"] + df["vwap_std"]
        if "vwap_dn1" not in df.columns:
            extra["vwap_dn1"] = df["vwap"] - df["vwap_std"]
        if "vwap_up2" not in df.columns:
            extra["vwap_up2"] = df["vwap"] + 2.0 * df["vwap_std"]
        if "vwap_dn2" not in df.columns:
            extra["vwap_dn2"] = df["vwap"] - 2.0 * df["vwap_std"]

    # Avoid duplicate column names if re-run
    out = df.drop(columns=[c for c in extra if c in df.columns], errors="ignore")
    return pd.concat([out, pd.DataFrame(extra, index=out.index)], axis=1)


def extract_levels_from_row(row: pd.Series) -> dict[str, float]:
    r"""Extract active tick-rounded intraday magnet levels from a scored 1m row."""
    levels: dict[str, float] = {}

    vwap = _finite_float(row.get("vwap"))
    vwap_std = _finite_float(row.get("vwap_std"))
    if vwap is not None:
        levels["VWAP"] = round_tick(vwap)
        if vwap_std is not None and vwap_std > 0.0:
            levels["+1σ VWAP"] = round_tick(vwap + vwap_std)
            levels["-1σ VWAP"] = round_tick(vwap - vwap_std)
            levels["+2σ VWAP"] = round_tick(vwap + 2.0 * vwap_std)
            levels["-2σ VWAP"] = round_tick(vwap - 2.0 * vwap_std)

    for col, label in (
        ("lvl_eth_pdh", "ETH PDH"),
        ("lvl_eth_pdl", "ETH PDL"),
        ("lvl_onh", "ONH"),
        ("lvl_onl", "ONL"),
        ("lvl_ibh", "IBH"),
        ("lvl_ibl", "IBL"),
    ):
        val = _finite_float(row.get(col))
        if val is not None:
            levels[label] = round_tick(val)

    return levels


def find_blocking_magnets(
    side: str,
    entry_px: float,
    tgt_px: float,
    atr_14: float,
    levels: dict[str, float] | None,
    min_ahead_atr: float = 0.15,
) -> tuple[dict[str, Any] | None, str]:
    r"""
    Identify key intraday magnets sitting strictly between Entry and fixed TP
    (at least `min_ahead_atr` ATR ahead of entry in the trade's direction).

    Returns `(magnet_warning_dict, compact_magnet_text)`.
    """
    if not levels:
        return None, ""

    atr_ref = max(_finite_float(atr_14) or 0.25, 0.25)
    min_ahead_pts = min_ahead_atr * atr_ref
    side_u = str(side).upper()

    hits: list[dict[str, Any]] = []
    for label, px in levels.items():
        val = _finite_float(px)
        if val is None:
            continue
        if side_u == "LONG":
            if (entry_px + min_ahead_pts) <= val < tgt_px:
                dist_pts = val - entry_px
                hits.append({
                    "label": label,
                    "price": round_tick(val),
                    "dist_pts": round(dist_pts, 2),
                    "dist_atr": round(dist_pts / atr_ref, 2),
                })
        else:
            if tgt_px < val <= (entry_px - min_ahead_pts):
                dist_pts = entry_px - val
                hits.append({
                    "label": label,
                    "price": round_tick(val),
                    "dist_pts": round(dist_pts, 2),
                    "dist_atr": round(dist_pts / atr_ref, 2),
                })

    if not hits:
        return None, ""

    hits.sort(key=lambda h: (h["dist_pts"], h["label"]))
    nearest = hits[0]
    extra = f" (+{len(hits) - 1})" if len(hits) > 1 else ""
    magnet_text = f"MAGNET @ {nearest['label']} {nearest['price']:.2f} ({nearest['dist_atr']:.1f} ATR){extra}"
    warning = {
        "label": nearest["label"],
        "price": nearest["price"],
        "dist_pts": nearest["dist_pts"],
        "dist_atr": nearest["dist_atr"],
        "count": len(hits),
        "all": hits,
    }
    return warning, magnet_text


def compute_level_distances(
    close_px: float,
    atr_14: float,
    levels: dict[str, float] | None,
) -> list[dict[str, Any]]:
    r"""Return active magnet levels with live signed distance (pts & ATR) from `close_px`."""
    if not levels:
        return []
    atr_ref = max(_finite_float(atr_14) or 0.25, 0.25)
    out = []
    for label, px in levels.items():
        val = _finite_float(px)
        if val is None:
            continue
        diff = val - close_px
        out.append({
            "label": label,
            "price": round_tick(val),
            "dist_pts": round(diff, 2),
            "dist_atr": round(diff / atr_ref, 2),
        })
    out.sort(key=lambda x: abs(x["dist_pts"]))
    return out
