r"""
Live 1-Second Intrabar Specialist Engine (Multi-Specialist Registry — v1.2)
===========================================================================

Supports an arbitrary registry of 1-second specialists from
`bundle["specialists_1s"]` (currently `short_ema9_pb_1s` [LIVE] and
`long_5m_ema9_dip_1s` [SHADOW]) on incoming 1-second NQ bars from
`CopilotStreamer.cs`, using strictly prior closed 1-minute NQ/ES/YM context
(zero lookahead) and shared real-time 5s / 15s / 60s order-flow deques.
"""

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.indicators import add_base_1m_indicators, compute_mtf_emas, safe_atr_denom
from intraday_levels import (
    TP1_TREND_SHORT_SPECS,
    add_intraday_level_columns,
    extract_levels_from_row,
    find_blocking_magnets,
    is_pre_open_scalp,
)
from risk_sizer import compute_position_size


def _round_tick(price: float, tick: float = 0.25) -> float:
    return round(round(price / tick) * tick, 2)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


class Live1sSpecialistEngine:
    r"""Maintains unified bear/bull 1m structural context + 65s NQ order-flow deque."""

    def __init__(self, bundle: dict[str, Any], hist_nq_parquet: Path | None = None):
        raw_specs = bundle.get("specialists_1s") or {}
        self.specs: dict[str, dict[str, Any]] = dict(raw_specs)
        self.sec_buf: deque[tuple[int, float, float, float]] = deque(maxlen=120)
        self.ctx: dict[str, Any] | None = None
        self.last_alert_epoch: dict[str, int] = {k: -1 for k in self.specs}
        self.last_score: dict[str, float] = {k: 0.0 for k in self.specs}
        self.last_pct: dict[str, float] = {k: 0.0 for k in self.specs}
        self.daily_atr_seed: float = self._load_daily_atr_seed(hist_nq_parquet)
        for key, spec in self.specs.items():
            print(
                f"[1s Engine] Loaded {key} ({spec.get('side', '?')}/{spec.get('tier', '?')}) | "
                f"thr_alert={spec['thr_alert']:.4f} | thr_a_plus={spec['thr_a_plus']:.4f} | "
                f"daily_atr_seed={self.daily_atr_seed:.1f}"
            )

    def _load_daily_atr_seed(self, pq_path: Path | None, period: int = 14) -> float:
        r"""Seed 14-session Wilder Daily ATR from historical NQ parquet (if present)."""
        if pq_path is None or not pq_path.exists():
            return np.nan
        try:
            df = pd.read_parquet(pq_path)
            ts_col = next((c for c in ("bar_end_et", "min_end_et", "timestamp") if c in df.columns), None)
            ts = pd.DatetimeIndex(pd.to_datetime(df[ts_col])) if ts_col else df.index
            ts = (
                ts.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT")
                if ts.tz is None
                else ts.tz_convert("America/New_York")
            )
            h_col = next(c for c in ("high", "nq_high", "h") if c in df.columns)
            l_col = next(c for c in ("low", "nq_low", "l") if c in df.columns)
            c_col = next(c for c in ("close", "nq_close", "c") if c in df.columns)
            tmp = pd.DataFrame({
                "tday": (ts + pd.Timedelta(hours=6)).normalize(),
                "h": pd.to_numeric(df[h_col], errors="coerce"),
                "l": pd.to_numeric(df[l_col], errors="coerce"),
                "c": pd.to_numeric(df[c_col], errors="coerce"),
            }).dropna()
            daily = tmp.groupby("tday").agg(s_high=("h", "max"), s_low=("l", "min"), s_close=("c", "last"))
            if len(daily) < period:
                return np.nan
            atr_val, prev_c, completed = 0.0, np.nan, 0
            for _, r in daily.tail(40).iterrows():
                tr = r["s_high"] - r["s_low"]
                if np.isfinite(prev_c):
                    tr = max(tr, abs(r["s_high"] - prev_c), abs(r["s_low"] - prev_c))
                completed += 1
                n = min(completed, period)
                atr_val = ((n - 1) * atr_val + tr) / n
                prev_c = r["s_close"]
            return float(atr_val)
        except Exception:
            return np.nan

    def compute_1m_context_snapshot(
        self,
        nq_bars: list[dict[str, Any]] | None,
        row_df: pd.DataFrame,
        nq_base_df: pd.DataFrame | None = None,
    ) -> dict[str, Any] | None:
        r"""
        Pure, thread-safe computation of the prior-closed 1m context snapshot.
        Safe to execute in `asyncio.to_thread()` without mutating `self.ctx`.
        When `nq_base_df` (already computed by `build_feature_row_from_snapshots`)
        is provided, skips rebuilding the 3,000-row DataFrame and base indicators.
        """
        if not self.specs or row_df is None or row_df.empty:
            return None

        row = row_df.iloc[0]
        if nq_base_df is not None:
            if len(nq_base_df) < 35:
                return None
            df = nq_base_df
            extras = compute_mtf_emas(
                df, tfs=(), spans=(), extra_5m_spans=(40,), include_5m_sma54=True, bfill_htf=True
            )
            ema40_5m = extras["ema40_5m"]
            sma54_5m = extras["sma54_5m"]
        else:
            if not nq_bars or len(nq_bars) < 35:
                return None
            df = (
                pd.DataFrame(nq_bars)
                .sort_values("bar_end_et")
                .drop_duplicates("bar_end_et", keep="last")
                .reset_index(drop=True)
            )
            # Canonical base 1m indicators (Wilder ATR-14, 1m/2m/5m EMAs, 5m SMA 54, Globex VWAP)
            df = add_base_1m_indicators(
                df,
                tfs=(1, 2, 5),
                spans=(9, 20),
                extra_5m_spans=(40,),
                include_5m_sma54=True,
                bfill_htf=True,
                include_vwap=True,
                vwap_bands=(1, 2),
                fill_zero_vol=True,
                warn_missing_vol_label="[1s Engine WARN]",
            )
            ema40_5m = df["ema40_5m"]
            sma54_5m = df["sma54_5m"]

        atr_s = df["atr_14"]
        atr_denom_s = safe_atr_denom(atr_s)
        atr_med30 = atr_s.rolling(30, min_periods=10).median().replace(0, np.nan)
        atr_rel_30 = float(atr_s.iloc[-1] / atr_med30.iloc[-1]) if pd.notna(atr_med30.iloc[-1]) else np.nan

        ema9_1m = df["ema9_1m"]
        ema20_1m = df["ema20_1m"]
        ema9_2m = df["ema9_2m"]
        ema20_2m = df["ema20_2m"]
        ema9_5m = df["ema9_5m"]
        ema20_5m = df["ema20_5m"]

        delta = df["close"].diff()
        up = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        dn = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        rsi_s = 100.0 - (100.0 / (1.0 + (up / dn.replace(0, np.nan))))

        low_20 = df["low"].rolling(20).min().shift(1)
        high_20 = df["high"].rolling(20).max().shift(1)
        rsi_min_20 = rsi_s.rolling(20).min().shift(1)
        rsi_max_20 = rsi_s.rolling(20).max().shift(1)
        bull_div_raw = ((df["low"] < low_20) & (rsi_s > rsi_min_20 + 3.0) & (rsi_s < 42.0)).astype(int)
        bear_div_raw = ((df["high"] > high_20) & (rsi_s < rsi_max_20 - 3.0) & (rsi_s > 58.0)).astype(int)
        bull_div_recent = float(bull_div_raw.tail(10).max())
        bear_div_recent = float(bear_div_raw.tail(10).max())

        atr_val = float(atr_s.iloc[-1])
        atr_denom = float(atr_denom_s.iloc[-1])
        c_val = float(df["close"].iloc[-1])
        h_val = float(df["high"].iloc[-1])
        l_val = float(df["low"].iloc[-1])
        e9_1m_v = float(ema9_1m.iloc[-1])
        e20_1m_v = float(ema20_1m.iloc[-1])
        e9_2m_v = float(ema9_2m.iloc[-1])
        e20_2m_v = float(ema20_2m.iloc[-1])
        e9_5m_v = float(ema9_5m.iloc[-1])
        e20_5m_v = float(ema20_5m.iloc[-1])
        e40_5m_v = float(ema40_5m.iloc[-1])

        spread_1m = float((e9_1m_v - e20_1m_v) / atr_denom)
        spread_2m = float((e9_2m_v - e20_2m_v) / atr_denom)
        spread_5m_s = (ema9_5m.to_numpy() - ema20_5m.to_numpy()) / atr_denom_s.to_numpy()
        spread_5m = float(spread_5m_s[-1])
        spread_5m_chg5 = float(spread_5m_s[-1] - spread_5m_s[-6]) if len(spread_5m_s) >= 6 else 0.0

        ema9_slope10_1m = float((e9_1m_v - float(ema9_1m.iloc[-11])) / atr_denom) if len(ema9_1m) >= 11 else np.nan
        ema9_slope3_5m = float((e9_5m_v - float(ema9_5m.iloc[-16])) / atr_denom) if len(ema9_5m) >= 16 else np.nan

        # Bear & Bull stacks + consecutive bars in bull stack
        e9_1_arr, e20_1_arr = ema9_1m.to_numpy(), ema20_1m.to_numpy()
        e9_2_arr, e20_2_arr = ema9_2m.to_numpy(), ema20_2m.to_numpy()
        e9_5_arr, e20_5_arr = ema9_5m.to_numpy(), ema20_5m.to_numpy()

        bear_stack = int((e9_1m_v < e20_1m_v) and (e9_2m_v < e20_2m_v) and (e9_5m_v < e20_5m_v))
        is_1m2m_bear = (e9_1m_v < e20_1m_v) and (e9_2m_v < e20_2m_v)
        is_transition_bear = int(
            is_1m2m_bear and (bear_stack == 0) and ((spread_5m_chg5 < -0.05) or (c_val < e9_5m_v))
        )

        bull_stack_s = pd.Series(
            ((e9_1_arr > e20_1_arr) & (e9_2_arr > e20_2_arr) & (e9_5_arr > e20_5_arr)).astype(int)
        )
        bull_stack = int(bull_stack_s.iloc[-1])
        bars_in_bull_stack = float(
            bull_stack_s.groupby((bull_stack_s != bull_stack_s.shift()).cumsum()).cumsum().iloc[-1]
        )
        bull_5m_trend = int(e9_5m_v > e20_5m_v)

        sma54_val = float(sma54_5m.iloc[-1]) if pd.notna(sma54_5m.iloc[-1]) else np.nan
        in_5m_sma54_chop = (
            1.0 if np.isfinite(sma54_val) and min(e9_5m_v, sma54_val) <= c_val <= max(e9_5m_v, sma54_val)
            else 0.0
        )

        # Efficiency ratio (10-bar) and 15-bar range-span overlap ratio (matching research_long_ema9_search.py)
        net_10 = abs(c_val - float(df["close"].iloc[-11])) if len(df) >= 11 else 0.0
        path_10 = float(df["close"].diff().abs().tail(10).sum())
        er_10 = float(net_10 / path_10) if path_10 > 0 else 0.0

        bar_rng = (df["high"] - df["low"]).clip(lower=0.25)
        if len(df) >= 15:
            span_15 = max(float(df["high"].tail(15).max() - df["low"].tail(15).min()), 0.25)
            sum_rng_15 = float(bar_rng.tail(15).sum())
            overlap_ratio_15 = float(np.clip(span_15 / sum_rng_15, 0.0, 1.0)) if sum_rng_15 > 0 else np.nan
        else:
            overlap_ratio_15 = np.nan

        # Globex VWAP & VWAP Z slope5 (from canonical add_base_1m_indicators)
        vwap_s = df["vwap"]
        vwap_std_s = df["vwap_std"]
        vwap_z_s = (df["close"] - vwap_s) / vwap_std_s.replace(0, np.nan)

        vwap = _safe_float(row.get("vwap", float(vwap_s.iloc[-1])), float(vwap_s.iloc[-1]))
        vwap_std = _safe_float(row.get("vwap_std", float(vwap_std_s.iloc[-1])), float(vwap_std_s.iloc[-1]))
        vwap_z = _safe_float(row.get("vwap_z", float(vwap_z_s.iloc[-1]) if pd.notna(vwap_z_s.iloc[-1]) else np.nan), np.nan)
        vwap_z_slope5 = (
            float(vwap_z_s.iloc[-1] - vwap_z_s.iloc[-6])
            if len(vwap_z_s) >= 6 and pd.notna(vwap_z_s.iloc[-1]) and pd.notna(vwap_z_s.iloc[-6])
            else _safe_float(row.get("vwap_z_slope5", np.nan), np.nan)
        )
        above_vwap = 1.0 if c_val > vwap else 0.0
        vwap_up1, vwap_dn1 = vwap + vwap_std, vwap - vwap_std
        vwap_up2, vwap_dn2 = vwap + 2.0 * vwap_std, vwap - 2.0 * vwap_std

        # Current Globex session range, Daily ATR bounds, and Pillar 1 intraday levels
        cur_tday = df["trading_day"].iloc[-1]
        today_df = df[df["trading_day"] == cur_tday]
        sess_hi = float(today_df["high"].max())
        sess_lo = float(today_df["low"].min())
        atr_used_pct = (
            ((sess_hi - sess_lo) / self.daily_atr_seed) * 100.0
            if np.isfinite(self.daily_atr_seed) and self.daily_atr_seed > 0
            else np.nan
        )

        # Compute Pillar 1 intraday levels on df if not already present on row_df
        lvl_eth_pdh = _safe_float(row.get("lvl_eth_pdh", np.nan), np.nan)
        lvl_eth_pdl = _safe_float(row.get("lvl_eth_pdl", np.nan), np.nan)
        lvl_onh = _safe_float(row.get("lvl_onh", np.nan), np.nan)
        lvl_onl = _safe_float(row.get("lvl_onl", np.nan), np.nan)
        lvl_ibh = _safe_float(row.get("lvl_ibh", np.nan), np.nan)
        lvl_ibl = _safe_float(row.get("lvl_ibl", np.nan), np.nan)
        if not np.isfinite(lvl_onh) or not np.isfinite(lvl_onl):
            tmp_l = add_intraday_level_columns(
                pd.DataFrame({
                    "bar_end_et": df["bar_end_et"],
                    "trading_day": df["trading_day"],
                    "high": df["high"],
                    "low": df["low"],
                    "vwap": vwap_s,
                    "vwap_std": vwap_std_s,
                })
            ).iloc[-1]
            lvl_eth_pdh = _safe_float(tmp_l.get("lvl_eth_pdh", np.nan), np.nan)
            lvl_eth_pdl = _safe_float(tmp_l.get("lvl_eth_pdl", np.nan), np.nan)
            lvl_onh = _safe_float(tmp_l.get("lvl_onh", np.nan), np.nan)
            lvl_onl = _safe_float(tmp_l.get("lvl_onl", np.nan), np.nan)
            lvl_ibh = _safe_float(tmp_l.get("lvl_ibh", np.nan), np.nan)
            lvl_ibl = _safe_float(tmp_l.get("lvl_ibl", np.nan), np.nan)

        datr_80_lo = sess_hi - 0.80 * self.daily_atr_seed if np.isfinite(self.daily_atr_seed) else np.nan
        datr_100_lo = sess_hi - 1.00 * self.daily_atr_seed if np.isfinite(self.daily_atr_seed) else np.nan
        datr_80_hi = sess_lo + 0.80 * self.daily_atr_seed if np.isfinite(self.daily_atr_seed) else np.nan
        datr_100_hi = sess_lo + 1.00 * self.daily_atr_seed if np.isfinite(self.daily_atr_seed) else np.nan

        # Level confluence around prior 1m bar high (short) and low (long)
        all_conf_levels = [
            e9_1m_v, e20_1m_v, e9_2m_v, e20_2m_v, e9_5m_v, e20_5m_v, e40_5m_v, sma54_val,
            vwap, vwap_up1, vwap_dn1, vwap_up2, vwap_dn2,
            datr_80_hi, datr_80_lo, datr_100_hi, datr_100_lo, lvl_eth_pdh, lvl_eth_pdl,
        ]
        tol = 0.25 * atr_val
        res_confluence = float(sum(1 for lv in all_conf_levels if np.isfinite(lv) and abs(h_val - lv) <= tol))
        sup_confluence = float(sum(1 for lv in all_conf_levels if np.isfinite(lv) and abs(l_val - lv) <= tol))

        # Room to nearest opposing support below (short) & resistance above (long)
        sup_levels = [
            e20_1m_v, e9_2m_v, e20_2m_v, e9_5m_v, e20_5m_v, e40_5m_v,
            vwap, vwap_dn1, vwap_dn2, lvl_eth_pdh, lvl_eth_pdl, datr_80_lo, datr_100_lo,
        ]
        sup_dists = [(c_val - lv) / atr_denom for lv in sup_levels if np.isfinite(lv) and ((c_val - lv) / atr_denom) > 0.05]
        room_to_support = float(min(min(sup_dists), 8.0)) if sup_dists else 8.0

        res_levels = [
            e20_1m_v, e9_2m_v, e20_2m_v, e9_5m_v, e20_5m_v, e40_5m_v,
            vwap, vwap_up1, vwap_up2, lvl_eth_pdh, lvl_eth_pdl, lvl_onh, lvl_ibh, datr_80_hi, datr_100_hi,
        ]
        res_dists = [(lv - c_val) / atr_denom for lv in res_levels if np.isfinite(lv) and ((lv - c_val) / atr_denom) > 0.05]
        room_to_resistance = float(min(min(res_dists), 8.0)) if res_dists else 8.0

        # Intraday magnet distance features for long_5m_ema9_dip_1s
        dist_onh_atr = float((lvl_onh - c_val) / atr_denom) if np.isfinite(lvl_onh) else np.nan
        dist_onl_atr = float((c_val - lvl_onl) / atr_denom) if np.isfinite(lvl_onl) else np.nan
        dist_pdh_atr = float((lvl_eth_pdh - c_val) / atr_denom) if np.isfinite(lvl_eth_pdh) else np.nan
        dist_pdl_atr = float((c_val - lvl_eth_pdl) / atr_denom) if np.isfinite(lvl_eth_pdl) else np.nan
        above_onh = 1.0 if (np.isfinite(lvl_onh) and c_val > lvl_onh) else 0.0
        above_pdh = 1.0 if (np.isfinite(lvl_eth_pdh) and c_val > lvl_eth_pdh) else 0.0

        # 15-bar EMA 9 touch count (bear pullback)
        touched = ((df["high"] >= ema9_1m - 0.15 * atr_s) & (df["close"] <= ema9_1m + 0.10 * atr_s)).astype(int)
        ema9_touch_cnt_15m = float(touched.tail(15).sum())

        ts_et = pd.Timestamp(row["bar_end_et"])
        mod = ts_et.hour * 60 + ts_et.minute

        levels_dict = extract_levels_from_row(row)
        if not levels_dict:
            levels_dict = {}
            if np.isfinite(vwap):
                levels_dict["VWAP"] = _round_tick(vwap)
                if vwap_std > 0:
                    levels_dict["+1σ VWAP"] = _round_tick(vwap_up1)
                    levels_dict["-1σ VWAP"] = _round_tick(vwap_dn1)
                    levels_dict["+2σ VWAP"] = _round_tick(vwap_up2)
                    levels_dict["-2σ VWAP"] = _round_tick(vwap_dn2)
            for lbl, val in (
                ("ETH PDH", lvl_eth_pdh), ("ETH PDL", lvl_eth_pdl),
                ("ONH", lvl_onh), ("ONL", lvl_onl),
                ("IBH", lvl_ibh), ("IBL", lvl_ibl),
            ):
                if np.isfinite(val):
                    levels_dict[lbl] = _round_tick(val)

        return {
            "trading_day": cur_tday,
            "atr_14": atr_val,
            "atr_rel_30": atr_rel_30,
            "ema9_1m": e9_1m_v,
            "ema9_5m": e9_5m_v,
            "bear_stack": bear_stack,
            "is_transition_bear": float(is_transition_bear),
            "bull_stack": bull_stack,
            "bull_5m_trend": bull_5m_trend,
            "bars_in_bull_stack": bars_in_bull_stack,
            "in_5m_sma54_chop": in_5m_sma54_chop,
            "res_confluence": res_confluence,
            "sup_confluence": sup_confluence,
            "above_vwap": above_vwap,
            "vwap_std": vwap_std,
            "vwap_z": vwap_z,
            "vwap_z_slope5": vwap_z_slope5,
            "rsi_14": _safe_float(rsi_s.iloc[-1], np.nan),
            "bull_rsi_div_recent": bull_div_recent,
            "bear_rsi_div_recent": bear_div_recent,
            "er_10": er_10,
            "overlap_ratio_15": overlap_ratio_15,
            "is_open_buffer": float(1 if 555 <= mod <= 585 else 0),  # 09:15-09:45 ET (matches research_voice_hypotheses.py)
            "is_rth": float(1 if 570 <= mod <= 960 else 0),
            "is_lunch": float(1 if 720 <= mod <= 840 else 0),
            "min_from_open": float(mod - 570),
            "atr_used_pct": atr_used_pct,
            "ema_spread_1m_atr": spread_1m,
            "ema_spread_2m_atr": spread_2m,
            "ema_spread_5m_atr": spread_5m,
            "ema_spread_5m_chg5": spread_5m_chg5,
            "ema9_slope10_1m": ema9_slope10_1m,
            "ema9_slope3_5m": ema9_slope3_5m,
            "dist_ema9_5m": float((c_val - e9_5m_v) / atr_denom),
            "dist_onh_atr": dist_onh_atr,
            "dist_onl_atr": dist_onl_atr,
            "dist_pdh_atr": dist_pdh_atr,
            "dist_pdl_atr": dist_pdl_atr,
            "above_onh": above_onh,
            "above_pdh": above_pdh,
            "es_dist_ema9_5m": _safe_float(row.get("es_dist_ema9_5m", np.nan), np.nan),
            "es_ema_spread_5m": _safe_float(row.get("es_ema_spread_5m", np.nan), np.nan),
            "ym_dist_ema9_5m": _safe_float(row.get("ym_dist_ema9_5m", np.nan), np.nan),
            "ym_ema_spread_5m": _safe_float(row.get("ym_ema_spread_5m", np.nan), np.nan),
            "nq_minus_es_5": _safe_float(row.get("nq_minus_es_5", np.nan), np.nan),
            "idx_align_5m": _safe_float(row.get("idx_align_5m", np.nan), np.nan),
            "es_b_dlt_ratio_15s": _safe_float(row.get("es_b_dlt_ratio_15s", np.nan), np.nan),
            "es_m_delta_ratio_5m": _safe_float(row.get("es_m_delta_ratio_5m", np.nan), np.nan),
            "ym_b_dlt_ratio_15s": _safe_float(row.get("ym_b_dlt_ratio_15s", np.nan), np.nan),
            "ym_m_delta_ratio_5m": _safe_float(row.get("ym_m_delta_ratio_5m", np.nan), np.nan),
            "room_to_support_atr": room_to_support,
            "room_to_resistance_atr": room_to_resistance,
            "ema9_touch_cnt_15m": ema9_touch_cnt_15m,
            "levels": levels_dict,
        }

    def apply_1m_context(self, new_ctx: dict[str, Any] | None) -> None:
        r"""Atomically install a precomputed 1m context dict on the event loop."""
        if new_ctx is not None:
            self.ctx = new_ctx

    def update_1m_context(
        self,
        nq_bars: list[dict[str, Any]] | None,
        row_df: pd.DataFrame,
        nq_base_df: pd.DataFrame | None = None,
    ) -> None:
        r"""Refresh the prior-closed 1m bear + bull + intraday-level snapshot after each NQ 1m bar close."""
        new_ctx = self.compute_1m_context_snapshot(nq_bars, row_df, nq_base_df=nq_base_df)
        self.apply_1m_context(new_ctx)

    def _build_rationale(self, spec: dict[str, Any], feat_row: dict[str, float], X_spec: pd.DataFrame) -> dict[str, Any]:
        r"""Linear feature contributions matching copilot_server.build_alert_rationale()."""
        side = str(spec.get("side", "SHORT")).upper()
        if side == "LONG":
            trigger_text = (
                f"1s 5m-EMA9 dip bounce (5m bull trend); 5s dlt {feat_row['dlt_5s']:+.2f}, "
                f"room {feat_row.get('room_to_resistance_atr', 0.0):.2f} ATR"
            )
        else:
            state_lbl = "Transition-Bear (1m/2m)" if feat_row.get("is_transition_bear", 0.0) >= 0.5 else "MTF Bear Stack"
            trigger_text = (
                f"1s EMA9 rejection ({state_lbl}); 5s dlt {feat_row['dlt_5s']:+.2f}, "
                f"room {feat_row.get('room_to_support_atr', 0.0):.2f} ATR"
            )

        drivers, cautions = [], []
        model = spec["model"]
        feats = spec["features"]
        try:
            est = model.named_steps["clf"]
            z = model[:-1].transform(X_spec)
            contribs = np.asarray(z, dtype=float).ravel() * np.asarray(est.coef_, dtype=float).ravel()
            raw_vals = X_spec.iloc[0].values
            for idx in np.argsort(contribs)[::-1][:3]:
                if contribs[idx] > 1e-4:
                    drivers.append({
                        "label": feats[idx].replace("_", " "),
                        "val": round(_safe_float(raw_vals[idx]), 2),
                        "impact": round(float(contribs[idx]), 3),
                    })
            for idx in np.argsort(contribs)[:2]:
                if contribs[idx] < -1e-4:
                    cautions.append({
                        "label": feats[idx].replace("_", " "),
                        "val": round(_safe_float(raw_vals[idx]), 2),
                        "impact": round(float(contribs[idx]), 3),
                    })
        except Exception:
            pass
        return {"trigger_text": trigger_text, "drivers": drivers, "cautions": cautions}

    def _is_armed(self, spec: dict[str, Any]) -> bool:
        if self.ctx is None:
            return False
        trig_type = spec.get("trigger_type") or ("ema9_5m_dip_long" if spec.get("side") == "LONG" else "ema9_1m_pb_short")
        if trig_type == "ema9_5m_dip_long":
            return bool(self.ctx["bull_5m_trend"] == 1)
        return bool(self.ctx["bear_stack"] == 1 or self.ctx["is_transition_bear"] >= 0.5)

    def get_status_dicts(
        self,
        close_px: float,
        atr_fallback: float = 0.0,
        risk_cfg: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, Any]]:
        r"""Return live specialist card payloads for every registered 1s specialist."""
        out: dict[str, dict[str, Any]] = {}
        if not self.specs:
            return out

        atr = float(self.ctx["atr_14"]) if self.ctx else float(atr_fallback)
        entry_px = _round_tick(close_px)
        for key, spec in self.specs.items():
            side = str(spec.get("side", "SHORT")).upper()
            stop_atr = float(spec["stop_atr"])
            tgt_atr = float(spec["target_atr"])
            if side == "LONG":
                stop_px = _round_tick(close_px - stop_atr * atr)
                tgt_px = _round_tick(close_px + tgt_atr * atr)
                tp1_px = None
            else:
                stop_px = _round_tick(close_px + stop_atr * atr)
                tgt_px = _round_tick(close_px - tgt_atr * atr)
                tp1_px = _round_tick(close_px - stop_atr * atr) if key in TP1_TREND_SHORT_SPECS else None

            size_info = compute_position_size(abs(entry_px - stop_px), spec["tier"], risk_cfg)
            out[key] = {
                "key": key,
                "title": spec["title"],
                "side": side,
                "tier": spec["tier"],
                "note": spec["note"],
                "triggered": self._is_armed(spec),
                "is_alert": False,
                "is_a_plus": False,
                "raw_score": round(self.last_score.get(key, 0.0), 4),
                "pct_rank": round(self.last_pct.get(key, 0.0), 1),
                "thr_alert": round(float(spec["thr_alert"]), 4),
                "thr_a_plus": round(float(spec["thr_a_plus"]), 4),
                "stop_atr": stop_atr,
                "target_atr": tgt_atr,
                "entry_px": entry_px,
                "stop_px": stop_px,
                "tp1_px": tp1_px,
                "tgt_px": tgt_px,
                "sizing": size_info["label"],
                "sizing_label": size_info["label"],
                "sizing_info": size_info,
            }
        return out

    def get_status_dict(
        self,
        close_px: float,
        atr_fallback: float = 0.0,
        risk_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        r"""Backwards-compatible single-dict accessor returning short_ema9_pb_1s if loaded."""
        all_st = self.get_status_dicts(close_px, atr_fallback=atr_fallback, risk_cfg=risk_cfg)
        return all_st.get("short_ema9_pb_1s") or (next(iter(all_st.values()), None))

    def _compute_orderflow_metrics(self, sec_epoch: int) -> tuple[float, float, float, float]:
        r"""Compute rolling 5s/15s/60s delta ratios and 15s large-trade count from deque."""
        d5 = t5 = d15 = t15 = d60 = t60 = lrg15 = 0.0
        for s_ep, bv, sv, lr in self.sec_buf:
            age = sec_epoch - s_ep
            if age < 0 or age >= 60:
                continue
            d = bv - sv
            tot = bv + sv
            d60 += d
            t60 += tot
            if age < 15:
                d15 += d
                t15 += tot
                lrg15 += lr
            if age < 5:
                d5 += d
                t5 += tot
        dlt_5s = d5 / t5 if t5 > 0 else 0.0
        dlt_15s = d15 / t15 if t15 > 0 else 0.0
        dlt_60s = d60 / t60 if t60 > 0 else 0.0
        return dlt_5s, dlt_15s, dlt_60s, lrg15

    def build_1s_feature_dict(
        self,
        spec: dict[str, Any],
        bar: dict[str, Any],
        ts_et: pd.Timestamp,
        dlt_5s: float,
        dlt_15s: float,
        dlt_60s: float,
        lrg_15s: float,
    ) -> dict[str, Any]:
        r"""Build the exact feature dict fed to `spec["model"]` (used by live + parity tests)."""
        assert self.ctx is not None
        o = _safe_float(bar.get("o"))
        l = _safe_float(bar.get("l"))
        c = _safe_float(bar.get("c"))
        atr = max(float(self.ctx["atr_14"]), 0.25)

        feat_dict: dict[str, Any] = {
            **self.ctx,
            "dlt_5s": dlt_5s,
            "dlt_15s": dlt_15s,
            "dlt_60s": dlt_60s,
            "dlt_accel_5v15": dlt_5s - dlt_15s,
            "lrg_15s": lrg_15s,
            "sec_lower_wick_atr": (min(o, c) - l) / atr,
        }

        # Preserve exact short_ema9_pb_1s runtime time fields; long_5m_ema9_dip_1s uses prior-1m time fields
        trig_type = spec.get("trigger_type") or ("ema9_5m_dip_long" if spec.get("side") == "LONG" else "ema9_1m_pb_short")
        if trig_type == "ema9_1m_pb_short":
            mod = ts_et.hour * 60 + ts_et.minute
            feat_dict["min_from_open"] = float(mod - 570)
            feat_dict["is_rth"] = float(1 if 570 <= mod <= 960 else 0)
            feat_dict["is_open_buffer"] = float(1 if 555 <= mod <= 585 else 0)
        return feat_dict

    def on_1s_bar(
        self,
        bar: dict[str, Any],
        news_mgr: Any,
        tracker: Any,
        feedback: Any,
        dominant_regime: str = "TREND DOWN",
        risk_cfg: dict[str, Any] | None = None,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        r"""
        Ingest a completed 1-second NQ bar and evaluate all registered 1s specialists.
        Returns a list of `(alert_record, spec_status_dict)` pairs for every specialist
        that fired on this second.
        """
        if not self.specs or self.ctx is None:
            return []

        ts_et = pd.to_datetime(bar["sec_end_utc"], utc=True).tz_convert("America/New_York")
        sec_epoch = int(ts_et.timestamp())
        o = _safe_float(bar.get("o"))
        h = _safe_float(bar.get("h"))
        l = _safe_float(bar.get("l"))
        c = _safe_float(bar.get("c"))
        buy_v = _safe_float(bar.get("buy_v"))
        sell_v = _safe_float(bar.get("sell_v"))
        lrg = _safe_float(bar.get("large_ntr"))

        self.sec_buf.append((sec_epoch, buy_v, sell_v, lrg))

        # Active window: 06:00 - 16:00 ET
        mod = ts_et.hour * 60 + ts_et.minute
        if not (6 * 60 <= mod <= 16 * 60):
            return []

        atr = float(self.ctx["atr_14"])
        ema9_1m = float(self.ctx["ema9_1m"])
        ema9_5m = float(self.ctx["ema9_5m"])

        # Fast pre-filter: check which specialists pass cooldown + regime + price geometry
        candidates: list[tuple[str, dict[str, Any], str]] = []
        for key, spec in self.specs.items():
            cooldown = int(spec.get("cooldown_sec", 180))
            last_ep = self.last_alert_epoch.get(key, -1)
            if last_ep > 0 and (sec_epoch - last_ep) < cooldown:
                continue
            if not self._is_armed(spec):
                continue

            trig_type = spec.get("trigger_type") or ("ema9_5m_dip_long" if spec.get("side") == "LONG" else "ema9_1m_pb_short")
            if trig_type == "ema9_5m_dip_long":
                if c > o and l <= ema9_5m + 0.20 * atr and c >= ema9_5m - 0.20 * atr:
                    candidates.append((key, spec, trig_type))
            else:
                if c < o and h >= ema9_1m - 0.15 * atr and c <= ema9_1m + 0.05 * atr:
                    candidates.append((key, spec, trig_type))

        if not candidates:
            return []

        # Compute rolling order-flow metrics once for all passing candidates
        dlt_5s, dlt_15s, dlt_60s, lrg_15s = self._compute_orderflow_metrics(sec_epoch)

        # News blackout check once
        in_blackout, _ = news_mgr.is_in_blackout(ts_et)
        if in_blackout:
            return []

        fired: list[tuple[dict[str, Any], dict[str, Any]]] = []
        pre_open_scalp = is_pre_open_scalp(ts_et)
        entry_px = _round_tick(c)

        for key, spec, trig_type in candidates:
            # Order-flow gate per trigger archetype
            if trig_type == "ema9_5m_dip_long":
                if dlt_5s < 0.05:
                    continue
            else:
                if dlt_5s > -0.15:
                    continue

            feat_dict = self.build_1s_feature_dict(spec, bar, ts_et, dlt_5s, dlt_15s, dlt_60s, lrg_15s)
            feats = spec["features"]
            X_spec = pd.DataFrame([[feat_dict.get(f, np.nan) for f in feats]], columns=feats).replace(
                [np.inf, -np.inf], np.nan
            )
            raw_score = float(spec["model"].predict_proba(X_spec)[0, 1])
            pct_rank = float(np.interp(raw_score, spec["oof_quantiles"], spec["pct_grid"]))
            self.last_score[key] = raw_score
            self.last_pct[key] = pct_rank

            enforce_a_plus = bool(spec.get("enforce_a_plus_only", False)) or (key == "long_5m_ema9_dip_1s")
            min_thr = float(spec["thr_a_plus"]) if enforce_a_plus else float(spec["thr_alert"])
            if raw_score < min_thr:
                continue

            self.last_alert_epoch[key] = sec_epoch
            is_a_plus = raw_score >= float(spec["thr_a_plus"])
            side = str(spec.get("side", "SHORT")).upper()
            stop_atr = float(spec["stop_atr"])
            tgt_atr = float(spec["target_atr"])
            if side == "LONG":
                stop_px = _round_tick(c - stop_atr * atr)
                tgt_px = _round_tick(c + tgt_atr * atr)
                tp1_px = None
            else:
                stop_px = _round_tick(c + stop_atr * atr)
                tgt_px = _round_tick(c - tgt_atr * atr)
                tp1_px = _round_tick(c - stop_atr * atr) if key in TP1_TREND_SHORT_SPECS else None

            size_info = compute_position_size(abs(entry_px - stop_px), spec["tier"], risk_cfg)
            magnet_warning, magnet_text = find_blocking_magnets(
                side, entry_px, tgt_px, atr, self.ctx.get("levels")
            )
            veto_match = feedback.find_veto_match(key, spec, X_spec)
            snap = {
                k: (v if isinstance(v, (int, float)) and np.isfinite(v) else None)
                for k, v in feat_dict.items()
            }

            rec = tracker.register(
                {
                    "mode": "LIVE_NT8",
                    "cadence": "1s",
                    "entry_epoch": float(sec_epoch),
                    "spec_key": key,
                    "time_et": ts_et.strftime("%H:%M:%S"),
                    "trading_day": self.ctx["trading_day"],
                    "specialist": spec["title"],
                    "side": side,
                    "tier": spec["tier"],
                    "grade": "A+" if is_a_plus else "ALERT",
                    "pct_rank": round(pct_rank, 1),
                    "sizing": size_info["label"],
                    "sizing_label": size_info["label"],
                    "sizing_info": size_info,
                    "entry_px": entry_px,
                    "stop_px": stop_px,
                    "tp1_px": tp1_px,
                    "tgt_px": tgt_px,
                    "stop_atr": stop_atr,
                    "target_atr": tgt_atr,
                    "horizon_bars": int(spec.get("horizon_bars", 20)),
                    "atr_14": round(atr, 2),
                    "regime": dominant_regime,
                    "pre_open_scalp": pre_open_scalp,
                    "magnet_warning": magnet_warning,
                    "magnet_text": magnet_text,
                    "rationale": self._build_rationale(spec, feat_dict, X_spec),
                    "veto_match": veto_match,
                },
                feature_snapshot=snap,
            )

            spec_status = {
                "key": key,
                "title": spec["title"],
                "side": side,
                "tier": spec["tier"],
                "note": spec["note"],
                "triggered": True,
                "is_alert": True,
                "is_a_plus": is_a_plus,
                "raw_score": round(raw_score, 4),
                "pct_rank": round(pct_rank, 1),
                "thr_alert": round(float(spec["thr_alert"]), 4),
                "thr_a_plus": round(float(spec["thr_a_plus"]), 4),
                "stop_atr": stop_atr,
                "target_atr": tgt_atr,
                "entry_px": entry_px,
                "stop_px": stop_px,
                "tp1_px": tp1_px,
                "tgt_px": tgt_px,
                "sizing": size_info["label"],
                "sizing_label": size_info["label"],
                "sizing_info": size_info,
            }
            fired.append((rec, spec_status))

        return fired
