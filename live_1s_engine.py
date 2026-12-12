r"""
Live 1-Second Intrabar Specialist Engine (Phase 6 — v1.1)
=========================================================

Scores `specialists_1s["short_ema9_pb_1s"]` on incoming 1-second NQ bars from
CopilotStreamer.cs using the prior closed 1-minute NQ/ES/YM context (strict
zero-lookahead) and real-time 5s / 15s / 60s order-flow deques.
"""

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from intraday_levels import extract_levels_from_row, find_blocking_magnets, is_pre_open_scalp


def _round_tick(price: float, tick: float = 0.25) -> float:
    return round(round(price / tick) * tick, 2)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


class Live1sSpecialistEngine:
    r"""Maintains 1m structural context + 65-second NQ order-flow deque for 1s alerts."""

    def __init__(self, bundle: dict[str, Any], hist_nq_parquet: Path | None = None):
        self.spec: dict[str, Any] | None = (bundle.get("specialists_1s") or {}).get("short_ema9_pb_1s")
        self.mini_atr_cutoff: float = float(bundle.get("config", {}).get("mini_atr_cutoff", 30.0))
        self.sec_buf: deque[tuple[int, float, float, float]] = deque(maxlen=120)
        self.ctx: dict[str, Any] | None = None
        self.last_alert_epoch: int = -1
        self.last_score: float = 0.0
        self.last_pct: float = 0.0
        self.daily_atr_seed: float = self._load_daily_atr_seed(hist_nq_parquet)
        if self.spec is not None:
            print(f"[1s Engine] Loaded {self.spec['key']} | thr_alert={self.spec['thr_alert']:.4f} | "
                  f"thr_a_plus={self.spec['thr_a_plus']:.4f} | daily_atr_seed={self.daily_atr_seed:.1f}")

    def _load_daily_atr_seed(self, pq_path: Path | None, period: int = 14) -> float:
        r"""Seed 14-session Wilder Daily ATR from historical NQ parquet (if present)."""
        if pq_path is None or not pq_path.exists():
            return np.nan
        try:
            df = pd.read_parquet(pq_path)
            ts_col = next((c for c in ("bar_end_et", "min_end_et", "timestamp") if c in df.columns), None)
            ts = pd.DatetimeIndex(pd.to_datetime(df[ts_col])) if ts_col else df.index
            ts = ts.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts.tz is None else ts.tz_convert("America/New_York")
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

    def update_1m_context(self, nq_bars: list[dict[str, Any]], row_df: pd.DataFrame) -> None:
        r"""Refresh the prior-closed 1m structural snapshot after each NQ 1m bar close."""
        if self.spec is None or row_df is None or row_df.empty or len(nq_bars) < 35:
            return

        row = row_df.iloc[0]
        df = pd.DataFrame(nq_bars).sort_values("bar_end_et").drop_duplicates("bar_end_et", keep="last").reset_index(drop=True)
        df["tday"] = (df["bar_end_et"] + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")

        # 1m ATR(14), EMAs, RSI(14)
        prev_c = df["close"].shift(1)
        tr = pd.concat([(df["high"] - df["low"]).abs(), (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
        atr_s = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().clip(lower=0.25)
        ema9_1m = df["close"].ewm(span=9, adjust=False).mean()
        ema20_1m = df["close"].ewm(span=20, adjust=False).mean()

        delta = df["close"].diff()
        up = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        dn = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        rsi_s = 100.0 - (100.0 / (1.0 + (up / dn.replace(0, np.nan))))

        low_20 = df["low"].rolling(20).min().shift(1)
        rsi_min_20 = rsi_s.rolling(20).min().shift(1)
        bull_div_raw = ((df["low"] < low_20) & (rsi_s > rsi_min_20 + 3.0) & (rsi_s < 42.0)).astype(int)
        bull_div_recent = float(bull_div_raw.tail(10).max())

        # 2m and 5m HTF EMAs + 5m EMA 40 + 5m SMA 54
        idx_df = df.set_index("bar_end_et")
        c2 = idx_df["close"].resample("2min", closed="right", label="right").last().dropna()
        ema9_2m = c2.ewm(span=9, adjust=False).mean().reindex(idx_df.index, method="ffill").bfill()
        ema20_2m = c2.ewm(span=20, adjust=False).mean().reindex(idx_df.index, method="ffill").bfill()

        c5 = idx_df["close"].resample("5min", closed="right", label="right").last().dropna()
        ema9_5m = c5.ewm(span=9, adjust=False).mean().reindex(idx_df.index, method="ffill").bfill()
        ema20_5m = c5.ewm(span=20, adjust=False).mean().reindex(idx_df.index, method="ffill").bfill()
        ema40_5m = c5.ewm(span=40, adjust=False).mean().reindex(idx_df.index, method="ffill").bfill()
        sma54_5m = c5.rolling(54).mean().reindex(idx_df.index, method="ffill")

        atr_val = float(atr_s.iloc[-1])
        c_val = float(df["close"].iloc[-1])
        h_val = float(df["high"].iloc[-1])

        spread_1m = float((ema9_1m.iloc[-1] - ema20_1m.iloc[-1]) / atr_val)
        spread_2m = float((ema9_2m.iloc[-1] - ema20_2m.iloc[-1]) / atr_val)
        spread_5m_s = (ema9_5m.to_numpy() - ema20_5m.to_numpy()) / atr_s.to_numpy()
        spread_5m = float(spread_5m_s[-1])
        spread_5m_chg5 = float(spread_5m_s[-1] - spread_5m_s[-6]) if len(spread_5m_s) >= 6 else 0.0

        bear_stack = int((ema9_1m.iloc[-1] < ema20_1m.iloc[-1]) and (ema9_2m.iloc[-1] < ema20_2m.iloc[-1]) and (ema9_5m.iloc[-1] < ema20_5m.iloc[-1]))
        is_1m2m_bear = (ema9_1m.iloc[-1] < ema20_1m.iloc[-1]) and (ema9_2m.iloc[-1] < ema20_2m.iloc[-1])
        is_transition_bear = int(is_1m2m_bear and (bear_stack == 0) and ((spread_5m_chg5 < -0.05) or (c_val < float(ema9_5m.iloc[-1]))))

        sma54_val = float(sma54_5m.iloc[-1]) if pd.notna(sma54_5m.iloc[-1]) else np.nan
        in_5m_sma54_chop = (
            1.0 if np.isfinite(sma54_val) and min(float(ema9_5m.iloc[-1]), sma54_val) <= c_val <= max(float(ema9_5m.iloc[-1]), sma54_val)
            else 0.0
        )

        # Current Globex session range, Daily ATR bounds, and ETH prior day H/L
        cur_tday = df["tday"].iloc[-1]
        today_df = df[df["tday"] == cur_tday]
        sess_hi = float(today_df["high"].max())
        sess_lo = float(today_df["low"].min())
        atr_used_pct = ((sess_hi - sess_lo) / self.daily_atr_seed) * 100.0 if np.isfinite(self.daily_atr_seed) and self.daily_atr_seed > 0 else np.nan

        prev_days = df[df["tday"] != cur_tday]
        eth_pdh = float(prev_days["high"].max()) if not prev_days.empty else np.nan
        eth_pdl = float(prev_days["low"].min()) if not prev_days.empty else np.nan

        datr_80_lo = sess_hi - 0.80 * self.daily_atr_seed if np.isfinite(self.daily_atr_seed) else np.nan
        datr_100_lo = sess_hi - 1.00 * self.daily_atr_seed if np.isfinite(self.daily_atr_seed) else np.nan
        datr_80_hi = sess_lo + 0.80 * self.daily_atr_seed if np.isfinite(self.daily_atr_seed) else np.nan
        datr_100_hi = sess_lo + 1.00 * self.daily_atr_seed if np.isfinite(self.daily_atr_seed) else np.nan

        vwap = _safe_float(row.get("vwap", c_val), c_val)
        vwap_std = _safe_float(row.get("vwap_std", 0.0), 0.0)
        vwap_up1, vwap_dn1 = vwap + vwap_std, vwap - vwap_std
        vwap_up2, vwap_dn2 = vwap + 2.0 * vwap_std, vwap - 2.0 * vwap_std

        # Resistance confluence count around prior 1m bar high
        res_levels = [
            float(ema9_1m.iloc[-1]), float(ema20_1m.iloc[-1]),
            float(ema9_2m.iloc[-1]), float(ema20_2m.iloc[-1]),
            float(ema9_5m.iloc[-1]), float(ema20_5m.iloc[-1]),
            float(ema40_5m.iloc[-1]), sma54_val,
            vwap, vwap_up1, vwap_dn1, vwap_up2, vwap_dn2,
            datr_80_hi, datr_80_lo, datr_100_hi, datr_100_lo, eth_pdh, eth_pdl,
        ]
        tol = 0.25 * atr_val
        res_confluence = float(sum(1 for lv in res_levels if np.isfinite(lv) and abs(h_val - lv) <= tol))

        # Room to nearest opposing support below price (in ATR)
        sup_levels = [
            float(ema20_1m.iloc[-1]), float(ema9_2m.iloc[-1]), float(ema20_2m.iloc[-1]),
            float(ema9_5m.iloc[-1]), float(ema20_5m.iloc[-1]), float(ema40_5m.iloc[-1]),
            vwap, vwap_dn1, vwap_dn2, eth_pdh, eth_pdl, datr_80_lo, datr_100_lo,
        ]
        dists = [(c_val - lv) / atr_val for lv in sup_levels if np.isfinite(lv) and ((c_val - lv) / atr_val) > 0.05]
        room_to_support = float(min(min(dists), 8.0)) if dists else 8.0

        # 15-bar EMA 9 touch count
        touched = ((df["high"] >= ema9_1m - 0.15 * atr_s) & (df["close"] <= ema9_1m + 0.10 * atr_s)).astype(int)
        ema9_touch_cnt_15m = float(touched.tail(15).sum())

        ts_et = pd.Timestamp(row["bar_end_et"])
        mod = ts_et.hour * 60 + ts_et.minute
        hhmm = ts_et.hour * 100 + ts_et.minute

        self.ctx = {
            "trading_day": cur_tday,
            "atr_14": atr_val,
            "ema9_1m": float(ema9_1m.iloc[-1]),
            "bear_stack": bear_stack,
            "is_transition_bear": float(is_transition_bear),
            "in_5m_sma54_chop": in_5m_sma54_chop,
            "res_confluence": res_confluence,
            "vwap_std": vwap_std,
            "vwap_z": _safe_float(row.get("vwap_z", np.nan), np.nan),
            "rsi_14": _safe_float(rsi_s.iloc[-1], np.nan),
            "bull_rsi_div_recent": bull_div_recent,
            "er_10": _safe_float(row.get("er_10", np.nan), np.nan),
            "is_open_buffer": float(1 if 915 <= hhmm <= 945 else 0),
            "is_rth": float(1 if 570 <= mod <= 960 else 0),
            "min_from_open": float(mod - 570),
            "atr_used_pct": atr_used_pct,
            "ema_spread_1m_atr": spread_1m,
            "ema_spread_2m_atr": spread_2m,
            "ema_spread_5m_atr": spread_5m,
            "ema_spread_5m_chg5": spread_5m_chg5,
            "dist_ema9_5m": float((c_val - float(ema9_5m.iloc[-1])) / atr_val),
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
            "ema9_touch_cnt_15m": ema9_touch_cnt_15m,
            "levels": extract_levels_from_row(row),
        }

    def _build_rationale(self, feat_row: dict[str, float], X_spec: pd.DataFrame) -> dict[str, Any]:
        r"""Linear feature contributions matching copilot_server.build_alert_rationale()."""
        state_lbl = "Transition-Bear (1m/2m)" if feat_row["is_transition_bear"] >= 0.5 else "MTF Bear Stack"
        trigger_text = (
            f"1s EMA9 rejection ({state_lbl}); 5s dlt {feat_row['dlt_5s']:+.2f}, "
            f"room {feat_row['room_to_support_atr']:.2f} ATR"
        )
        drivers, cautions = [], []
        model = self.spec["model"]
        feats = self.spec["features"]
        try:
            est = model.named_steps["clf"]
            z = model[:-1].transform(X_spec)
            contribs = np.asarray(z, dtype=float).ravel() * np.asarray(est.coef_, dtype=float).ravel()
            raw_vals = X_spec.iloc[0].values
            for idx in np.argsort(contribs)[::-1][:3]:
                if contribs[idx] > 1e-4:
                    drivers.append({"label": feats[idx].replace("_", " "), "val": round(_safe_float(raw_vals[idx]), 2), "impact": round(float(contribs[idx]), 3)})
            for idx in np.argsort(contribs)[:2]:
                if contribs[idx] < -1e-4:
                    cautions.append({"label": feats[idx].replace("_", " "), "val": round(_safe_float(raw_vals[idx]), 2), "impact": round(float(contribs[idx]), 3)})
        except Exception:
            pass
        return {"trigger_text": trigger_text, "drivers": drivers, "cautions": cautions}

    def get_status_dict(self, close_px: float, atr_fallback: float = 0.0) -> dict[str, Any] | None:
        r"""Return the live card payload for short_ema9_pb_1s on every 1m bar update."""
        if self.spec is None:
            return None
        atr = float(self.ctx["atr_14"]) if self.ctx else float(atr_fallback)
        armed = bool(self.ctx and (self.ctx["bear_stack"] == 1 or self.ctx["is_transition_bear"] >= 0.5))
        stop_atr = float(self.spec["stop_atr"])
        tgt_atr = float(self.spec["target_atr"])
        return {
            "key": self.spec["key"],
            "title": self.spec["title"],
            "side": self.spec["side"],
            "tier": self.spec["tier"],
            "note": self.spec["note"],
            "triggered": armed,
            "is_alert": False,
            "is_a_plus": False,
            "raw_score": round(self.last_score, 4),
            "pct_rank": round(self.last_pct, 1),
            "thr_alert": round(float(self.spec["thr_alert"]), 4),
            "thr_a_plus": round(float(self.spec["thr_a_plus"]), 4),
            "stop_atr": stop_atr,
            "target_atr": tgt_atr,
            "entry_px": _round_tick(close_px),
            "stop_px": _round_tick(close_px + stop_atr * atr),
            "tp1_px": _round_tick(close_px - stop_atr * atr),
            "tgt_px": _round_tick(close_px - tgt_atr * atr),
        }

    def on_1s_bar(
        self,
        bar: dict[str, Any],
        news_mgr: Any,
        tracker: Any,
        feedback: Any,
        dominant_regime: str = "TREND DOWN",
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        r"""
        Ingest a completed 1-second NQ bar. Returns (alert_record, spec_status_dict)
        if an alert fired, else (None, None).
        """
        if self.spec is None or self.ctx is None:
            return None, None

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
            return None, None

        # Cooldown check (180s)
        cooldown = int(self.spec.get("cooldown_sec", 180))
        if self.last_alert_epoch > 0 and (sec_epoch - self.last_alert_epoch) < cooldown:
            return None, None

        # Regime condition: BearStack OR TransitionBear
        if not (self.ctx["bear_stack"] == 1 or self.ctx["is_transition_bear"] >= 0.5):
            return None, None

        # Fast price check before rolling order-flow sums
        atr = self.ctx["atr_14"]
        ema9 = self.ctx["ema9_1m"]
        if not (c < o and h >= ema9 - 0.15 * atr and c <= ema9 + 0.05 * atr):
            return None, None

        # Rolling 5s / 15s / 60s order-flow sums from deque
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
        if dlt_5s > -0.15:
            return None, None

        in_blackout, _ = news_mgr.is_in_blackout(ts_et)
        if in_blackout:
            return None, None

        dlt_15s = d15 / t15 if t15 > 0 else 0.0
        dlt_60s = d60 / t60 if t60 > 0 else 0.0

        feat_dict = {
            **self.ctx,
            "dlt_5s": dlt_5s,
            "dlt_15s": dlt_15s,
            "dlt_60s": dlt_60s,
            "lrg_15s": lrg15,
            "min_from_open": float(mod - 570),
            "is_rth": float(1 if 570 <= mod <= 960 else 0),
            "is_open_buffer": float(1 if 555 <= mod <= 585 else 0),
        }

        feats = self.spec["features"]
        X_spec = pd.DataFrame([[feat_dict.get(f, np.nan) for f in feats]], columns=feats).replace([np.inf, -np.inf], np.nan)
        raw_score = float(self.spec["model"].predict_proba(X_spec)[0, 1])
        pct_rank = float(np.interp(raw_score, self.spec["oof_quantiles"], self.spec["pct_grid"]))
        self.last_score = raw_score
        self.last_pct = pct_rank

        if raw_score < self.spec["thr_alert"]:
            return None, None

        self.last_alert_epoch = sec_epoch
        is_a_plus = raw_score >= self.spec["thr_a_plus"]
        stop_atr = float(self.spec["stop_atr"])
        tgt_atr = float(self.spec["target_atr"])
        entry_px = _round_tick(c)
        stop_px = _round_tick(c + stop_atr * atr)
        tp1_px = _round_tick(c - stop_atr * atr)
        tgt_px = _round_tick(c - tgt_atr * atr)
        sizing = "MINIS (NQ)" if atr < self.mini_atr_cutoff else "MICROS (MNQ)"
        pre_open_scalp = is_pre_open_scalp(ts_et)
        magnet_warning, magnet_text = find_blocking_magnets(
            "SHORT", entry_px, tgt_px, atr, self.ctx.get("levels")
        )

        veto_match = feedback.find_veto_match(self.spec["key"], self.spec, X_spec)
        snap = {k: (v if isinstance(v, (int, float)) and np.isfinite(v) else None) for k, v in feat_dict.items()}

        rec = tracker.register(
            {
                "mode": "LIVE_NT8",
                "spec_key": self.spec["key"],
                "time_et": ts_et.strftime("%H:%M:%S"),
                "trading_day": self.ctx["trading_day"],
                "specialist": self.spec["title"],
                "side": "SHORT",
                "tier": self.spec["tier"],
                "grade": "A+" if is_a_plus else "ALERT",
                "pct_rank": round(pct_rank, 1),
                "sizing": sizing,
                "entry_px": entry_px,
                "stop_px": stop_px,
                "tp1_px": tp1_px,
                "tgt_px": tgt_px,
                "stop_atr": stop_atr,
                "target_atr": tgt_atr,
                "horizon_bars": int(self.spec.get("horizon_bars", 20)),
                "atr_14": round(atr, 2),
                "regime": dominant_regime,
                "pre_open_scalp": pre_open_scalp,
                "magnet_warning": magnet_warning,
                "magnet_text": magnet_text,
                "rationale": self._build_rationale(feat_dict, X_spec),
                "veto_match": veto_match,
            },
            feature_snapshot=snap,
        )

        spec_status = {
            "key": self.spec["key"],
            "title": self.spec["title"],
            "side": "SHORT",
            "tier": self.spec["tier"],
            "note": self.spec["note"],
            "triggered": True,
            "is_alert": True,
            "is_a_plus": is_a_plus,
            "raw_score": round(raw_score, 4),
            "pct_rank": round(pct_rank, 1),
            "thr_alert": round(self.spec["thr_alert"], 4),
            "thr_a_plus": round(self.spec["thr_a_plus"], 4),
            "stop_atr": stop_atr,
            "target_atr": tgt_atr,
            "entry_px": entry_px,
            "stop_px": stop_px,
            "tp1_px": tp1_px,
            "tgt_px": tgt_px,
        }
        return rec, spec_status