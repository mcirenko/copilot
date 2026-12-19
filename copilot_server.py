r"""
Live Trading Copilot Sidecar Server & Replay Engine (Phase 5B — Outcome Tracking)
=================================================================================

Design Decisions & Changes from Previous Version:
* Real-Time Alert Outcome Tracker (`AlertTracker`):
  - Assigns every triggered alert a unique `id` and tracks it across subsequent
    1-minute bars in both Historical Replay and Live NT8 modes.
  - Evaluates each bar's `high`, `low`, and `close` against `stop_px` and `tgt_px`.
  - Uses the exact conservative Phase 4 barrier rules:
      1. If both SL and TP are touched in the same 1-minute bar -> `SL HIT`.
      2. If only TP is touched -> `TP HIT` (`+target_atr / stop_atr - friction_r`).
      3. If neither is touched within `horizon_bars` (15m) -> `TIMEOUT`
         (mark-to-market exit at bar close minus 2-tick slippage).
      4. If replay ends while an alert is still open -> `EOD` mark-to-market.
  - Advisory 3-minute early-invalidation flag (`early_cut_warn`) on
    `short_fb_stop1.0` when bar-3 close is <= -0.25 ATR (leaves official
    SL/TP accounting untouched).
  - Logs resolved `LIVE_NT8` alerts to `data/live_alerts_log.csv`.
* Reconnect-Safe Session Tracking & UI Hydration:
  - `/ws/nt8` reconnects on the same trading day no longer wipe `state.tracker`
    (preventing TP/SL/Net R counters from resetting mid-session).
  - `/ws/ui` immediately pushes a `session_sync` payload with all current
    alerts and `session_stats` so browser refreshes and `CopilotOverlay`
    reloads stay 100% in sync with the server.
* Backend Feedback Guard:
  - Rejects empty `tag` on `/api/alert/{alert_id}/feedback` (HTTP 400).
"""

import asyncio
import csv
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analytics_engine import compute_analytics
from features import (
    add_fresh_break_triggers,
    add_mr_features_and_triggers,
    add_v3_features,
    engineer_features,
    load_and_join_data,
    score_model,
)
from feedback_store import FEATURE_LABELS, FeedbackStore, format_feature_label
from intraday_levels import (
    TP1_TREND_SHORT_SPECS,
    add_intraday_level_columns,
    compute_level_distances,
    extract_levels_from_row,
    find_blocking_magnets,
    is_pre_open_scalp,
)
from live_1s_engine import Live1sSpecialistEngine
from live_feature_engine import LiveFeatureEngine, build_feature_row_from_snapshots
from live_tape import LiveTapeRecorder
from news_calendar import NewsCalendarManager
from news_wire import BreakingNewsWire
from pivot_retest_features import add_pivot_retest_features_and_triggers
from short_mr_v2_features import add_short_mr_v2_trigger
from risk_sizer import (
    compute_position_size,
    load_risk_config,
    normalize_risk_config,
    save_risk_config,
)
from voice_journal import SETUP_AND_TRADE_TAGS, VoiceJournalManager

BASE_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot")
DATA_DIR = BASE_DIR / "data"
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
DASHBOARD_PATH = BASE_DIR / "dashboard.html"

# Honest deployment status badges derived from full-year OOF calibration
SPECIALIST_META = {
    "short_fb_stop1.0": {
        "title": "Short Fresh Break",
        "side": "SHORT",
        "tier": "LIVE",
        "note": "Primary verified edge (+0.072R OOF / +0.094R Lockbox) | 3m <= -0.25 ATR cut watch",
        "trigger_col": "short_fb",
    },
    "long_mr_stop1.5": {
        "title": "Long VWAP Mean-Rev",
        "side": "LONG",
        "tier": "CONDITIONAL",
        "note": "Hard veto: bear 1m/2m stack | Enforced A+ only (>=p85)",
        "trigger_col": "long_mr",
    },
    "short_mr_stop1.5": {
        "title": "Short VWAP Mean-Rev",
        "side": "SHORT",
        "tier": "SHADOW",
        "note": "Paper-observe only (-0.047R full-year OOF) | Gate: P(Trend Up) < 75%",
        "trigger_col": "short_mr",
    },
    "long_pivot_retest_60m": {
        "title": "Long Pivot Retest (60m)",
        "side": "LONG",
        "tier": "SHADOW",
        "note": "Paper-observe SHADOW | Enforced A+ only (>=p85) | 1.5 ATR SL, Trail 2m EMA9 (>=3m, 60m)",
        "trigger_col": "long_pivot_retest",
    },
    "short_mr_v2_2sig": {
        "title": "Short VWAP 2σ Failed-Pop (v2)",
        "side": "SHORT",
        "tier": "SHADOW",
        "note": "SHADOW Challenger vs short_mr_stop1.5 | Pure structural: vwap_z>=2.0, close<1m EMA9, P(Up)<65%, 10m cd | 1.5/2.5 ATR (30m)",
        "trigger_col": "short_mr_v2_raw",
    },
}

FEEDBACK_LOG_PATH = DATA_DIR / "feedback_episodes.jsonl"
ALERTS_CSV_PATH = DATA_DIR / "live_alerts_log.csv"
RISK_CONFIG_PATH = DATA_DIR / "risk_config.json"
LIVE_TAPE_DIR = DATA_DIR / "live_tape"
ES_YM_SYNC_WAIT_SEC = 1.5  # Max non-blocking wait for same-minute ES/YM close after NQ closes


class FeedbackRequest(BaseModel):
    vote: str          # "VETO" or "APPROVE"
    tag: str = ""      # e.g., "Bear EMA Stack", "Fake-Out"
    note: str = ""


app = FastAPI(title="NQ Quant Copilot Sidecar")
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
JOURNAL_DIR = DATA_DIR / "journal"
JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
JOURNAL_HTML_PATH = BASE_DIR / "journal.html"
ANALYTICS_HTML_PATH = BASE_DIR / "analytics.html"
app.mount("/journal_files", StaticFiles(directory=str(JOURNAL_DIR)), name="journal_files")


def round_tick(price: float, tick: float = 0.25) -> float:
    r"""Round an NQ price to the nearest 0.25-point tick."""
    return round(round(price / tick) * tick, 2)


def safe_float(val: Any, default: float = 0.0) -> float:
    r"""Convert numpy/pandas scalars to finite JSON-safe floats."""
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def get_current_trading_day_et(now_et: pd.Timestamp | None = None) -> str:
    r"""Return CME Globex trading day (YYYY-MM-DD) using 18:00 ET rollover."""
    ts = pd.Timestamp.now(tz="America/New_York") if now_et is None else pd.Timestamp(now_et)
    if ts.tzinfo is None:
        ts = ts.tz_localize("America/New_York")
    else:
        ts = ts.tz_convert("America/New_York")
    return (ts + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")


class AlertTracker:
    r"""
    Tracks active and completed alerts bar-by-bar using conservative
    triple-barrier rules (SL priority on same-bar touch, horizon timeout,
    and 2-tick slippage deduction).
    """

    def __init__(
        self,
        slippage_pts: float = 0.50,
        on_resolve_cb: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.slippage_pts = slippage_pts
        self.on_resolve_cb = on_resolve_cb
        self.reset()

    def reset(self) -> None:
        r"""Clear tracked alerts when starting a new replay or new trading day."""
        self.next_id: int = 1
        self.alerts: list[dict[str, Any]] = []
        self.snapshots: dict[int, dict[str, float]] = {}
        self.active_trading_day: str = ""
        self.last_fire_ts: dict[str, tuple[str, pd.Timestamp]] = {}

    def is_in_cooldown(self, spec_key: str, trading_day: str, ts_et: pd.Timestamp, cooldown_bars: int) -> bool:
        r"""Return True if `spec_key` fired within `cooldown_bars` minutes on the same trading day."""
        if cooldown_bars <= 0:
            return False
        prev = self.last_fire_ts.get(spec_key)
        if not prev:
            return False
        prev_day, prev_ts = prev
        if prev_day != trading_day:
            return False
        dt_min = (pd.Timestamp(ts_et) - pd.Timestamp(prev_ts)).total_seconds() / 60.0
        return 0.0 <= dt_min <= float(cooldown_bars)

    def mark_fired(self, spec_key: str, trading_day: str, ts_et: pd.Timestamp) -> None:
        r"""Record the latest non-vetoed alert timestamp for per-specialist cooldown tracking."""
        self.last_fire_ts[spec_key] = (str(trading_day or ""), pd.Timestamp(ts_et))

    def prune_to_trading_day(self, cur_tday: str) -> bool:
        r"""
        Ensure tracked LIVE alerts belong strictly to `cur_tday`.
        Returns True if stale prior-day alerts were cleared.
        """
        tday = str(cur_tday or "").strip()
        if not tday:
            return False
        has_stale = bool(
            (self.active_trading_day and self.active_trading_day != tday)
            or any(str(a.get("trading_day", "") or "") not in ("", tday) for a in self.alerts)
        )
        if has_stale:
            self.reset()
            self.active_trading_day = tday
            return True
        if not self.active_trading_day:
            self.active_trading_day = tday
        return False

    def register(self, alert: dict[str, Any], feature_snapshot: dict[str, float] | None = None) -> dict[str, Any]:
        tday = str(alert.get("trading_day", "") or "")
        if tday and not self.active_trading_day:
            self.active_trading_day = tday

        tp1_px = alert.get("tp1_px")
        if tp1_px is None and alert.get("spec_key") in TP1_TREND_SHORT_SPECS:
            stop_dist = max(safe_float(alert.get("stop_atr", 1.0)) * safe_float(alert.get("atr_14", 0.0)), 0.25)
            entry_v = safe_float(alert.get("entry_px", 0.0))
            tp1_px = round_tick(entry_v - stop_dist) if alert.get("side") == "SHORT" else round_tick(entry_v + stop_dist)

        record = {
            **alert,
            "id": self.next_id,
            "cadence": str(alert.get("cadence", "1m") or "1m"),
            "entry_epoch": float(alert["entry_epoch"]) if alert.get("entry_epoch") is not None else None,
            "bars_elapsed": 0,
            "status": "OPEN",
            "exit_px": None,
            "exit_time_et": None,
            "net_r": 0.0,
            "net_pts": 0.0,
            "mfe_pts": 0.0,
            "mae_pts": 0.0,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "exit_mode": str(alert.get("exit_mode", "fixed") or "fixed"),
            "trail_col": alert.get("trail_col"),
            "min_bars_before_trail": int(alert.get("min_bars_before_trail", 3) or 3),
            "trail_px": alert.get("trail_px"),
            "tp1_px": tp1_px,
            "tp1_hit": False,
            "tp1_time_et": None,
            "runner_status": "OPEN" if tp1_px is not None else None,
            "runner_exit_px": None,
            "runner_exit_time_et": None,
            "mgmt_net_r": 0.0,
            "pre_open_scalp": bool(alert.get("pre_open_scalp", False)),
            "magnet_warning": alert.get("magnet_warning"),
            "magnet_text": str(alert.get("magnet_text", "") or ""),
            "feedback": None,
            "early_cut_warn": False,
            "early_cut_px": None,
        }
        if feature_snapshot is not None:
            self.snapshots[record["id"]] = feature_snapshot
        self.next_id += 1
        self.alerts.append(record)
        return record

    @staticmethod
    def _update_excursion(
        a: dict[str, Any],
        high_px: float,
        low_px: float,
        stop_dist: float,
        sl_hit: bool,
        tp_hit: bool,
    ) -> None:
        r"""Track cumulative MFE / MAE in points and R multiples (clamped at exit barrier)."""
        entry_px = float(a["entry_px"])
        stop_px = float(a["stop_px"])
        raw_tgt = a.get("tgt_px")
        has_tgt = raw_tgt is not None
        tgt_px = float(raw_tgt) if has_tgt else entry_px
        if a["side"] == "LONG":
            raw_fav = max(0.0, high_px - entry_px)
            raw_adv = max(0.0, entry_px - low_px)
            max_stop_pts = max(0.0, entry_px - stop_px)
            max_tgt_pts = max(0.0, tgt_px - entry_px) if has_tgt else raw_fav
        else:
            raw_fav = max(0.0, entry_px - low_px)
            raw_adv = max(0.0, high_px - entry_px)
            max_stop_pts = max(0.0, stop_px - entry_px)
            max_tgt_pts = max(0.0, entry_px - tgt_px) if has_tgt else raw_fav

        prev_mfe = float(a.get("mfe_pts", 0.0))
        prev_mae = float(a.get("mae_pts", 0.0))
        if sl_hit:
            new_mae = max(prev_mae, max_stop_pts)
            new_mfe = prev_mfe
        elif tp_hit:
            new_mfe = max(prev_mfe, max_tgt_pts)
            new_mae = max(prev_mae, min(raw_adv, max_stop_pts))
        else:
            new_mfe = max(prev_mfe, raw_fav)
            new_mae = max(prev_mae, raw_adv)

        a["mfe_pts"] = round(new_mfe, 2)
        a["mae_pts"] = round(new_mae, 2)
        a["mfe_r"] = round(new_mfe / stop_dist, 2)
        a["mae_r"] = round(new_mae / stop_dist, 2)

    @staticmethod
    def _update_tp1_runner(
        a: dict[str, Any],
        high_px: float,
        low_px: float,
        close_px: float,
        time_str: str,
        sl_hit: bool,
        tp_hit: bool,
        is_timeout: bool,
        mtm_r: float,
        friction_r: float,
        reward_r: float,
    ) -> None:
        r"""Advisory TP1 (+1.0R) 50% scale-out + breakeven runner accounting."""
        tp1_px = a.get("tp1_px")
        if tp1_px is None:
            a["mgmt_net_r"] = a["net_r"]
            return

        was_tp1_hit = bool(a.get("tp1_hit"))
        if not was_tp1_hit:
            if sl_hit:
                # Conservative tie-break: same-bar SL + TP1/TP resolves as SL HIT
                a["runner_status"] = "SL HIT"
                a["runner_exit_px"] = a["stop_px"]
                a["runner_exit_time_et"] = time_str
                a["mgmt_net_r"] = a["net_r"]
            elif tp_hit:
                a["tp1_hit"] = True
                a["tp1_time_et"] = time_str
                a["runner_status"] = "TP HIT"
                a["runner_exit_px"] = a["tgt_px"]
                a["runner_exit_time_et"] = time_str
                a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (reward_r - friction_r), 3)
            else:
                tp1_touched = (low_px <= tp1_px) if a["side"] == "SHORT" else (high_px >= tp1_px)
                if tp1_touched:
                    a["tp1_hit"] = True
                    a["tp1_time_et"] = time_str
                    if is_timeout:
                        a["runner_status"] = "TIMEOUT"
                        a["runner_exit_px"] = round_tick(close_px)
                        a["runner_exit_time_et"] = time_str
                    a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (mtm_r - friction_r), 3)
                else:
                    if is_timeout:
                        a["runner_status"] = "TIMEOUT"
                        a["runner_exit_px"] = round_tick(close_px)
                        a["runner_exit_time_et"] = time_str
                    a["mgmt_net_r"] = a["net_r"]
        elif a.get("runner_status") == "OPEN":
            # Runner stop sits at breakeven (entry_px) after prior-bar TP1 touch
            be_hit = (high_px >= a["entry_px"]) if a["side"] == "SHORT" else (low_px <= a["entry_px"])
            if be_hit:
                # Conservative tie-break: BE stop takes priority over final TP on same bar
                a["runner_status"] = "BE HIT"
                a["runner_exit_px"] = a["entry_px"]
                a["runner_exit_time_et"] = time_str
                a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (0.0 - friction_r), 3)
            elif tp_hit:
                a["runner_status"] = "TP HIT"
                a["runner_exit_px"] = a["tgt_px"]
                a["runner_exit_time_et"] = time_str
                a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (reward_r - friction_r), 3)
            elif is_timeout:
                a["runner_status"] = "TIMEOUT"
                a["runner_exit_px"] = round_tick(close_px)
                a["runner_exit_time_et"] = time_str
                a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (mtm_r - friction_r), 3)
            else:
                a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (mtm_r - friction_r), 3)

    def update_on_1s_bar(
        self,
        high_px: float,
        low_px: float,
        close_px: float,
        time_str: str,
        sec_epoch: float | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        r"""
        Real-time 1-second intrabar check for all OPEN alerts.
        For `cadence == "1s"` alerts, this is the sole price/barrier/excursion
        and exact wall-clock timeout evaluator (preventing 1m bar pre-entry
        contamination). For `cadence == "1m"` alerts, it evaluates real-time
        SL/TP/TP1/BE and excursions without advancing 1m `bars_elapsed`.
        Returns `(milestone_updates, tick_updates)`:
          - `milestone_updates`: alerts that just resolved (`SL HIT` / `TP HIT` / `TIMEOUT`)
            or crossed `tp1_hit` / `BE HIT` (broadcast to UI + NT8 overlay).
          - `tick_updates`: still-OPEN alerts with updated live P&L / MAE / MFE
            (broadcast to browser dashboard only, avoiding NT8 redraw churn).
        """
        milestones: list[dict[str, Any]] = []
        ticks: list[dict[str, Any]] = []
        for a in self.alerts:
            if a["status"] != "OPEN":
                continue

            entry_ep = a.get("entry_epoch")
            if sec_epoch is not None and entry_ep is not None and float(sec_epoch) <= float(entry_ep):
                continue

            stop_dist = max(a["stop_atr"] * a["atr_14"], 0.25)
            friction_r = self.slippage_pts / stop_dist
            is_trail = (str(a.get("exit_mode", "fixed") or "fixed") != "fixed") or (a.get("tgt_px") is None)
            reward_r = (a["target_atr"] / a["stop_atr"]) if (not is_trail and a["stop_atr"] > 0) else 0.0

            is_1s = str(a.get("cadence", "1m") or "1m") == "1s"
            is_timeout = False
            if is_1s and sec_epoch is not None and entry_ep is not None:
                elapsed_sec = max(0.0, float(sec_epoch) - float(entry_ep))
                a["bars_elapsed"] = int(elapsed_sec // 60.0)
                is_timeout = elapsed_sec >= float(a["horizon_bars"]) * 60.0

            if a["side"] == "LONG":
                sl_hit = low_px <= a["stop_px"]
                tp_hit = (False if is_trail else (high_px >= a["tgt_px"]))
                mtm_r = (close_px - a["entry_px"]) / stop_dist
            else:
                sl_hit = high_px >= a["stop_px"]
                tp_hit = (False if is_trail else (low_px <= a["tgt_px"]))
                mtm_r = (a["entry_px"] - close_px) / stop_dist

            prev_tp1 = bool(a.get("tp1_hit"))
            prev_runner = a.get("runner_status")
            self._update_excursion(a, high_px, low_px, stop_dist, sl_hit, tp_hit)

            resolved_now = False
            resolved_timeout = False
            if sl_hit:
                a["status"] = "SL HIT"
                a["exit_px"] = a["stop_px"]
                a["exit_time_et"] = time_str
                a["net_r"] = round(-1.0 - friction_r, 3)
                raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
                resolved_now = True
            elif tp_hit:
                a["status"] = "TP HIT"
                a["exit_px"] = a["tgt_px"]
                a["exit_time_et"] = time_str
                a["net_r"] = round(reward_r - friction_r, 3)
                raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
                resolved_now = True
            elif is_timeout:
                a["status"] = "TIMEOUT"
                a["exit_px"] = round_tick(close_px)
                a["exit_time_et"] = time_str
                a["net_r"] = round(mtm_r - friction_r, 3)
                raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
                resolved_now = True
                resolved_timeout = True
            else:
                a["net_r"] = round(mtm_r - friction_r, 3)
                raw_pts = (close_px - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - close_px)
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)

            self._update_tp1_runner(
                a, high_px, low_px, close_px, time_str,
                sl_hit=sl_hit, tp_hit=tp_hit, is_timeout=resolved_timeout,
                mtm_r=mtm_r, friction_r=friction_r, reward_r=reward_r,
            )

            if resolved_now:
                self._handle_resolved(a)

            milestone_changed = (
                resolved_now
                or (bool(a.get("tp1_hit")) != prev_tp1)
                or (a.get("runner_status") != prev_runner)
            )
            if milestone_changed:
                milestones.append(dict(a))
            else:
                ticks.append(dict(a))

        return milestones, ticks

    def update_on_bar(
        self,
        high_px: float,
        low_px: float,
        close_px: float,
        time_str: str,
        trail_levels: dict[str, float] | None = None,
        bar_end_epoch: float | None = None,
    ) -> list[dict[str, Any]]:
        r"""
        Advance all OPEN 1-minute alerts by one 1-minute bar.
        For `cadence == "1s"` alerts, NEVER evaluates 1m `high_px`/`low_px`
        (which include pre-entry intrabar prices); uses `bar_end_epoch` + `close_px`
        solely as a silent-tape timeout fallback once exact wall-clock horizon expires.
        """
        updated = []
        for a in self.alerts:
            if a["status"] != "OPEN":
                continue

            entry_ep = a.get("entry_epoch")
            if bar_end_epoch is not None and entry_ep is not None and float(bar_end_epoch) <= float(entry_ep):
                continue

            # 1s alerts are owned by `update_on_1s_bar` so 1m bar high/low can never contaminate them
            if str(a.get("cadence", "1m") or "1m") == "1s":
                if bar_end_epoch is None or entry_ep is None:
                    continue
                elapsed_sec = max(0.0, float(bar_end_epoch) - float(entry_ep))
                new_bars = int(elapsed_sec // 60.0)
                if new_bars > int(a.get("bars_elapsed", 0)):
                    a["bars_elapsed"] = new_bars
                if elapsed_sec >= float(a["horizon_bars"]) * 60.0:
                    stop_dist = max(a["stop_atr"] * a["atr_14"], 0.25)
                    friction_r = self.slippage_pts / stop_dist
                    reward_r = (a["target_atr"] / a["stop_atr"]) if a["stop_atr"] > 0 else 0.0
                    mtm_r = (
                        (close_px - a["entry_px"]) / stop_dist
                        if a["side"] == "LONG"
                        else (a["entry_px"] - close_px) / stop_dist
                    )
                    a["status"] = "TIMEOUT"
                    a["exit_px"] = round_tick(close_px)
                    a["exit_time_et"] = time_str
                    a["net_r"] = round(mtm_r - friction_r, 3)
                    raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
                    a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
                    # Pass close_px only so 1m high/low never leak into runner BE/TP1
                    self._update_tp1_runner(
                        a, close_px, close_px, close_px, time_str,
                        sl_hit=False, tp_hit=False, is_timeout=True,
                        mtm_r=mtm_r, friction_r=friction_r, reward_r=reward_r,
                    )
                    self._handle_resolved(a)
                    updated.append(dict(a))
                elif new_bars > 0:
                    updated.append(dict(a))
                continue

            a["bars_elapsed"] += 1
            stop_dist = max(a["stop_atr"] * a["atr_14"], 0.25)
            friction_r = self.slippage_pts / stop_dist
            is_trail = (str(a.get("exit_mode", "fixed") or "fixed") != "fixed") or (a.get("tgt_px") is None)
            reward_r = (a["target_atr"] / a["stop_atr"]) if (not is_trail and a["stop_atr"] > 0) else 0.0

            trail_val_raw = None
            if is_trail and trail_levels:
                t_col = str(a.get("trail_col") or "ema9_2m")
                raw_t = trail_levels.get(t_col)
                if raw_t is not None and np.isfinite(raw_t):
                    trail_val_raw = float(raw_t)
                    a["trail_px"] = round_tick(trail_val_raw)

            if a["side"] == "LONG":
                sl_hit = low_px <= a["stop_px"]
                tp_hit = (False if is_trail else (high_px >= a["tgt_px"]))
                mtm_r = (close_px - a["entry_px"]) / stop_dist
            else:
                sl_hit = high_px >= a["stop_px"]
                tp_hit = (False if is_trail else (low_px <= a["tgt_px"]))
                mtm_r = (a["entry_px"] - close_px) / stop_dist

            trail_hit = False
            if is_trail and not sl_hit and trail_val_raw is not None:
                min_b = int(a.get("min_bars_before_trail", 3) or 3)
                if a["bars_elapsed"] >= min_b:
                    trail_hit = (close_px < trail_val_raw) if a["side"] == "LONG" else (close_px > trail_val_raw)

            self._update_excursion(a, high_px, low_px, stop_dist, sl_hit, tp_hit)

            resolved_now = False
            is_timeout = False
            # Conservative tie-break: same-bar SL + TP/trail touch counts as SL HIT
            if sl_hit:
                a["status"] = "SL HIT"
                a["exit_px"] = a["stop_px"]
                a["exit_time_et"] = time_str
                a["net_r"] = round(-1.0 - friction_r, 3)
                raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
                resolved_now = True
            elif tp_hit:
                a["status"] = "TP HIT"
                a["exit_px"] = a["tgt_px"]
                a["exit_time_et"] = time_str
                a["net_r"] = round(reward_r - friction_r, 3)
                raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
                resolved_now = True
            elif trail_hit:
                a["status"] = "TRAIL EXIT"
                a["exit_px"] = round_tick(close_px)
                a["exit_time_et"] = time_str
                a["net_r"] = round(mtm_r - friction_r, 3)
                raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
                resolved_now = True
            elif a["bars_elapsed"] >= a["horizon_bars"]:
                a["status"] = "TIMEOUT"
                a["exit_px"] = round_tick(close_px)
                a["exit_time_et"] = time_str
                a["net_r"] = round(mtm_r - friction_r, 3)
                raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
                resolved_now = True
                is_timeout = True
            else:
                # Still open: track live floating R and floating points (net of friction)
                a["net_r"] = round(mtm_r - friction_r, 3)
                raw_pts = (close_px - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - close_px)
                a["net_pts"] = round(raw_pts - self.slippage_pts, 2)

                # Advisory 3m early-invalidation check for Short Fresh Break
                if (
                    a.get("spec_key") == "short_fb_stop1.0"
                    and a["bars_elapsed"] == 3
                    and not a.get("early_cut_warn")
                ):
                    atr_ref = max(safe_float(a.get("atr_14", 0.0)), 0.25)
                    unr_atr = (a["entry_px"] - close_px) / atr_ref
                    if unr_atr <= -0.25:
                        a["early_cut_warn"] = True
                        a["early_cut_px"] = round_tick(close_px)

            self._update_tp1_runner(
                a, high_px, low_px, close_px, time_str,
                sl_hit=sl_hit, tp_hit=tp_hit, is_timeout=is_timeout,
                mtm_r=mtm_r, friction_r=friction_r, reward_r=reward_r,
            )

            if resolved_now:
                self._handle_resolved(a)

            updated.append(dict(a))
        return updated

    def close_remaining_eod(self, close_px: float, time_str: str) -> list[dict[str, Any]]:
        r"""Mark-to-market any alerts still OPEN when a historical replay finishes."""
        closed = []
        for a in self.alerts:
            if a["status"] != "OPEN":
                continue
            stop_dist = max(a["stop_atr"] * a["atr_14"], 0.25)
            friction_r = self.slippage_pts / stop_dist
            mtm_r = (
                (close_px - a["entry_px"]) / stop_dist
                if a["side"] == "LONG"
                else (a["entry_px"] - close_px) / stop_dist
            )
            self._update_excursion(a, close_px, close_px, stop_dist, sl_hit=False, tp_hit=False)
            a["status"] = "EOD"
            a["exit_px"] = round_tick(close_px)
            a["exit_time_et"] = time_str
            a["net_r"] = round(mtm_r - friction_r, 3)
            raw_pts = (a["exit_px"] - a["entry_px"]) if a["side"] == "LONG" else (a["entry_px"] - a["exit_px"])
            a["net_pts"] = round(raw_pts - self.slippage_pts, 2)
            if a.get("tp1_px") is None or not a.get("tp1_hit"):
                a["mgmt_net_r"] = a["net_r"]
                if a.get("tp1_px") is not None:
                    a["runner_status"] = "EOD"
                    a["runner_exit_px"] = a["exit_px"]
                    a["runner_exit_time_et"] = time_str
            elif a.get("runner_status") == "OPEN":
                a["runner_status"] = "EOD"
                a["runner_exit_px"] = a["exit_px"]
                a["runner_exit_time_et"] = time_str
                a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (mtm_r - friction_r), 3)
            self._handle_resolved(a)
            closed.append(dict(a))
        return closed

    def get_session_stats(self) -> dict[str, Any]:
        r"""Summarize outcomes for actionable (LIVE + CONDITIONAL, non-SHADOW) alerts."""
        actionable = [a for a in self.alerts if str(a.get("tier", "")).upper() != "SHADOW"]
        closed_act = [a for a in actionable if a["status"] != "OPEN"]
        return {
            "tp": sum(1 for a in actionable if a["status"] == "TP HIT"),
            "sl": sum(1 for a in actionable if a["status"] == "SL HIT"),
            "to": sum(1 for a in actionable if a["status"] in ("TIMEOUT", "EOD")),
            "open": sum(1 for a in actionable if a["status"] == "OPEN"),
            "live_net_r": round(sum(float(a["net_r"]) for a in closed_act), 2),
            "live_net_pts": round(sum(float(a.get("net_pts", 0.0)) for a in closed_act), 2),
            "mgmt_net_r": round(sum(float(a.get("mgmt_net_r", a["net_r"])) for a in closed_act), 2),
            "tp1_hits": sum(1 for a in actionable if a.get("tp1_hit")),
            "shadow_count": sum(1 for a in self.alerts if str(a.get("tier", "")).upper() == "SHADOW"),
            "total_alerts": len(self.alerts),
        }

    def _handle_resolved(self, a: dict[str, Any]) -> None:
        r"""Persist resolved LIVE_NT8 alerts to CSV and backfill feedback outcomes."""
        self._log_resolved(a)
        if a.get("mode") == "LIVE_NT8" and self.on_resolve_cb is not None:
            try:
                self.on_resolve_cb(a)
            except Exception as exc:
                print(f"[AlertTracker WARN] on_resolve_cb failed: {exc!r}")

    def _log_resolved(self, a: dict[str, Any]) -> None:
        if a.get("mode") != "LIVE_NT8":
            return
        cols = [
            "trading_day", "time_et", "spec_key", "specialist", "side", "tier",
            "grade", "pct_rank", "entry_px", "stop_px", "tgt_px", "status",
            "exit_px", "exit_time_et", "net_r", "net_pts", "mfe_pts", "mae_pts",
            "atr_14", "regime", "sizing_label", "sizing_qty", "actual_risk_usd",
        ]
        # Atomically migrate legacy CSV headers on first write without losing rows
        if ALERTS_CSV_PATH.exists():
            migrate_rows = None
            with ALERTS_CSV_PATH.open("r", newline="", encoding="utf-8") as rf:
                reader = csv.DictReader(rf)
                existing_hdr = list(reader.fieldnames or [])
                if existing_hdr and any(c not in existing_hdr for c in cols):
                    migrate_rows = list(reader)
            if migrate_rows is not None:
                tmp_path = ALERTS_CSV_PATH.with_suffix(".csv.tmp")
                with tmp_path.open("w", newline="", encoding="utf-8") as wf:
                    mw = csv.DictWriter(wf, fieldnames=cols)
                    mw.writeheader()
                    for r in migrate_rows:
                        mw.writerow({c: r.get(c, "") for c in cols})
                os.replace(tmp_path, ALERTS_CSV_PATH)

        write_hdr = not ALERTS_CSV_PATH.exists()
        sz = a.get("sizing_info") or {}
        row = {c: ("" if a.get(c) is None else a.get(c, "")) for c in cols}
        row["sizing_label"] = a.get("sizing_label", sz.get("label", ""))
        row["sizing_qty"] = sz.get("qty", "")
        row["actual_risk_usd"] = sz.get("actual_risk_usd", "")
        with ALERTS_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if write_hdr:
                w.writeheader()
            w.writerow(row)


def _compute_live_1m_snapshot(
    snaps: dict[str, list[dict[str, Any]]],
    engine_1s: Live1sSpecialistEngine | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    r"""
    Thread-safe worker function run via `asyncio.to_thread()` off the event loop.
    Computes the 1-minute feature row once and reuses the NQ base-indicator
    DataFrame to build the 1-second engine's prior-1m context snapshot.
    """
    row_df, nq_base = build_feature_row_from_snapshots(
        snaps["NQ"], snaps["ES"], snaps["YM"], return_nq_df=True
    )
    ctx_1s = None
    if row_df is not None and engine_1s is not None:
        ctx_1s = engine_1s.compute_1m_context_snapshot(
            snaps["NQ"], row_df, nq_base_df=nq_base
        )
    return row_df, ctx_1s


class LiveBarSyncCoordinator:
    r"""
    Non-blocking async micro-barrier + serialized off-loop feature worker.

    - Eliminates the 1-bar ES/YM lag when NQ's 1-minute bar arrives milliseconds
      ahead of ES and YM on `/ws/nt8` (0 ms immediate path, up to `max_wait_sec`
      micro-wait, automatic thin-tape fallback).
    - Snapshots the 3 rolling bar buffers on the event loop and offloads the
      heavy 9,000-row pandas/numpy feature rebuild + 1s context prep onto a
      single FIFO background worker (`asyncio.to_thread`), so `/ws/nt8` returns
      immediately to `ws.receive_text()` and 1-second bars never queue behind
      minute-boundary rebuilds.
    """

    def __init__(
        self,
        live_engine: LiveFeatureEngine,
        on_flush_cb: Callable[[pd.DataFrame, dict[str, Any]], Awaitable[None]],
        max_wait_sec: float = ES_YM_SYNC_WAIT_SEC,
        engine_1s: Live1sSpecialistEngine | None = None,
        offload_to_thread: bool = True,
    ):
        self.live_engine = live_engine
        self.on_flush_cb = on_flush_cb
        self.max_wait_sec = float(max_wait_sec)
        self.engine_1s = engine_1s
        self.offload_to_thread = bool(offload_to_thread)
        self._pending: dict[str, Any] | None = None
        self._work_queue: asyncio.Queue[tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]] | None = None
        self._worker_task: asyncio.Task | None = None

    def _ensure_worker(self) -> None:
        if self._work_queue is None:
            self._work_queue = asyncio.Queue()
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def _worker_loop(self) -> None:
        assert self._work_queue is not None
        while True:
            snaps, sync_meta = await self._work_queue.get()
            try:
                t0 = time.perf_counter()
                row_df, ctx_1s = await asyncio.to_thread(
                    _compute_live_1m_snapshot, snaps, self.engine_1s
                )
                sync_meta["compute_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                if row_df is not None:
                    if self.engine_1s is not None and ctx_1s is not None:
                        self.engine_1s.apply_1m_context(ctx_1s)
                    await self.on_flush_cb(row_df, sync_meta)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[LiveBarSync ERROR] {exc!r}")
            finally:
                self._work_queue.task_done()

    async def _dispatch_flush(self, sync_meta: dict[str, Any]) -> None:
        snaps = self.live_engine.snapshot_buffers()
        if not self.offload_to_thread:
            t0 = time.perf_counter()
            row_df, ctx_1s = _compute_live_1m_snapshot(snaps, self.engine_1s)
            sync_meta["compute_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            if row_df is not None:
                if self.engine_1s is not None and ctx_1s is not None:
                    self.engine_1s.apply_1m_context(ctx_1s)
                await self.on_flush_cb(row_df, sync_meta)
            return

        self._ensure_worker()
        assert self._work_queue is not None
        self._work_queue.put_nowait((snaps, sync_meta))

    async def on_live_bar(self, bar: dict[str, Any]) -> None:
        sym_in = str(bar.get("symbol", "")).upper()
        # Preserve strict chronological order if a newer NQ bar arrives before prior flush
        if sym_in == "NQ" and self._pending is not None:
            await self._flush_pending(reason="next_nq_arrived")

        res = self.live_engine.append_live_bar(bar)
        if res is None:
            return
        sym, ts_et = res

        if sym == "NQ":
            if not self.live_engine.is_ready():
                return
            if self.live_engine.has_symbol_bar_at("ES", ts_et) and self.live_engine.has_symbol_bar_at("YM", ts_et):
                await self._dispatch_flush(
                    {"sync_wait_ms": 0.0, "es_aligned": True, "ym_aligned": True, "reason": "immediate"}
                )
                return
            arrived = time.monotonic()
            task = asyncio.create_task(self._timeout_flush(ts_et))
            self._pending = {"ts_et": ts_et, "arrived_mono": arrived, "task": task}
        elif self._pending is not None:
            target_ts = self._pending["ts_et"]
            if self.live_engine.has_symbol_bar_at("ES", target_ts) and self.live_engine.has_symbol_bar_at("YM", target_ts):
                await self._flush_pending(reason="aligned")

    async def _timeout_flush(self, target_ts: pd.Timestamp) -> None:
        try:
            await asyncio.sleep(self.max_wait_sec)
        except asyncio.CancelledError:
            return
        if self._pending is not None and self._pending["ts_et"] == target_ts:
            await self._flush_pending(reason="timeout")

    async def _flush_pending(self, reason: str) -> None:
        pend = self._pending
        if pend is None:
            return
        self._pending = None
        task = pend.get("task")
        cur_task = asyncio.current_task()
        if task is not None and task is not cur_task and not task.done():
            task.cancel()

        target_ts = pend["ts_et"]
        wait_ms = round((time.monotonic() - pend["arrived_mono"]) * 1000.0, 1)
        sync_meta = {
            "sync_wait_ms": wait_ms,
            "es_aligned": self.live_engine.has_symbol_bar_at("ES", target_ts),
            "ym_aligned": self.live_engine.has_symbol_bar_at("YM", target_ts),
            "reason": reason,
        }
        await self._dispatch_flush(sync_meta)

    async def drain(self) -> None:
        r"""Wait until all queued background 1m feature builds have completed."""
        if self._work_queue is not None:
            await self._work_queue.join()

    def cancel(self) -> None:
        pend = self._pending
        self._pending = None
        if pend is not None:
            task = pend.get("task")
            if task is not None and not task.done():
                task.cancel()
        worker = self._worker_task
        self._worker_task = None
        if worker is not None and not worker.done():
            worker.cancel()


class CopilotState:
    r"""Holds loaded model bundle, alert tracker, UI sockets, and replay task state."""

    def __init__(self):
        self.bundle: dict[str, Any] = joblib.load(BUNDLE_PATH)
        slip = float(self.bundle["config"].get("slippage_pts", 0.50))
        self.feedback = FeedbackStore(FEEDBACK_LOG_PATH)
        self.tracker = AlertTracker(
            slippage_pts=slip,
            on_resolve_cb=lambda a: self.feedback.update_episode_outcome(
                trading_day=str(a.get("trading_day", "") or ""),
                time_et=str(a.get("time_et", "") or ""),
                spec_key=str(a.get("spec_key", "") or ""),
                alert_id=a.get("id"),
                outcome=str(a.get("status", "UNKNOWN") or "UNKNOWN"),
                net_r=safe_float(a.get("net_r", 0.0)),
                net_pts=safe_float(a.get("net_pts", 0.0)),
            ),
        )
        self.risk_config: dict[str, Any] = load_risk_config(RISK_CONFIG_PATH)
        self.ui_clients: set[WebSocket] = set()
        self.replay_df: pd.DataFrame | None = None
        self.replay_days: list[str] = []
        self.replay_task: asyncio.Task | None = None
        self.replay_running: bool = False
        self.nt8_connected: bool = False
        self.live_engine = LiveFeatureEngine()
        self.engine_1s = Live1sSpecialistEngine(self.bundle, DATA_DIR / "NQ_1min_features.parquet")
        self.tape = LiveTapeRecorder(LIVE_TAPE_DIR)
        self.last_live_payload: dict[str, Any] | None = None
        self.last_bar_payload: dict[str, Any] | None = None
        self.news = NewsCalendarManager(DATA_DIR / "ff_calendar_cache.json")
        self.news_wire = BreakingNewsWire(
            DATA_DIR / "breaking_news_log.jsonl",
            broadcast_cb=self.broadcast,
            pause_seconds=120,
        )
        self.feature_history: deque[dict[str, Any]] = deque(maxlen=360)
        self.voice = VoiceJournalManager(
            journal_dir=JOURNAL_DIR,
            get_nq_bars=lambda: list(self.live_engine.buffers["NQ"]),
            get_feature_history=lambda: list(self.feature_history),
            broadcast_cb=self.broadcast,
        )

    async def broadcast(self, payload: dict[str, Any]) -> None:
        r"""Push a JSON message to all connected browser dashboards."""
        if not self.ui_clients:
            return
        msg = json.dumps(payload)
        dead = []
        for ws in list(self.ui_clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ui_clients.discard(ws)


state = CopilotState()


@app.on_event("startup")
async def on_startup():
    state.voice.attach_event_loop(asyncio.get_running_loop())
    asyncio.create_task(state.news_wire.run_loop())


def get_window_status(ts_et: pd.Timestamp) -> tuple[bool, str]:
    r"""Active trading window: continuous 06:00-16:00 ET (Pre-Market + full RTH)."""
    mod = ts_et.hour * 60 + ts_et.minute
    if 6 * 60 <= mod < 9 * 60 + 30:
        return True, "06:00-09:29 PRE-MARKET"
    if 9 * 60 + 30 <= mod <= 16 * 60:
        return True, "09:30-16:00 RTH"
    return False, "OFF-WINDOW"


def build_alert_rationale(key: str, spec: dict[str, Any], row: pd.Series, X_spec: pd.DataFrame) -> dict[str, Any]:
    r"""
    Build a human-readable trigger explanation plus exact per-feature linear
    contributions (`scaled_x * coef`) showing why the specialist scored high.
    """
    if key == "short_fb_stop1.0":
        bars = int(safe_float(row.get("bars_in_bear_stack", 1), 1))
        fresh = int(safe_float(row.get("fresh_bear_5m_break", 0), 0))
        fresh_txt = " + fresh 5m EMA9 break" if fresh else ""
        trigger_text = f"MTF bear EMA stack (bar #{bars}){fresh_txt}; 5m align {int(safe_float(row.get('idx_align_5m', 0)))}"
    elif key == "long_mr_stop1.5":
        vz = safe_float(row.get("vwap_z", 0.0))
        room = safe_float(row.get("dist_to_vwap_atr", 0.0))
        div = " + 1s delta absorption" if int(safe_float(row.get("delta_div_long", 0))) else ""
        trigger_text = f"VWAP {vz:+.2f}σ flush rejection (room {room:.1f} ATR){div}"
    elif key == "long_pivot_retest_60m":
        piv = round_tick(safe_float(row.get("pivot_hi_25", 0.0)))
        e9_2m = round_tick(safe_float(row.get("ema9_2m", 0.0)))
        vstd = safe_float(row.get("vwap_std", 0.0))
        trigger_text = f"Bull-stack pivot break & retest-hold > {piv:.2f} | Trail 2m EMA9 ({e9_2m:.2f}) | VWAP σ {vstd:.0f}p"
    elif key == "short_mr_v2_2sig":
        vz = safe_float(row.get("vwap_z", 0.0))
        vstd = safe_float(row.get("vwap_std", 0.0))
        room = safe_float(row.get("dist_to_vwap_atr", 0.0))
        pup = safe_float(row.get("prob_trend_up", 0.0)) * 100.0
        trigger_text = f"VWAP {vz:+.2f}σ failed pop (close < 1m EMA9, room {room:.1f} ATR, σ {vstd:.0f}p, P(Up) {pup:.0f}%)"
    else:
        vz = safe_float(row.get("vwap_z", 0.0))
        room = safe_float(row.get("dist_to_vwap_atr", 0.0))
        div = " + 1s delta absorption" if int(safe_float(row.get("delta_div_short", 0))) else ""
        trigger_text = f"VWAP {vz:+.2f}σ pop rejection (room {room:.1f} ATR){div}"

    drivers = []
    cautions = []

    model = spec["model"]
    feats = spec["features"]
    try:
        if hasattr(model, "named_steps"):
            est = model.named_steps.get("clf") or model.named_steps.get("reg")
            if est is not None and hasattr(est, "coef_"):
                z = X_spec.copy()
                if "imp" in model.named_steps:
                    z = model.named_steps["imp"].transform(z)
                if "sc" in model.named_steps:
                    z = model.named_steps["sc"].transform(z)
                z_vec = np.asarray(z, dtype=float).ravel()
                coef_vec = np.asarray(est.coef_, dtype=float).ravel()
                contribs = z_vec * coef_vec

                raw_vals = X_spec.iloc[0].values
                order_pos = np.argsort(contribs)[::-1]
                order_neg = np.argsort(contribs)

                for idx in order_pos[:3]:
                    if contribs[idx] > 1e-4:
                        drivers.append({
                            "label": format_feature_label(feats[idx]),
                            "val": round(safe_float(raw_vals[idx]), 2),
                            "impact": round(float(contribs[idx]), 3),
                        })

                for idx in order_neg[:2]:
                    if contribs[idx] < -1e-4:
                        cautions.append({
                            "label": format_feature_label(feats[idx]),
                            "val": round(safe_float(raw_vals[idx]), 2),
                            "impact": round(float(contribs[idx]), 3),
                        })
    except Exception:
        pass

    return {
        "trigger_text": trigger_text,
        "drivers": drivers,
        "cautions": cautions,
    }


def score_row(
    row_df: pd.DataFrame,
    mode: str = "REPLAY",
    sync_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    r"""
    1. Advance any OPEN alerts against this bar's High/Low/Close.
    2. Run Regime Engine v2 + all 3 Specialists on the current bar.
    3. Register any newly triggered alerts and return the full dashboard payload.
    """
    row = row_df.iloc[0]
    bundle = state.bundle
    ts_et = pd.Timestamp(row["bar_end_et"])
    time_hms = ts_et.strftime("%H:%M:%S")
    cur_tday = str(row.get("trading_day", "") or "")
    in_window, window_label = get_window_status(ts_et)

    # Reset tracker automatically when rolling over to a new trading day in LIVE mode
    session_reset = False
    if mode == "LIVE_NT8" and cur_tday:
        session_reset = state.tracker.prune_to_trading_day(cur_tday)

    close_px = safe_float(row["close"])
    high_px = safe_float(row.get("high", close_px), close_px)
    low_px = safe_float(row.get("low", close_px), close_px)
    atr_14 = safe_float(row["atr_14"])
    vwap = safe_float(row["vwap"])
    vwap_z = safe_float(row["vwap_z"])
    ref_size = compute_position_size(atr_14, "LIVE", state.risk_config)
    sizing_mode = ref_size["label"]

    # Step 1: Resolve/update previously opened alerts on this new bar
    trail_levels = {"ema9_2m": safe_float(row.get("ema9_2m", np.nan), np.nan)}
    alert_updates = state.tracker.update_on_bar(
        high_px, low_px, close_px, time_hms,
        trail_levels=trail_levels,
        bar_end_epoch=float(ts_et.timestamp()),
    )

    # Step 2: Regime Engine v2 inference
    reg_cfg = bundle["regime"]
    reg_X = row_df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan)
    reg_probs = reg_cfg["model"].predict_proba(reg_X)[0]
    p_chop, p_up, p_down = float(reg_probs[0]), float(reg_probs[1]), float(reg_probs[2])

    row_df = row_df.copy()
    row_df["prob_chop"] = p_chop
    row_df["prob_trend_up"] = p_up
    row_df["prob_trend_down"] = p_down

    reg_labels = ["CHOP", "TREND UP", "TREND DOWN"]
    dominant_regime = reg_labels[int(np.argmax(reg_probs))]

    if mode == "LIVE_NT8":
        snap = {
            f: (safe_float(row_df.iloc[0].get(f, np.nan), np.nan))
            for f in bundle["required_features"]
        }
        snap = {k: (v if np.isfinite(v) else None) for k, v in snap.items()}
        state.feature_history.append({"bar_end_et": ts_et, "features": snap})
        state.tape.record_1m_features(
            ts_et,
            snap,
            {
                "dominant": dominant_regime,
                "p_chop": round(p_chop * 100, 1),
                "p_trend_up": round(p_up * 100, 1),
                "p_trend_down": round(p_down * 100, 1),
            },
            sync_meta=sync_meta,
        )

    # Step 3: Score all 3 verified Specialists & register new alerts
    spec_results = {}
    new_alerts = []

    in_news_blackout, active_news = (
        state.news.is_in_blackout(ts_et) if mode == "LIVE_NT8" else (False, None)
    )

    in_wire_pause, wire_pause_info = (
        state.news_wire.is_paused() if mode == "LIVE_NT8" else (False, None)
    )
    in_news_blackout = in_news_blackout or in_wire_pause
    intraday_levels = extract_levels_from_row(row)
    pre_open_scalp = is_pre_open_scalp(ts_et)

    for key, spec in bundle["specialists"].items():
        meta = SPECIALIST_META[key]
        triggered = bool(row.get(meta["trigger_col"], False))

        X_spec = row_df[spec["features"]].replace([np.inf, -np.inf], np.nan)
        if spec.get("task") == "rule":
            raw_score = safe_float(row_df.iloc[0].get(spec.get("score_feature", "vwap_z"), 0.0))
        else:
            raw_score = float(score_model(spec["model"], X_spec, spec["task"])[0])
        pct_rank = float(np.interp(raw_score, spec["oof_quantiles"], spec["pct_grid"]))

        is_bear_1m2m = (
            bool(safe_float(row.get("bear_stack", 0.0)))
            or (
                safe_float(row.get("ema_spread_1m", 0.0)) < 0.0
                and safe_float(row.get("ema_spread_2m", 0.0)) < 0.0
                and safe_float(row.get("dist_ema9_5m", 0.0)) < 0.0
            )
        )
        hard_veto = (
            ((key == "long_mr_stop1.5") and is_bear_1m2m)
            or ((key == "short_mr_stop1.5") and (p_up >= 0.75))
            or ((key == "short_mr_v2_2sig") and (p_up >= float(spec.get("max_prob_trend_up", 0.65))))
        )
        in_cooldown = (
            spec.get("task") == "rule"
            and state.tracker.is_in_cooldown(key, cur_tday, ts_et, int(spec.get("cooldown_bars", 0) or 0))
        )

        is_a_plus = (
            triggered
            and in_window
            and (not in_news_blackout)
            and (not hard_veto)
            and (not in_cooldown)
            and (raw_score >= spec["thr_a_plus"])
        )
        if key == "long_mr_stop1.5" or bool(spec.get("enforce_a_plus_only", False)):
            # Enforce A+ only (>= p85)
            is_alert = is_a_plus
        else:
            is_alert = (
                triggered
                and in_window
                and (not in_news_blackout)
                and (not hard_veto)
                and (not in_cooldown)
                and (raw_score >= spec["thr_alert"])
            )

        exit_mode = str(spec.get("exit_mode", "fixed") or "fixed")
        is_trail_exit = exit_mode != "fixed"
        trail_col = spec.get("trail_col")
        min_bars_before_trail = int(spec.get("min_bars_before_trail", 3) or 3)
        trail_val = safe_float(row.get(trail_col or "ema9_2m", np.nan), np.nan) if is_trail_exit else np.nan
        trail_px = round_tick(trail_val) if (is_trail_exit and np.isfinite(trail_val)) else None

        stop_dist = spec["stop_atr"] * atr_14
        tgt_dist = spec["target_atr"] * atr_14
        entry_px = round_tick(close_px)
        if meta["side"] == "LONG":
            stop_px = round_tick(close_px - stop_dist)
            tgt_px = None if is_trail_exit else round_tick(close_px + tgt_dist)
            tp1_px = None
        else:
            stop_px = round_tick(close_px + stop_dist)
            tgt_px = None if is_trail_exit else round_tick(close_px - tgt_dist)
            tp1_px = round_tick(close_px - stop_dist) if key in TP1_TREND_SHORT_SPECS else None

        size_info = compute_position_size(abs(entry_px - stop_px), meta["tier"], state.risk_config)

        spec_results[key] = {
            "key": key,
            "title": meta["title"],
            "side": meta["side"],
            "tier": meta["tier"],
            "note": meta["note"],
            "triggered": triggered,
            "is_alert": is_alert,
            "is_a_plus": is_a_plus,
            "raw_score": round(raw_score, 4),
            "pct_rank": round(pct_rank, 1),
            "thr_alert": round(spec["thr_alert"], 4),
            "thr_a_plus": round(spec["thr_a_plus"], 4),
            "stop_atr": spec["stop_atr"],
            "target_atr": spec["target_atr"],
            "exit_mode": exit_mode,
            "trail_col": trail_col,
            "trail_px": trail_px,
            "entry_px": entry_px,
            "stop_px": stop_px,
            "tp1_px": tp1_px,
            "tgt_px": tgt_px,
            "sizing": size_info["label"],
            "sizing_label": size_info["label"],
            "sizing_info": size_info,
        }

        if is_alert:
            feat_snap = {
                f: safe_float(row_df.iloc[0].get(f, np.nan), np.nan)
                for f in bundle["required_features"]
            }
            feat_snap = {k: (v if np.isfinite(v) else None) for k, v in feat_snap.items()}
            veto_match = state.feedback.find_veto_match(key, spec, X_spec)
            magnet_tgt = (
                tgt_px
                if tgt_px is not None
                else round_tick(entry_px + (2.5 * atr_14 if meta["side"] == "LONG" else -2.5 * atr_14))
            )
            magnet_warning, magnet_text = find_blocking_magnets(
                meta["side"], entry_px, magnet_tgt, atr_14, intraday_levels
            )

            rec = state.tracker.register(
                {
                    "mode": mode,
                    "cadence": "1m",
                    "entry_epoch": float(ts_et.timestamp()),
                    "spec_key": key,
                    "time_et": time_hms,
                    "trading_day": cur_tday,
                    "specialist": meta["title"],
                    "side": meta["side"],
                    "tier": meta["tier"],
                    "grade": "A+" if is_a_plus else "ALERT",
                    "pct_rank": round(pct_rank, 1),
                    "sizing": size_info["label"],
                    "sizing_label": size_info["label"],
                    "sizing_info": size_info,
                    "entry_px": entry_px,
                    "stop_px": stop_px,
                    "tp1_px": tp1_px,
                    "tgt_px": tgt_px,
                    "exit_mode": exit_mode,
                    "trail_col": trail_col,
                    "min_bars_before_trail": min_bars_before_trail,
                    "trail_px": trail_px,
                    "stop_atr": spec["stop_atr"],
                    "target_atr": spec["target_atr"],
                    "horizon_bars": int(spec.get("horizon_bars", 15)),
                    "atr_14": round(atr_14, 2),
                    "regime": dominant_regime,
                    "pre_open_scalp": pre_open_scalp,
                    "magnet_warning": magnet_warning,
                    "magnet_text": magnet_text,
                    "rationale": build_alert_rationale(key, spec, row, X_spec),
                    "veto_match": veto_match,
                },
                feature_snapshot=feat_snap,
            )
            state.tracker.mark_fired(key, cur_tday, ts_et)
            new_alerts.append(rec)

    spec_results.update(
        state.engine_1s.get_status_dicts(close_px, atr_fallback=atr_14, risk_cfg=state.risk_config)
    )

    payload = {
        "type": "bar_update",
        "mode": mode,
        "trading_day": cur_tday,
        "session_reset": session_reset,
        "time_et": ts_et.strftime("%Y-%m-%d %H:%M:%S ET"),
        "hhmm": ts_et.strftime("%H:%M"),
        "in_window": in_window,
        "window_label": window_label,
        "market": {
            "close": round_tick(close_px),
            "atr_14": round(atr_14, 2),
            "sizing_mode": sizing_mode,
            "ref_sizing_label": ref_size["label"],
            "ref_sizing_info": ref_size,
            "vwap": round_tick(vwap),
            "vwap_z": round(vwap_z, 2),
            "ema9_5m": round_tick(safe_float(row.get("ema9_5m", close_px))),
            "nq_dlt_15s": round(safe_float(row.get("nq_b_dlt_ratio_15s", 0.0)), 3),
            "es_dlt_15m": round(safe_float(row.get("es_m_delta_ratio_15m", 0.0)), 3),
            "idx_align_5m": int(safe_float(row.get("idx_align_5m", 0))),
            "magnets": compute_level_distances(close_px, atr_14, intraday_levels),
        },
        "regime": {
            "dominant": dominant_regime,
            "p_chop": round(p_chop * 100, 1),
            "p_trend_up": round(p_up * 100, 1),
            "p_trend_down": round(p_down * 100, 1),
        },
        "specialists": spec_results,
        "alerts": new_alerts,
        "alert_updates": alert_updates,
        "session_stats": state.tracker.get_session_stats(),
    }
    state.last_bar_payload = payload
    return payload


def ensure_replay_data_loaded() -> list[str]:
    r"""Load and cache the full feature-engineered Parquet dataset on first replay request."""
    if state.replay_df is not None:
        return state.replay_days

    print("[Replay] Loading historical 1m + 1s Parquet features into memory...")
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df = add_fresh_break_triggers(df)
    df, _ = add_mr_features_and_triggers(df)
    df = add_intraday_level_columns(df)
    df = add_pivot_retest_features_and_triggers(df)
    df = add_short_mr_v2_trigger(df)

    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df = df[(mod >= 5 * 60 + 55) & (mod <= 16 * 60 + 20)].reset_index(drop=True)

    state.replay_df = df
    days = sorted(df["trading_day"].unique())
    state.replay_days = list(reversed(days[-66:]))
    print(f"[Replay] Ready: {len(df):,} session bars across {len(days)} days.")
    return state.replay_days


async def run_replay_loop(trading_day: str, speed_bps: float) -> None:
    r"""Stream a single historical trading day bar-by-bar to connected browser dashboards."""
    state.replay_running = True
    state.tracker.reset()
    try:
        day_df = state.replay_df[state.replay_df["trading_day"] == trading_day].reset_index(drop=True)
        await state.broadcast({
            "type": "status",
            "message": f"Replaying {trading_day} ({len(day_df)} bars at {speed_bps} bars/sec)...",
            "replay_running": True,
        })

        delay = max(0.02, 1.0 / max(speed_bps, 0.25))
        for i in range(len(day_df)):
            if not state.replay_running:
                break
            payload = score_row(day_df.iloc[[i]], mode="REPLAY")
            await state.broadcast(payload)
            await asyncio.sleep(delay)

        if len(day_df) > 0:
            last_row = day_df.iloc[-1]
            eod_closed = state.tracker.close_remaining_eod(
                safe_float(last_row["close"]),
                pd.Timestamp(last_row["bar_end_et"]).strftime("%H:%M:%S"),
            )
            if eod_closed:
                await state.broadcast({
                    "type": "alert_updates_only",
                    "alert_updates": eod_closed,
                    "session_stats": state.tracker.get_session_stats(),
                })

        await state.broadcast({
            "type": "status",
            "message": f"Replay finished for {trading_day}.",
            "replay_running": False,
        })
    except asyncio.CancelledError:
        pass
    finally:
        state.replay_running = False


class RiskConfigRequest(BaseModel):
    risk_usd: float | None = None
    instrument_mode: str | None = None
    include_slippage_pts: float | None = None
    max_mnq: int | None = None
    max_nq: int | None = None
    auto_mini_efficiency: float | None = None
    tier_multipliers: dict[str, float] | None = None


def _recompute_live_sizing_payload() -> dict[str, Any]:
    r"""Recompute topbar 1-ATR reference size & live specialist card sizing (leaving fired alerts frozen)."""
    ref_size = None
    ref_label = None
    updated_specs = None
    last_p = state.last_bar_payload or state.last_live_payload
    if last_p is not None:
        mkt = last_p.get("market") or {}
        atr = safe_float(mkt.get("atr_14", 0.0))
        if atr > 0:
            ref_size = compute_position_size(atr, "LIVE", state.risk_config)
            ref_label = ref_size["label"]
            mkt["sizing_mode"] = ref_label
            mkt["ref_sizing_label"] = ref_label
            mkt["ref_sizing_info"] = ref_size
        specs = last_p.get("specialists") or {}
        if specs:
            updated_specs = {}
            for k, s in specs.items():
                s_copy = dict(s)
                entry_px = safe_float(s_copy.get("entry_px", 0.0))
                stop_px = safe_float(s_copy.get("stop_px", 0.0))
                stop_pts = abs(entry_px - stop_px) if (entry_px > 0 and stop_px > 0) else (safe_float(s_copy.get("stop_atr", 1.0)) * atr)
                sz = compute_position_size(stop_pts, s_copy.get("tier", "LIVE"), state.risk_config)
                s_copy["sizing"] = sz["label"]
                s_copy["sizing_label"] = sz["label"]
                s_copy["sizing_info"] = sz
                updated_specs[k] = s_copy
            last_p["specialists"] = updated_specs
    return {
        "atr_14": safe_float(((last_p or {}).get("market") or {}).get("atr_14", 0.0)) or None,
        "ref_sizing_info": ref_size,
        "ref_sizing_label": ref_label,
        "specialists": updated_specs,
    }


@app.get("/api/risk_config")
async def get_risk_config():
    r"""Return current fixed-dollar risk & contract sizing configuration."""
    return JSONResponse({"risk_config": state.risk_config})


@app.post("/api/risk_config")
async def update_risk_config(req: RiskConfigRequest):
    r"""Validate, persist, and broadcast updated fixed-dollar risk & contract sizing config."""
    merged = dict(state.risk_config)
    patch = req.model_dump(exclude_none=True)
    if "tier_multipliers" in patch:
        tm = dict(merged.get("tier_multipliers") or {})
        tm.update(patch.pop("tier_multipliers"))
        merged["tier_multipliers"] = tm
    merged.update(patch)
    try:
        saved = save_risk_config(RISK_CONFIG_PATH, merged)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    state.risk_config = saved
    live_recomp = _recompute_live_sizing_payload()
    await state.broadcast({
        "type": "risk_config_update",
        "risk_config": saved,
        **live_recomp,
    })
    return JSONResponse({"status": "saved", "risk_config": saved, **live_recomp})


@app.get("/api/news")
async def get_news_schedule():
    r"""Return cached weekly USD ForexFactory events for the browser countdown."""
    data = await asyncio.to_thread(state.news.get_schedule_payload)
    return JSONResponse(data)


class PauseToggleRequest(BaseModel):
    enabled: bool | None = None
    clear_now: bool = False


@app.get("/api/news_wire")
async def get_news_wire():
    r"""Return recent breaking headlines and CRITICAL auto-pause state."""
    return JSONResponse(state.news_wire.get_payload())


@app.post("/api/news_wire/pause")
async def update_news_wire_pause(req: PauseToggleRequest):
    r"""Toggle 2-min CRITICAL auto-pause on/off or immediately resume from an active pause."""
    if req.clear_now:
        pause_st = state.news_wire.clear_active_pause()
    elif req.enabled is not None:
        pause_st = state.news_wire.set_auto_pause(req.enabled)
    else:
        pause_st = state.news_wire.set_auto_pause(not state.news_wire.auto_pause_enabled)
    await state.broadcast({"type": "news_wire_pause", "pause": pause_st})
    return JSONResponse({"pause": pause_st})


class EpisodePatch(BaseModel):
    transcript: str | None = None
    tags: list[str] | None = None
    notes: str | None = None


@app.get("/journal", response_class=HTMLResponse)
async def serve_journal():
    r"""Serve the separate EOD Voice & Trade Journal tab."""
    return HTMLResponse(JOURNAL_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/analytics", response_class=HTMLResponse)
async def serve_analytics():
    r"""Serve the read-only Live Calibration & Feedback Analytics dashboard."""
    return HTMLResponse(ANALYTICS_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/analytics")
async def get_analytics(days: int | None = None, tier: str | None = None):
    r"""Read-only live calibration scorecard, feedback audit, and equity curves."""
    payload = await asyncio.to_thread(
        compute_analytics,
        ALERTS_CSV_PATH,
        FEEDBACK_LOG_PATH,
        days=days,
        tier=tier,
        bundle=state.bundle,
    )
    return JSONResponse(payload)


@app.post("/api/voice/toggle")
async def toggle_voice_recording():
    r"""Toggle voice note recording from the dashboard button."""
    res = await asyncio.to_thread(state.voice.toggle_recording)
    return JSONResponse(res)


@app.get("/api/voice/status")
async def get_voice_status():
    return JSONResponse({
        "recording": state.voice.recording,
        "device": state.voice.model_device,
        "message": state.voice.last_status_msg,
    })


@app.get("/api/journal/days")
async def get_journal_days():
    return JSONResponse({"days": state.voice.list_days(), "available_tags": SETUP_AND_TRADE_TAGS})


@app.get("/api/journal/{day}")
async def get_journal_day(day: str):
    eps = state.voice.load_day_episodes(day)
    slim = [{k: v for k, v in e.items() if k != "features"} for e in reversed(eps)]
    return JSONResponse({"day": day, "episodes": slim})


@app.patch("/api/journal/{day}/{ep_id}")
async def patch_journal_episode(day: str, ep_id: str, req: EpisodePatch):
    updated = state.voice.update_episode(day, ep_id, req.transcript, req.tags, req.notes)
    if updated is None:
        return JSONResponse({"error": "Episode not found"}, status_code=404)
    return JSONResponse({"status": "saved", "id": ep_id})


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    r"""Serve the single-file browser dashboard UI."""
    return HTMLResponse(DASHBOARD_PATH.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    r"""Serve the tight-cropped favicon, falling back to the main PNG logo."""
    ico = STATIC_DIR / "favicon.ico"
    if ico.exists():
        return FileResponse(ico, media_type="image/x-icon")
    return FileResponse(STATIC_DIR / "feruza_logo.png", media_type="image/png")


@app.get("/api/replay/days")
async def get_replay_days():
    r"""Load replay cache (if needed) and return available Lockbox trading days."""
    days = await asyncio.to_thread(ensure_replay_data_loaded)
    return JSONResponse({"days": days})


@app.post("/api/replay/start")
async def start_replay(day: str, speed: float = 5.0):
    r"""Start (or restart) historical bar-by-bar replay for the selected trading day."""
    await asyncio.to_thread(ensure_replay_data_loaded)
    if state.replay_task and not state.replay_task.done():
        state.replay_running = False
        state.replay_task.cancel()
        await asyncio.sleep(0.05)

    state.replay_task = asyncio.create_task(run_replay_loop(day, speed))
    return JSONResponse({"status": "started", "day": day, "speed": speed})


@app.post("/api/replay/stop")
async def stop_replay():
    r"""Stop any active historical replay."""
    state.replay_running = False
    if state.replay_task and not state.replay_task.done():
        state.replay_task.cancel()
    await state.broadcast({"type": "status", "message": "Replay stopped.", "replay_running": False})
    return JSONResponse({"status": "stopped"})


@app.post("/api/alert/{alert_id}/feedback")
@app.put("/api/alert/{alert_id}/feedback")
async def submit_alert_feedback(alert_id: int, req: FeedbackRequest):
    r"""Save or update user VETO/APPROVE feedback and freeze the alert's feature vector."""
    vote = req.vote.strip().upper()
    if vote not in ("VETO", "APPROVE"):
        return JSONResponse({"error": "Vote must be VETO or APPROVE"}, status_code=400)

    tag = req.tag.strip()
    if not tag:
        return JSONResponse({"error": "Reason tag is required"}, status_code=400)

    target = next((a for a in state.tracker.alerts if a["id"] == alert_id), None)
    if target is None:
        return JSONResponse({"error": "Alert not found"}, status_code=404)

    fb = {
        "vote": vote,
        "tag": tag,
        "note": req.note.strip(),
    }
    target["feedback"] = fb

    episode = {
        "alert_id": alert_id,
        "trading_day": target.get("trading_day", ""),
        "time_et": target.get("time_et", ""),
        "spec_key": target.get("spec_key", ""),
        "specialist": target.get("specialist", ""),
        "side": target.get("side", ""),
        "pct_rank": target.get("pct_rank", 0.0),
        "outcome": target.get("status", "OPEN"),
        "net_r": target.get("net_r", 0.0),
        "net_pts": target.get("net_pts", 0.0),
        **fb,
        "features": state.tracker.snapshots.get(alert_id, {}),
    }
    updated = state.feedback.save_episode(episode)
    await state.broadcast({
        "type": "alert_feedback_updated",
        "alert_id": alert_id,
        "feedback": fb,
    })
    return JSONResponse({
        "status": "updated" if updated else "saved",
        "alert_id": alert_id,
        "feedback": fb,
    })


@app.websocket("/ws/ui")
async def websocket_ui(ws: WebSocket):
    r"""Browser dashboard & NT8 CopilotOverlay WebSocket endpoint."""
    await ws.accept()
    state.ui_clients.add(ws)
    await ws.send_json({
        "type": "status",
        "message": f"Connected to Copilot Sidecar ({state.bundle['version']}). Ready for Replay or Live NT8.",
        "nt8_connected": state.nt8_connected,
        "replay_running": state.replay_running,
        "risk_config": state.risk_config,
    })
    # Immediately hydrate newly connected browser tabs & NT8 overlays with today's active session state
    today_et = get_current_trading_day_et()
    is_stale_live = (
        not state.replay_running
        and bool(state.tracker.alerts)
        and state.tracker.alerts[-1].get("mode") == "LIVE_NT8"
        and bool(state.tracker.active_trading_day)
        and state.tracker.active_trading_day != today_et
    )
    if is_stale_live:
        await ws.send_json({
            "type": "session_sync",
            "trading_day": today_et,
            "alerts": [],
            "session_stats": AlertTracker().get_session_stats(),
        })
    elif state.tracker.alerts:
        await ws.send_json({
            "type": "session_sync",
            "trading_day": state.tracker.active_trading_day or today_et,
            "alerts": [dict(a) for a in state.tracker.alerts],
            "session_stats": state.tracker.get_session_stats(),
        })
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        state.ui_clients.discard(ws)


@app.websocket("/ws/nt8")
async def websocket_nt8(ws: WebSocket):
    r"""NinjaTrader 8 C# Streamer ingestion endpoint (Phase 5C)."""
    await ws.accept()
    state.nt8_connected = True
    # Only reset tracker if we were previously in REPLAY mode; preserve same-day live session on reconnect
    if state.tracker.alerts and state.tracker.alerts[-1].get("mode") != "LIVE_NT8":
        state.tracker.reset()
    await state.broadcast({
        "type": "status",
        "message": "NinjaTrader 8 connected. Waiting for warmup / live bars...",
        "nt8_connected": True,
    })
    async def _flush_live_1m(row_df: pd.DataFrame, sync_meta: dict[str, Any]) -> None:
        payload = score_row(row_df, mode="LIVE_NT8", sync_meta=sync_meta)
        state.last_live_payload = payload
        if payload.get("session_reset"):
            await state.broadcast({
                "type": "session_sync",
                "trading_day": payload.get("trading_day", ""),
                "alerts": [],
                "session_stats": state.tracker.get_session_stats(),
            })
        await state.broadcast(payload)
        asyncio.create_task(asyncio.to_thread(state.voice.update_pending_outcomes))

    bar_sync = LiveBarSyncCoordinator(
        state.live_engine,
        on_flush_cb=_flush_live_1m,
        max_wait_sec=ES_YM_SYNC_WAIT_SEC,
        engine_1s=state.engine_1s,
        offload_to_thread=True,
    )
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")

            if mtype == "warmup_batch":
                counts = state.live_engine.ingest_warmup(msg.get("bars", []))
                nq_buf = state.live_engine.buffers.get("NQ")
                if nq_buf:
                    latest_tday = get_current_trading_day_et(nq_buf[-1]["bar_end_et"])
                    if state.tracker.prune_to_trading_day(latest_tday):
                        await state.broadcast({
                            "type": "session_sync",
                            "trading_day": latest_tday,
                            "alerts": [],
                            "session_stats": state.tracker.get_session_stats(),
                        })
                await state.broadcast({
                    "type": "status",
                    "message": f"NT8 warmed up: NQ={counts['NQ']}, ES={counts['ES']}, YM={counts['YM']} bars. Live scoring active.",
                    "nt8_connected": True,
                })

            elif mtype == "live_bar":
                state.tape.record_1m_bar(msg["bar"])
                await bar_sync.on_live_bar(msg["bar"])

            elif mtype == "live_1s_bar":
                bar_1s = msg["bar"]
                state.tape.record_1s_bar(bar_1s)
                milestone_updates: list[dict[str, Any]] = []
                tick_updates: list[dict[str, Any]] = []
                if "sec_end_utc" in bar_1s:
                    ts_1s_et = pd.to_datetime(bar_1s["sec_end_utc"], utc=True).tz_convert("America/New_York")
                    tday_1s = get_current_trading_day_et(ts_1s_et)
                    if state.tracker.prune_to_trading_day(tday_1s):
                        await state.broadcast({
                            "type": "session_sync",
                            "trading_day": tday_1s,
                            "alerts": [],
                            "session_stats": state.tracker.get_session_stats(),
                        })
                    c_1s = safe_float(bar_1s.get("c"))
                    h_1s = safe_float(bar_1s.get("h", c_1s), c_1s)
                    l_1s = safe_float(bar_1s.get("l", c_1s), c_1s)
                    if c_1s > 0.0:
                        milestone_updates, tick_updates = state.tracker.update_on_1s_bar(
                            h_1s, l_1s, c_1s, ts_1s_et.strftime("%H:%M:%S"),
                            sec_epoch=float(ts_1s_et.timestamp()),
                        )

                fired_1s = []
                in_wire_pause, _ = state.news_wire.is_paused()
                if not in_wire_pause:
                    dom_reg = (state.last_live_payload or {}).get("regime", {}).get("dominant", "TREND DOWN")
                    fired_1s = state.engine_1s.on_1s_bar(
                        bar_1s,
                        state.news,
                        state.tracker,
                        state.feedback,
                        dominant_regime=dom_reg,
                        risk_cfg=state.risk_config,
                    )

                if fired_1s and state.last_live_payload is not None:
                    p1s = dict(state.last_live_payload)
                    p1s["market"] = {**p1s["market"], "close": fired_1s[-1][0]["entry_px"]}
                    updated_specs = dict(p1s["specialists"])
                    for _, spec_st in fired_1s:
                        updated_specs[spec_st["key"]] = spec_st
                    p1s["specialists"] = updated_specs
                    p1s["alerts"] = [rec for rec, _ in fired_1s]
                    p1s["alert_updates"] = milestone_updates + tick_updates
                    p1s["session_reset"] = False
                    p1s["session_stats"] = state.tracker.get_session_stats()
                    state.last_bar_payload = p1s
                    await state.broadcast(p1s)
                else:
                    if milestone_updates:
                        await state.broadcast({
                            "type": "alert_updates_only",
                            "alert_updates": milestone_updates,
                            "session_stats": state.tracker.get_session_stats(),
                        })
                    if tick_updates:
                        await state.broadcast({
                            "type": "alert_tick_update",
                            "alert_updates": tick_updates,
                        })

    except WebSocketDisconnect:
        bar_sync.cancel()
        state.nt8_connected = False
        await state.broadcast({
            "type": "status",
            "message": "NinjaTrader 8 disconnected.",
            "nt8_connected": False,
        })
    except Exception as exc:
        bar_sync.cancel()
        state.nt8_connected = False
        print(f"[NT8 ERROR] {exc!r}")
        await state.broadcast({
            "type": "status",
            "message": f"NT8 handler error: {exc}",
            "nt8_connected": False,
        })


if __name__ == "__main__":
    print(f"Loaded {BUNDLE_PATH.name} ({state.bundle['version']})")
    print("Open your browser to: http://127.0.0.1:8000")
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="warning",
        ws_max_size=16 * 1024 * 1024,
        ws_ping_interval=20.0,
        ws_ping_timeout=60.0,
    )
