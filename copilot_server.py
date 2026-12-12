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
from collections import deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from intraday_levels import (
    TP1_TREND_SHORT_SPECS,
    add_intraday_level_columns,
    compute_level_distances,
    extract_levels_from_row,
    find_blocking_magnets,
    is_pre_open_scalp,
)
from live_1s_engine import Live1sSpecialistEngine
from live_feature_engine import LiveFeatureEngine
from news_calendar import NewsCalendarManager
from news_wire import BreakingNewsWire
from optimize_fresh_breaks import score_model
from optimize_mean_reversion import add_mr_features_and_triggers
from risk_sizer import (
    compute_position_size,
    load_risk_config,
    normalize_risk_config,
    save_risk_config,
)
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features
from validate_fresh_breaks import add_fresh_break_triggers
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
}

FEEDBACK_LOG_PATH = DATA_DIR / "feedback_episodes.jsonl"
ALERTS_CSV_PATH = DATA_DIR / "live_alerts_log.csv"
RISK_CONFIG_PATH = DATA_DIR / "risk_config.json"


class FeedbackRequest(BaseModel):
    vote: str          # "VETO" or "APPROVE"
    tag: str = ""      # e.g., "Bear EMA Stack", "Fake-Out"
    note: str = ""


class FeedbackStore:
    r"""
    Persists human-in-the-loop alert feedback (with full 137-feature snapshots)
    to `data/feedback_episodes.jsonl` and checks live alerts against past VETO
    fingerprints using cosine similarity in each specialist's scaled feature space.
    """

    def __init__(self, path: Path):
        self.path = path
        self.episodes: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        self.episodes.append(json.loads(line))
                    except Exception:
                        pass

    @staticmethod
    def _episode_match_key(ep: dict[str, Any]) -> tuple[str, str, str]:
        return (
            str(ep.get("trading_day", "") or ""),
            str(ep.get("time_et", "") or ""),
            str(ep.get("spec_key", "") or ""),
        )

    def _rewrite_file(self) -> None:
        r"""Atomically rewrite the JSONL file from in-memory episodes."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            for ep in self.episodes:
                f.write(json.dumps(ep) + "\n")
        tmp_path.replace(self.path)

    def save_episode(self, episode: dict[str, Any]) -> bool:
        r"""
        Insert a new feedback episode or update an existing one in-place
        (matched by trading_day, time_et, spec_key). Returns True if an
        existing episode was updated, False if a new episode was appended.
        """
        key = self._episode_match_key(episode)
        existing_idx = None
        if all(key):
            for idx in range(len(self.episodes) - 1, -1, -1):
                if self._episode_match_key(self.episodes[idx]) == key:
                    existing_idx = idx
                    break
        else:
            aid = episode.get("alert_id")
            for idx in range(len(self.episodes) - 1, -1, -1):
                ep = self.episodes[idx]
                if (
                    ep.get("alert_id") == aid
                    and ep.get("time_et") == episode.get("time_et")
                    and ep.get("spec_key") == episode.get("spec_key")
                ):
                    existing_idx = idx
                    break

        if existing_idx is not None:
            prev = self.episodes[existing_idx]
            if not episode.get("features") and prev.get("features"):
                episode = {**episode, "features": prev["features"]}
            self.episodes[existing_idx] = episode
            self._rewrite_file()
            return True

        self.episodes.append(episode)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(episode) + "\n")
        return False

    def find_veto_match(
        self,
        spec_key: str,
        spec: dict[str, Any],
        X_spec: pd.DataFrame,
        min_sim: float = 0.72,
    ) -> dict[str, Any] | None:
        r"""Compare current bar against saved VETO episodes for the same specialist."""
        vetoes = [
            e for e in self.episodes
            if e.get("vote") == "VETO" and e.get("spec_key") == spec_key and e.get("features")
        ]
        if not vetoes:
            return None

        model = spec["model"]
        feats = spec["features"]
        if not hasattr(model, "named_steps"):
            return None

        try:
            prep = model[:-1]  # Imputer + RobustScaler from the trained pipeline
            cur_vec = np.asarray(prep.transform(X_spec), dtype=float).ravel()
            cur_norm = np.linalg.norm(cur_vec)
            if cur_norm < 1e-9:
                return None

            best_sim = -1.0
            best_ep = None
            for ep in vetoes:
                ep_df = pd.DataFrame(
                    [[ep["features"].get(f, np.nan) for f in feats]],
                    columns=feats,
                )
                ep_vec = np.asarray(prep.transform(ep_df), dtype=float).ravel()
                ep_norm = np.linalg.norm(ep_vec)
                if ep_norm < 1e-9:
                    continue
                sim = float(np.dot(cur_vec, ep_vec) / (cur_norm * ep_norm))
                if sim > best_sim:
                    best_sim = sim
                    best_ep = ep

            if best_ep is not None and best_sim >= min_sim:
                return {
                    "similarity": round(best_sim * 100, 1),
                    "tag": best_ep.get("tag", "VETO"),
                    "note": best_ep.get("note", ""),
                    "ref_time": f"{best_ep.get('trading_day', '')} {best_ep.get('time_et', '')}".strip(),
                    "ref_outcome": best_ep.get("outcome", "UNKNOWN"),
                }
        except Exception:
            return None
        return None


app = FastAPI(title="NQ Quant Copilot Sidecar")
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
JOURNAL_DIR = DATA_DIR / "journal"
JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
JOURNAL_HTML_PATH = BASE_DIR / "journal.html"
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


class AlertTracker:
    r"""
    Tracks active and completed alerts bar-by-bar using conservative
    triple-barrier rules (SL priority on same-bar touch, horizon timeout,
    and 2-tick slippage deduction).
    """

    def __init__(self, slippage_pts: float = 0.50):
        self.slippage_pts = slippage_pts
        self.reset()

    def reset(self) -> None:
        r"""Clear tracked alerts when starting a new replay or new trading day."""
        self.next_id: int = 1
        self.alerts: list[dict[str, Any]] = []
        self.snapshots: dict[int, dict[str, float]] = {}
        self.active_trading_day: str = ""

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
            "bars_elapsed": 0,
            "status": "OPEN",
            "exit_px": None,
            "exit_time_et": None,
            "net_r": 0.0,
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

    def update_on_bar(self, high_px: float, low_px: float, close_px: float, time_str: str) -> list[dict[str, Any]]:
        r"""
        Advance all OPEN alerts by one 1-minute bar. Returns the list of
        alert records whose state changed (either floating R update or resolved).
        """
        updated = []
        for a in self.alerts:
            if a["status"] != "OPEN":
                continue

            a["bars_elapsed"] += 1
            stop_dist = max(a["stop_atr"] * a["atr_14"], 0.25)
            friction_r = self.slippage_pts / stop_dist
            reward_r = a["target_atr"] / a["stop_atr"]

            if a["side"] == "LONG":
                sl_hit = low_px <= a["stop_px"]
                tp_hit = high_px >= a["tgt_px"]
                mtm_r = (close_px - a["entry_px"]) / stop_dist
            else:
                sl_hit = high_px >= a["stop_px"]
                tp_hit = low_px <= a["tgt_px"]
                mtm_r = (a["entry_px"] - close_px) / stop_dist

            resolved_now = False
            # Conservative tie-break: same-bar SL + TP touch counts as SL HIT
            if sl_hit:
                a["status"] = "SL HIT"
                a["exit_px"] = a["stop_px"]
                a["exit_time_et"] = time_str
                a["net_r"] = round(-1.0 - friction_r, 3)
                resolved_now = True
            elif tp_hit:
                a["status"] = "TP HIT"
                a["exit_px"] = a["tgt_px"]
                a["exit_time_et"] = time_str
                a["net_r"] = round(reward_r - friction_r, 3)
                resolved_now = True
            elif a["bars_elapsed"] >= a["horizon_bars"]:
                a["status"] = "TIMEOUT"
                a["exit_px"] = round_tick(close_px)
                a["exit_time_et"] = time_str
                a["net_r"] = round(mtm_r - friction_r, 3)
                resolved_now = True
            else:
                # Still open: track live floating R (net of friction)
                a["net_r"] = round(mtm_r - friction_r, 3)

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

            if resolved_now:
                self._log_resolved(a)

            # Advisory TP1 (+1.0R) 50% scale-out + breakeven runner accounting
            # (strictly separate from official SL/TP accounting above)
            tp1_px = a.get("tp1_px")
            if tp1_px is None:
                a["mgmt_net_r"] = a["net_r"]
            else:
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
                            if a["bars_elapsed"] >= a["horizon_bars"]:
                                a["runner_status"] = "TIMEOUT"
                                a["runner_exit_px"] = round_tick(close_px)
                                a["runner_exit_time_et"] = time_str
                            a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (mtm_r - friction_r), 3)
                        else:
                            if a["bars_elapsed"] >= a["horizon_bars"]:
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
                    elif a["bars_elapsed"] >= a["horizon_bars"]:
                        a["runner_status"] = "TIMEOUT"
                        a["runner_exit_px"] = round_tick(close_px)
                        a["runner_exit_time_et"] = time_str
                        a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (mtm_r - friction_r), 3)
                    else:
                        a["mgmt_net_r"] = round(0.5 * (1.0 - friction_r) + 0.5 * (mtm_r - friction_r), 3)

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
            a["status"] = "EOD"
            a["exit_px"] = round_tick(close_px)
            a["exit_time_et"] = time_str
            a["net_r"] = round(mtm_r - friction_r, 3)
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
            self._log_resolved(a)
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
            "mgmt_net_r": round(sum(float(a.get("mgmt_net_r", a["net_r"])) for a in closed_act), 2),
            "tp1_hits": sum(1 for a in actionable if a.get("tp1_hit")),
            "shadow_count": sum(1 for a in self.alerts if str(a.get("tier", "")).upper() == "SHADOW"),
            "total_alerts": len(self.alerts),
        }

    def _log_resolved(self, a: dict[str, Any]) -> None:
        if a.get("mode") != "LIVE_NT8":
            return
        cols = [
            "trading_day", "time_et", "spec_key", "specialist", "side", "tier",
            "grade", "pct_rank", "entry_px", "stop_px", "tgt_px", "status",
            "exit_px", "exit_time_et", "net_r", "atr_14", "regime",
            "sizing_label", "sizing_qty", "actual_risk_usd",
        ]
        # Atomically migrate legacy 17-column CSV header on first write without losing rows
        if ALERTS_CSV_PATH.exists():
            migrate_rows = None
            with ALERTS_CSV_PATH.open("r", newline="", encoding="utf-8") as rf:
                reader = csv.DictReader(rf)
                existing_hdr = list(reader.fieldnames or [])
                if existing_hdr and "sizing_label" not in existing_hdr:
                    migrate_rows = list(reader)
            if migrate_rows is not None:
                tmp_path = ALERTS_CSV_PATH.with_suffix(".csv.tmp")
                with tmp_path.open("w", newline="", encoding="utf-8") as wf:
                    mw = csv.DictWriter(wf, fieldnames=cols)
                    mw.writeheader()
                    for r in migrate_rows:
                        mw.writerow({c: r.get(c, "") for c in cols})
                tmp_path.replace(ALERTS_CSV_PATH)

        write_hdr = not ALERTS_CSV_PATH.exists()
        sz = a.get("sizing_info") or {}
        row = {c: a.get(c, "") for c in cols}
        row["sizing_label"] = a.get("sizing_label", sz.get("label", ""))
        row["sizing_qty"] = sz.get("qty", "")
        row["actual_risk_usd"] = sz.get("actual_risk_usd", "")
        with ALERTS_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if write_hdr:
                w.writeheader()
            w.writerow(row)


class CopilotState:
    r"""Holds loaded model bundle, alert tracker, UI sockets, and replay task state."""

    def __init__(self):
        self.bundle: dict[str, Any] = joblib.load(BUNDLE_PATH)
        slip = float(self.bundle["config"].get("slippage_pts", 0.50))
        self.tracker = AlertTracker(slippage_pts=slip)
        self.risk_config: dict[str, Any] = load_risk_config(RISK_CONFIG_PATH)
        self.ui_clients: set[WebSocket] = set()
        self.replay_df: pd.DataFrame | None = None
        self.replay_days: list[str] = []
        self.replay_task: asyncio.Task | None = None
        self.replay_running: bool = False
        self.nt8_connected: bool = False
        self.live_engine = LiveFeatureEngine()
        self.engine_1s = Live1sSpecialistEngine(self.bundle, DATA_DIR / "NQ_1min_features.parquet")
        self.last_live_payload: dict[str, Any] | None = None
        self.last_bar_payload: dict[str, Any] | None = None
        self.feedback = FeedbackStore(FEEDBACK_LOG_PATH)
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


FEATURE_LABELS = {
    "vwap_z": "VWAP Z",
    "abs_vwap_z": "|VWAP Z|",
    "dist_to_vwap_atr": "Room to VWAP (ATR)",
    "vwap_band_level": "VWAP Band",
    "atr_14": "ATR(14)",
    "atr_rel_30": "Rel ATR(30)",
    "prob_chop": "P(Chop)",
    "prob_trend_up": "P(Trend Up)",
    "prob_trend_down": "P(Trend Down)",
    "idx_align_5m": "5m Idx Align",
    "idx_burst_align_15s": "15s Burst Align",
    "bars_in_bull_stack": "Bull Stack Bars",
    "bars_in_bear_stack": "Bear Stack Bars",
    "body_ratio": "Candle Body %",
    "upper_wick_ratio": "Upper Wick %",
    "lower_wick_ratio": "Lower Wick %",
    "close_pos_in_bar": "Close Pos",
    "bar_range_atr": "Bar Range (ATR)",
    "delta_div_long": "Long Delta Div",
    "delta_div_short": "Short Delta Div",
}


def format_feature_label(feat: str) -> str:
    r"""Convert raw model feature names into compact, readable dashboard labels."""
    if feat in FEATURE_LABELS:
        return FEATURE_LABELS[feat]
    label = (
        feat.replace("nq_b_", "NQ ")
        .replace("es_b_", "ES ")
        .replace("ym_b_", "YM ")
        .replace("nq_m_", "NQ ")
        .replace("es_m_", "ES ")
        .replace("ym_m_", "YM ")
        .replace("dlt_ratio_", "Delta ")
        .replace("delta_ratio_", "Delta ")
        .replace("dlt_accel_15s_vs_60s", "15s/60s Accel")
        .replace("ntr_share_15s", "15s Tape Share")
        .replace("large_ntr_", "Large Prints ")
        .replace("spread_", "Spread ")
        .replace("ema_spread_", "EMA Spread ")
        .replace("_", " ")
    )
    return label.strip()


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


def score_row(row_df: pd.DataFrame, mode: str = "REPLAY") -> dict[str, Any]:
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

    # Reset tracker automatically only when rolling over to a new trading day in LIVE mode
    if mode == "LIVE_NT8" and cur_tday and state.tracker.active_trading_day and cur_tday != state.tracker.active_trading_day:
        state.tracker.reset()
        state.tracker.active_trading_day = cur_tday

    close_px = safe_float(row["close"])
    high_px = safe_float(row.get("high", close_px), close_px)
    low_px = safe_float(row.get("low", close_px), close_px)
    atr_14 = safe_float(row["atr_14"])
    vwap = safe_float(row["vwap"])
    vwap_z = safe_float(row["vwap_z"])
    ref_size = compute_position_size(atr_14, "LIVE", state.risk_config)
    sizing_mode = ref_size["label"]

    # Step 1: Resolve/update previously opened alerts on this new bar
    alert_updates = state.tracker.update_on_bar(high_px, low_px, close_px, time_hms)

    # Step 2: Regime Engine v2 inference
    reg_cfg = bundle["regime"]
    reg_X = row_df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan)
    reg_probs = reg_cfg["model"].predict_proba(reg_X)[0]
    p_chop, p_up, p_down = float(reg_probs[0]), float(reg_probs[1]), float(reg_probs[2])

    row_df = row_df.copy()
    row_df["prob_chop"] = p_chop
    row_df["prob_trend_up"] = p_up
    row_df["prob_trend_down"] = p_down

    if mode == "LIVE_NT8":
        snap = {
            f: (safe_float(row_df.iloc[0].get(f, np.nan), np.nan))
            for f in bundle["required_features"]
        }
        snap = {k: (v if np.isfinite(v) else None) for k, v in snap.items()}
        state.feature_history.append({"bar_end_et": ts_et, "features": snap})

    reg_labels = ["CHOP", "TREND UP", "TREND DOWN"]
    dominant_regime = reg_labels[int(np.argmax(reg_probs))]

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
        )

        is_a_plus = triggered and in_window and (not in_news_blackout) and (not hard_veto) and (raw_score >= spec["thr_a_plus"])
        if key == "long_mr_stop1.5":
            # Enforce A+ only (>= p85) on top of bear_1m2m veto
            is_alert = is_a_plus
        else:
            is_alert = triggered and in_window and (not in_news_blackout) and (not hard_veto) and (raw_score >= spec["thr_alert"])

        stop_dist = spec["stop_atr"] * atr_14
        tgt_dist = spec["target_atr"] * atr_14
        entry_px = round_tick(close_px)
        if meta["side"] == "LONG":
            stop_px = round_tick(close_px - stop_dist)
            tgt_px = round_tick(close_px + tgt_dist)
            tp1_px = None
        else:
            stop_px = round_tick(close_px + stop_dist)
            tgt_px = round_tick(close_px - tgt_dist)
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
            magnet_warning, magnet_text = find_blocking_magnets(
                meta["side"], entry_px, tgt_px, atr_14, intraday_levels
            )

            rec = state.tracker.register(
                {
                    "mode": mode,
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
            new_alerts.append(rec)

    spec_results.update(
        state.engine_1s.get_status_dicts(close_px, atr_fallback=atr_14, risk_cfg=state.risk_config)
    )

    payload = {
        "type": "bar_update",
        "mode": mode,
        "trading_day": cur_tday,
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
    # Immediately hydrate newly connected browser tabs & NT8 overlays with active session state
    if state.tracker.alerts:
        await ws.send_json({
            "type": "session_sync",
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
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")

            if mtype == "warmup_batch":
                counts = state.live_engine.ingest_warmup(msg.get("bars", []))
                await state.broadcast({
                    "type": "status",
                    "message": f"NT8 warmed up: NQ={counts['NQ']}, ES={counts['ES']}, YM={counts['YM']} bars. Live scoring active.",
                    "nt8_connected": True,
                })

            elif mtype == "live_bar":
                row_df = state.live_engine.ingest_live_bar(msg["bar"])
                if row_df is not None:
                    state.engine_1s.update_1m_context(list(state.live_engine.buffers["NQ"]), row_df)
                    payload = score_row(row_df, mode="LIVE_NT8")
                    state.last_live_payload = payload
                    await state.broadcast(payload)
                    asyncio.create_task(asyncio.to_thread(state.voice.update_pending_outcomes))

            elif mtype == "live_1s_bar":
                fired_1s = []
                in_wire_pause, _ = state.news_wire.is_paused()
                if not in_wire_pause:
                    dom_reg = (state.last_live_payload or {}).get("regime", {}).get("dominant", "TREND DOWN")
                    fired_1s = state.engine_1s.on_1s_bar(
                        msg["bar"],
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
                    p1s["alert_updates"] = []
                    p1s["session_stats"] = state.tracker.get_session_stats()
                    state.last_bar_payload = p1s
                    await state.broadcast(p1s)

    except WebSocketDisconnect:
        state.nt8_connected = False
        await state.broadcast({
            "type": "status",
            "message": "NinjaTrader 8 disconnected.",
            "nt8_connected": False,
        })
    except Exception as exc:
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
