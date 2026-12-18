r"""
Feruza Phase 6 — Voice-Guided Episodic Journal & 4-Panel Chart Engine
=====================================================================

Design Decisions & Behavior:
* GPU-First Local Transcription: Registers `nvidia.cublas` / `nvidia.cudnn`
  namespace DLL paths automatically before importing `faster_whisper`, running
  `large-v3-turbo` (`int8_float16`) on CUDA with automatic CPU `int8` fallback.
* Global Windows Hotkey + Dashboard Toggle: Listens for `Ctrl + Shift + Space`
  via `pynput` even while NinjaTrader 8 has focus, with subtle start/stop tones.
* Hot-Swap Safe Mic Capture: Re-initializes PortAudio (`sd._terminate()` /
  `sd._initialize()`) before opening each 16 kHz mono stream so newly plugged-in
  USB/headset mics work without restarting `copilot_server.py`.
* Retroactive Bar Anchoring: Parses spoken timestamps and timeframes (e.g.
  "9:52 on the 2-minute") and snaps to the matching bar in the last 120 minutes,
  freezing that exact bar's 137-feature vector instead of the current bar.
* Combined 4-Panel 50-Bar Chart (`mplfinance`): Renders 1m (with EMA 9/20 +
  Globex VWAP ±1σ and ±2σ), 2m (EMA 9/20 + VWAP), 5m (EMA 9/20 + VWAP), and a
  `+15m` follow-through panel (auto-updated once 15 bars close after target).
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import asyncio
from datetime import datetime
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
import winsound

import numpy as np
import pandas as pd
import sounddevice as sd
import soundfile as sf
from pynput import keyboard

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf

SAMPLE_RATE = 16000
VOICE_PROMPT = (
    "NQ, ES, YM, MNQ, Globex VWAP, plus 1 sigma, minus 1 sigma, plus 2 sigma, minus 2 sigma, "
    "EMA 9, EMA 20, EMA 40, SMA 54, bear stacked, bull stacked, RSI, RSI 40, RSI 60, "
    "RSI divergence, Daily ATR, expected move, prior day high, prior week high, "
    "1-minute, 2-minute, 5-minute, ATR, delta divergence, order flow, "
    "absorption, sweep, fakeout, breakout, pullback, Camarilla, stop loss, take profit. "
    "Timestamps in 24-hour ET format: 06:30, 09:30, 10:05, 10:06, 11:18, 11:44, 13:36, 13:46, 14:09."
)

SETUP_AND_TRADE_TAGS = [
    "FAKEOUT", "BREAKOUT", "CONFLUENCE", "ABSORPTION", "EMA_STACK", "OBSERVATION",
    "TRADE_TAKEN", "WIN", "LOSS", "EXECUTION", "MISSED_TRADE",
]


def _register_cuda_dlls() -> None:
    r"""Add pip-installed NVIDIA cuBLAS/cuDNN `bin` folders to Windows DLL search."""
    try:
        import nvidia.cublas
        import nvidia.cudnn
        bins = [
            str(Path(p) / "bin")
            for mod in (nvidia.cublas, nvidia.cudnn)
            for p in mod.__path__
            if (Path(p) / "bin").exists()
        ]
        for b in bins:
            os.add_dll_directory(b)
        if bins:
            os.environ["PATH"] = os.pathsep.join(bins) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


_TIME_UNIT_BLOCK = r"(?!\s*(?:points?|pts?|atr|sigma|%|percent|dollars?|usd|bars?|contracts?|shares?|ema|sma|rsi|vwap|mnq|nq|es|ym)\b)"
_TIME_CUE_PREFIX = r"(\b(?:at|around|about|by|before|after|since|until|from|to|then|bar|candle)\s+)"


def _normalize_spoken_timestamps(text: str) -> str:
    r"""
    Normalize common Whisper spoken-clock artifacts into `HH:MM`:
      - '10 0 5', '10 oh 5', '9 0 6' -> '10:05', '09:06'
      - 'at 1409', 'closed at 1346', 'at 930' -> 'at 14:09', 'closed at 13:46', 'at 09:30'
      - 'at 14 09', 'then 13 46' -> 'at 14:09', 'then 13:46'
    Strictly avoids altering NQ prices (26500), calendar years (2026), or unit values.
    """
    out = text

    # 1. Spaced single-digit minute with explicit zero/'oh': '10 0 5', '9 oh 6' -> '10:05', '09:06'
    out = re.sub(
        r"(?<![\d.,$])(0?[6-9]|1[0-9]|2[0-3])\s+(?:0|oh|o)\s+([0-9])(?![\d.,])" + _TIME_UNIT_BLOCK,
        lambda m: f"{int(m.group(1)):02d}:0{m.group(2)}",
        out,
        flags=re.IGNORECASE,
    )

    # 2. Context-cued 4-digit HHMM (excluding years 19xx/20xx unless explicitly trading hours 00-18/21-23)
    def _repl_4d(m: re.Match[str]) -> str:
        prefix, hh_s, mm_s = m.group(1), m.group(2), m.group(3)
        hh, mm = int(hh_s), int(mm_s)
        if hh in (19, 20):
            return m.group(0)
        return f"{prefix}{hh:02d}:{mm:02d}"

    out = re.sub(
        _TIME_CUE_PREFIX + r"(?<![\d.,$])(0[0-9]|1[0-9]|2[0-3])([0-5][0-9])(?![\d.,])" + _TIME_UNIT_BLOCK,
        _repl_4d,
        out,
        flags=re.IGNORECASE,
    )

    # 3. Context-cued 3-digit HMM for 06:00-09:59 (e.g., 'at 930' -> 'at 09:30')
    out = re.sub(
        _TIME_CUE_PREFIX + r"(?<![\d.,$])([6-9])([0-5][0-9])(?![\d.,])" + _TIME_UNIT_BLOCK,
        lambda m: f"{m.group(1)}{int(m.group(2)):02d}:{m.group(3)}",
        out,
        flags=re.IGNORECASE,
    )

    # 4. Context-cued spaced two-part clock times (e.g., 'at 14 09', 'then 13 46' -> 'at 14:09', 'then 13:46')
    out = re.sub(
        _TIME_CUE_PREFIX + r"(?<![\d.,$])(0?[6-9]|1[0-6])\s+([0-5][0-9])(?![\d.,])" + _TIME_UNIT_BLOCK,
        lambda m: f"{m.group(1)}{int(m.group(2)):02d}:{m.group(3)}",
        out,
        flags=re.IGNORECASE,
    )
    return out


def _clean_transcript(text: str) -> str:
    r"""Fix common trading homophones, spoken timestamps, and trailing Whisper silence hallucinations."""
    out = re.sub(r"\bbare[\s-]+stack(ed)?\b", r"bear stack\1", text, flags=re.IGNORECASE)
    out = _normalize_spoken_timestamps(out)
    # Strip trailing repeated ellipsis/dots or repeated 'Thank you.' loops on tail silence
    out = re.sub(r"(?:\s*\.){3,}\s*$", "", out)
    out = re.sub(r"(?:\s*\bThank you\.?){2,}.*$", "", out, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", out).strip()


def parse_spoken_anchor(transcript: str, ref_ts_et: pd.Timestamp, max_lookback_min: float = 360.0) -> tuple[pd.Timestamp, str]:
    r"""
    Extract a spoken timestamp (supports '9:11', '9.11', '8 a.m.', 'at 1409', '10 0 5')
    and the first mentioned timeframe ('1m', '2m', '5m'). Ignores AM/PM mishears by
    matching the closest valid past bar within `max_lookback_min` of `ref_ts_et`.
    """
    text = _normalize_spoken_timestamps(transcript).lower()

    # 1. Pick the FIRST mentioned timeframe in the transcript (matches primary bar)
    tf_patterns = [
        ("1m", r"\b(?:1|one)[\s-]*(?:min|minute|m)\b"),
        ("2m", r"\b(?:2|two)[\s-]*(?:min|minute|m)\b"),
        ("5m", r"\b(?:5|five)[\s-]*(?:min|minute|m)\b"),
    ]
    tf_hits = []
    for tf_label, pat in tf_patterns:
        m = re.search(pat, text)
        if m:
            tf_hits.append((m.start(), tf_label))
    target_tf = min(tf_hits, key=lambda x: x[0])[1] if tf_hits else "1m"

    # 2. Extract HH:MM, HH.MM (excluding numeric units like '1.50 ATR'), and 'H a.m./p.m.'
    candidates: list[tuple[int, int]] = []
    for h_str, m_str in re.findall(
        r"(?<![\d.])(\d{1,2})[:.](\d{2})(?![\d.])(?!\s*(?:points?|pts?|atr|sigma|%|percent|ema|sma|rsi))",
        text,
    ):
        candidates.append((int(h_str), int(m_str)))
    for h_str in re.findall(r"\b(\d{1,2})\s*(?:a\.?m\.?|p\.?m\.?)\b", text):
        candidates.append((int(h_str), 0))

    if not candidates:
        return ref_ts_et, target_tf

    best_ts = None
    best_diff = 999999.0
    for h, m in candidates:
        if m > 59 or h > 23:
            continue
        if h == 12:
            cand_hours = [12, 0]
        elif 1 <= h <= 11:
            cand_hours = [h, h + 12]
        else:
            cand_hours = [h]

        for ch in cand_hours:
            for day_offset in (0, -1):
                base = ref_ts_et + pd.Timedelta(days=day_offset)
                try:
                    cand = base.replace(hour=ch, minute=m, second=0, microsecond=0)
                except ValueError:
                    continue
                diff_min = (ref_ts_et - cand).total_seconds() / 60.0
                if -2.0 <= diff_min <= max_lookback_min and abs(diff_min) < best_diff:
                    best_diff = abs(diff_min)
                    best_ts = cand

    return (best_ts if best_ts is not None else ref_ts_et), target_tf


def _compute_nq_plot_df(nq_bars: list[dict[str, Any]]) -> pd.DataFrame:
    r"""Build a 1-minute NQ DataFrame with Globex VWAP ±1σ/±2σ and 1m EMA 9/20."""
    df = pd.DataFrame(nq_bars)
    if df.empty:
        return df
    df = df.sort_values("bar_end_et").drop_duplicates(subset=["bar_end_et"], keep="last").reset_index(drop=True)
    df["trading_day"] = (df["bar_end_et"] + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].clip(lower=0.0)
    cum_v = vol.groupby(df["trading_day"]).cumsum().replace(0, np.nan)
    cum_pv = (tp * vol).groupby(df["trading_day"]).cumsum()
    cum_pv2 = ((tp ** 2) * vol).groupby(df["trading_day"]).cumsum()

    vwap = (cum_pv / cum_v).ffill().fillna(df["close"])
    std = np.sqrt(((cum_pv2 / cum_v) - (vwap ** 2)).clip(lower=0.0).fillna(0.0))

    df["vwap"] = vwap
    df["vwap_up1"] = vwap + std
    df["vwap_dn1"] = vwap - std
    df["vwap_up2"] = vwap + 2.0 * std
    df["vwap_dn2"] = vwap - 2.0 * std
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()

    prev_c = df["close"].shift(1)
    tr = pd.concat(
        [(df["high"] - df["low"]).abs(), (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=1).mean()
    return df


def _resample_ohlc_with_indicators(df_1m: pd.DataFrame, tf_min: int) -> pd.DataFrame:
    r"""Resample 1m NQ DataFrame to 2m or 5m with matching EMAs and Globex VWAP."""
    if tf_min == 1:
        out = df_1m.set_index("bar_end_et").copy()
        out.index = out.index.tz_localize(None)
        return out

    idx_df = df_1m.set_index("bar_end_et")
    agg = idx_df.resample(f"{tf_min}min", closed="right", label="right").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "vwap": "last",
    }).dropna(subset=["open", "close"])
    agg["ema9"] = agg["close"].ewm(span=9, adjust=False).mean()
    agg["ema20"] = agg["close"].ewm(span=20, adjust=False).mean()
    agg.index = agg.index.tz_localize(None)
    return agg


def render_four_panel_chart(
    nq_bars: list[dict[str, Any]],
    target_ts_et: pd.Timestamp,
    target_tf: str,
    outcome: dict[str, Any] | None,
    out_path: Path,
) -> bool:
    r"""
    Render a combined 2x2 dark-mode PNG:
      - Top-Left:     1m (50 bars) + EMA 9/20 + Globex VWAP ±1σ and ±2σ
      - Top-Right:    2m (50 bars) + EMA 9/20 + VWAP
      - Bottom-Left:  5m (50 bars) + EMA 9/20 + VWAP
      - Bottom-Right: +15m follow-through (-10m to +15m around target bar)
    """
    try:
        df_1m = _compute_nq_plot_df(nq_bars)
        if len(df_1m) < 10:
            return False

        anchor_naive = target_ts_et.tz_localize(None)
        mc = mpf.make_marketcolors(up="#2ea043", down="#f85149", edge="inherit", wick="inherit", volume="#30363d")
        style = mpf.make_mpf_style(
            base_mpf_style="nightclouds",
            marketcolors=mc,
            facecolor="#0d1117",
            figcolor="#0d1117",
            gridcolor="#21262d",
            gridstyle="--",
            rc={"font.size": 8, "axes.labelcolor": "#8b949e", "xtick.color": "#8b949e", "ytick.color": "#8b949e"},
        )

        fig = plt.figure(figsize=(16, 10), facecolor="#0d1117")
        gs = fig.add_gridspec(2, 2, wspace=0.14, hspace=0.22, left=0.05, right=0.96, top=0.93, bottom=0.06)

        panels = [
            (gs[0, 0], 1, "1-Min (50 bars | EMA 9/20 + VWAP ±1σ/±2σ)"),
            (gs[0, 1], 2, "2-Min (50 bars | EMA 9/20 + VWAP)"),
            (gs[1, 0], 5, "5-Min (50 bars | EMA 9/20 + VWAP)"),
        ]

        for cell, tf_min, title in panels:
            ax = fig.add_subplot(cell)
            tf_df = _resample_ohlc_with_indicators(df_1m, tf_min)
            sub = tf_df[tf_df.index <= anchor_naive].tail(50)
            if len(sub) < 3:
                ax.set_facecolor("#0d1117")
                ax.text(0.5, 0.5, "Insufficient bars", color="#8b949e", ha="center", va="center", transform=ax.transAxes)
                continue

            ap = [
                mpf.make_addplot(sub["ema9"], ax=ax, color="#58a6ff", width=1.1),
                mpf.make_addplot(sub["ema20"], ax=ax, color="#d29922", width=1.1),
                mpf.make_addplot(sub["vwap"], ax=ax, color="#e6edf3", width=1.2, linestyle="--"),
            ]
            if tf_min == 1:
                ap.extend([
                    mpf.make_addplot(sub["vwap_up1"], ax=ax, color="#7ee787", width=0.85, linestyle=":"),
                    mpf.make_addplot(sub["vwap_dn1"], ax=ax, color="#7ee787", width=0.85, linestyle=":"),
                    mpf.make_addplot(sub["vwap_up2"], ax=ax, color="#ffa198", width=0.85, linestyle=":"),
                    mpf.make_addplot(sub["vwap_dn2"], ax=ax, color="#ffa198", width=0.85, linestyle=":"),
                ])

            mpf.plot(sub, type="candle", ax=ax, addplot=ap, style=style, warn_too_much_data=1000, datetime_format="%H:%M")
            ax.axvline(len(sub) - 1, color="#e6c35c", linestyle="--", linewidth=1.2, alpha=0.85)
            hl = " ★" if f"{tf_min}m" == target_tf else ""
            ax.set_title(f"{title}{hl}", color="#e6edf3", fontsize=9.5, fontweight="bold", loc="left")

        # Panel 4 (Bottom-Right): +15m Follow-Through
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.set_facecolor("#0d1117")
        df_1m_idx = _resample_ohlc_with_indicators(df_1m, 1)
        win_start = anchor_naive - pd.Timedelta(minutes=10)
        win_end = anchor_naive + pd.Timedelta(minutes=15)
        sub_after = df_1m_idx[(df_1m_idx.index >= win_start) & (df_1m_idx.index <= win_end)]

        if outcome and outcome.get("status") == "RESOLVED" and len(sub_after) >= 5:
            ap4 = [
                mpf.make_addplot(sub_after["ema9"], ax=ax4, color="#58a6ff", width=1.0),
                mpf.make_addplot(sub_after["vwap"], ax=ax4, color="#e6edf3", width=1.0, linestyle="--"),
            ]
            mpf.plot(sub_after, type="candle", ax=ax4, addplot=ap4, style=style, warn_too_much_data=1000, datetime_format="%H:%M")
            anchor_pos = int((sub_after.index <= anchor_naive).sum()) - 1
            if 0 <= anchor_pos < len(sub_after):
                ax4.axvline(anchor_pos, color="#e6c35c", linestyle="--", linewidth=1.3)
                ax4.axhline(outcome["anchor_close"], color="#e6c35c", linestyle=":", linewidth=1.0, alpha=0.8)

            stats_txt = (
                f"Anchor: {outcome['anchor_close']:.2f} | ATR: {outcome['atr_14']:.1f}\n"
                f"Up MFE: +{outcome['max_up_atr']:.2f} ATR | Dn MAE: -{outcome['max_dn_atr']:.2f} ATR\n"
                f"+5m: {outcome['ret_5m_atr']:+.2f} | +10m: {outcome['ret_10m_atr']:+.2f} | +15m: {outcome['ret_15m_atr']:+.2f} ATR"
            )
            ax4.text(
                0.02, 0.96, stats_txt, transform=ax4.transAxes, va="top", ha="left",
                color="#e6edf3", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#161b22", edgecolor="#30363d", alpha=0.92),
            )
            ax4.set_title("+15m Follow-Through (Resolved)", color="#7ee787", fontsize=9.5, fontweight="bold", loc="left")
        else:
            ax4.text(
                0.5, 0.5,
                "Pending +15m follow-through...\nChart updates automatically once 15 bars close.",
                color="#8b949e", ha="center", va="center", fontsize=10, transform=ax4.transAxes,
            )
            ax4.set_title("+15m Follow-Through (Pending)", color="#d29922", fontsize=9.5, fontweight="bold", loc="left")
            ax4.set_xticks([])
            ax4.set_yticks([])

        fig.suptitle(
            f"FERUZA JOURNAL — Anchor {target_ts_et.strftime('%Y-%m-%d %H:%M ET')} ({target_tf})",
            color="#e6c35c", fontsize=12, fontweight="bold",
        )
        fig.savefig(out_path, dpi=115, facecolor="#0d1117")
        plt.close(fig)
        return True
    except Exception as exc:
        print(f"[Journal] Chart render error: {exc}")
        return False


def compute_15m_outcome(nq_bars: list[dict[str, Any]], target_ts_et: pd.Timestamp) -> dict[str, Any] | None:
    r"""Compute +5m/+10m/+15m directional moves and Up/Down excursions in ATR."""
    df = _compute_nq_plot_df(nq_bars)
    if df.empty:
        return None
    before = df[df["bar_end_et"] <= target_ts_et]
    after = df[df["bar_end_et"] > target_ts_et].head(15)
    if before.empty or len(after) < 15:
        return None

    anchor = before.iloc[-1]
    close0 = float(anchor["close"])
    atr = max(float(anchor["atr_14"]), 0.25)

    max_high = float(after["high"].max())
    min_low = float(after["low"].min())
    c5 = float(after.iloc[4]["close"])
    c10 = float(after.iloc[9]["close"])
    c15 = float(after.iloc[14]["close"])

    return {
        "status": "RESOLVED",
        "anchor_close": round(close0, 2),
        "atr_14": round(atr, 2),
        "max_up_atr": round((max_high - close0) / atr, 2),
        "max_dn_atr": round((close0 - min_low) / atr, 2),
        "ret_5m_atr": round((c5 - close0) / atr, 2),
        "ret_10m_atr": round((c10 - close0) / atr, 2),
        "ret_15m_atr": round((c15 - close0) / atr, 2),
    }


class VoiceJournalManager:
    r"""Manages global hotkey recording, GPU Whisper transcription, charts, and EOD storage."""

    def __init__(
        self,
        journal_dir: Path,
        get_nq_bars: Callable[[], list[dict[str, Any]]],
        get_feature_history: Callable[[], list[dict[str, Any]]],
        broadcast_cb: Callable[[dict[str, Any]], Any],
    ):
        self.journal_dir = journal_dir
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.get_nq_bars = get_nq_bars
        self.get_feature_history = get_feature_history
        self.broadcast_cb = broadcast_cb

        self.loop: asyncio.AbstractEventLoop | None = None
        self.model = None
        self.model_device = "loading"
        self.model_lock = threading.Lock()

        self.recording = False
        self.rec_lock = threading.Lock()
        self.rec_chunks: list[np.ndarray] = []
        self.rec_stream: sd.InputStream | None = None
        self.rec_started_at_et: pd.Timestamp | None = None
        self.rec_started_wall: float = 0.0
        self.last_status_msg = "Voice engine ready (Ctrl + Shift + Space)"

        self.hotkey_listener: keyboard.GlobalHotKeys | None = None
        self._start_model_loader()
        self._start_global_hotkey()

    def attach_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def _emit_status(self, state_name: str, message: str, extra: dict[str, Any] | None = None) -> None:
        self.last_status_msg = message
        payload = {
            "type": "voice_status",
            "recording": self.recording,
            "state": state_name,
            "message": message,
            "device": self.model_device,
            **(extra or {}),
        }
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_cb(payload), self.loop)

    def _start_model_loader(self) -> None:
        def _load():
            _register_cuda_dlls()
            from faster_whisper import WhisperModel
            with self.model_lock:
                try:
                    self.model = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
                    self.model_device = "cuda (large-v3-turbo)"
                    print("[Voice] Whisper large-v3-turbo loaded on RTX GPU.")
                except Exception as exc:
                    print(f"[Voice] CUDA init failed ({exc}); falling back to CPU int8...")
                    self.model = WhisperModel("small.en", device="cpu", compute_type="int8")
                    self.model_device = "cpu (small.en)"
            self._emit_status("idle", f"Voice ready on {self.model_device} (Ctrl + Shift + Space)")

        threading.Thread(target=_load, daemon=True).start()

    def _start_global_hotkey(self) -> None:
        try:
            self.hotkey_listener = keyboard.GlobalHotKeys({
                "<ctrl>+<shift>+<space>": self.toggle_recording,
            })
            self.hotkey_listener.daemon = True
            self.hotkey_listener.start()
            print("[Voice] Global hotkey active: Ctrl + Shift + Space")
        except Exception as exc:
            print(f"[Voice] Global hotkey unavailable: {exc}")

    def toggle_recording(self) -> dict[str, Any]:
        with self.rec_lock:
            if not self.recording:
                return self._start_recording_locked()
            return self._stop_recording_locked()

    def _start_recording_locked(self) -> dict[str, Any]:
        # Re-initialize PortAudio so newly plugged-in USB mics are detected automatically
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass

        self.rec_chunks = []
        self.rec_started_wall = time.time()
        self.rec_started_at_et = pd.Timestamp.now(tz="America/New_York").floor("s")

        def _callback(indata, frames, time_info, status):
            self.rec_chunks.append(indata.copy())

        try:
            self.rec_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=_callback,
            )
            self.rec_stream.start()
            self.recording = True
            threading.Thread(target=lambda: winsound.Beep(880, 90), daemon=True).start()
            self._emit_status("recording", "Recording voice note... (Ctrl + Shift + Space to stop)")
            return {"recording": True, "message": "Recording started"}
        except Exception as exc:
            self.recording = False
            self._emit_status("error", f"Mic error: {exc}")
            return {"recording": False, "error": str(exc)}

    def _stop_recording_locked(self) -> dict[str, Any]:
        self.recording = False
        try:
            if self.rec_stream is not None:
                self.rec_stream.stop()
                self.rec_stream.close()
        finally:
            self.rec_stream = None

        threading.Thread(target=lambda: winsound.Beep(520, 90), daemon=True).start()
        audio = np.concatenate(self.rec_chunks, axis=0).ravel() if self.rec_chunks else np.array([], dtype=np.float32)
        spoken_et = self.rec_started_at_et or pd.Timestamp.now(tz="America/New_York").floor("s")
        self.rec_chunks = []

        if len(audio) < int(SAMPLE_RATE * 0.4):
            self._emit_status("idle", "Recording too short — discarded.")
            return {"recording": False, "message": "Too short"}

        self._emit_status("transcribing", "Transcribing voice note & rendering 4-panel chart...")
        threading.Thread(target=self._process_recording, args=(audio, spoken_et), daemon=True).start()
        return {"recording": False, "message": "Processing voice note"}

    def _find_nearest_features(self, target_ts_et: pd.Timestamp) -> dict[str, Any]:
        hist = self.get_feature_history()
        if not hist:
            return {}
        best = min(hist, key=lambda h: abs((h["bar_end_et"] - target_ts_et).total_seconds()))
        if abs((best["bar_end_et"] - target_ts_et).total_seconds()) <= 180:
            return best.get("features", {})
        return {}

    def _process_recording(self, audio: np.ndarray, spoken_et: pd.Timestamp) -> None:
        try:
            # 1. Determine day folder & episode ID
            nq_bars = self.get_nq_bars()
            latest_bar_et = nq_bars[-1]["bar_end_et"] if nq_bars else spoken_et
            day_str = (latest_bar_et + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")

            day_dir = self.journal_dir / day_str
            audio_dir = day_dir / "audio"
            chart_dir = day_dir / "charts"
            audio_dir.mkdir(parents=True, exist_ok=True)
            chart_dir.mkdir(parents=True, exist_ok=True)

            ep_id = f"{spoken_et.strftime('%H%M%S')}_{int(time.time() * 100) % 1000:03d}"
            audio_rel = f"{day_str}/audio/{ep_id}.flac"
            chart_rel = f"{day_str}/charts/{ep_id}.png"

            sf.write(str(self.journal_dir / audio_rel), audio, SAMPLE_RATE, format="FLAC")

            # 2. Transcribe with GPU Whisper (pass 16 kHz float32 array directly to bypass PyAV)
            with self.model_lock:
                if self.model is None:
                    raise RuntimeError("Whisper model is still loading; try again in a few seconds.")
                segments, _ = self.model.transcribe(
                    np.asarray(audio, dtype=np.float32),
                    language="en",
                    initial_prompt=VOICE_PROMPT,
                    vad_filter=True,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                )
                transcript = _clean_transcript(" ".join(seg.text.strip() for seg in segments).strip())                
                
            if not transcript:
                transcript = "(No speech detected)"

            # 3. Snap to spoken historical timestamp/timeframe (or latest closed bar)
            target_ts_et, target_tf = parse_spoken_anchor(transcript, latest_bar_et)
            features = self._find_nearest_features(target_ts_et)
            outcome = compute_15m_outcome(nq_bars, target_ts_et)
            chart_ok = render_four_panel_chart(
                nq_bars, target_ts_et, target_tf, outcome, self.journal_dir / chart_rel
            )

            episode = {
                "id": ep_id,
                "day": day_str,
                "spoken_at_et": spoken_et.strftime("%Y-%m-%d %H:%M:%S ET"),
                "target_bar_et": target_ts_et.strftime("%Y-%m-%d %H:%M:%S ET"),
                "target_bar_iso": target_ts_et.isoformat(),
                "target_tf": target_tf,
                "transcript": transcript,
                "tags": [],
                "notes": "",
                "audio_url": f"/journal_files/{audio_rel}",
                "chart_url": f"/journal_files/{chart_rel}" if chart_ok else None,
                "outcome": outcome or {"status": "PENDING"},
                "features": features,
            }

            ep_file = day_dir / "episodes.jsonl"
            with ep_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(episode) + "\n")

            short_preview = transcript[:72] + ("…" if len(transcript) > 72 else "")
            self._emit_status(
                "saved",
                f"Saved [{target_ts_et.strftime('%H:%M')} {target_tf}]: \"{short_preview}\"",
                {"episode_id": ep_id, "day": day_str},
            )
        except Exception as exc:
            print(f"[Voice] Processing error: {exc}")
            self._emit_status("error", f"Voice error: {exc}")

    def update_pending_outcomes(self) -> None:
        r"""Check today's pending episodes and finalize +15m outcomes & charts once ready."""
        nq_bars = self.get_nq_bars()
        if not nq_bars:
            return
        latest_et = nq_bars[-1]["bar_end_et"]
        day_str = (latest_et + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")
        ep_file = self.journal_dir / day_str / "episodes.jsonl"
        if not ep_file.exists():
            return

        episodes = self.load_day_episodes(day_str)
        changed = False
        for ep in episodes:
            if ep.get("outcome", {}).get("status") == "RESOLVED":
                continue
            target_ts = pd.Timestamp(ep["target_bar_iso"])
            outcome = compute_15m_outcome(nq_bars, target_ts)
            if outcome:
                ep["outcome"] = outcome
                chart_path = self.journal_dir / day_str / "charts" / f"{ep['id']}.png"
                if render_four_panel_chart(nq_bars, target_ts, ep.get("target_tf", "1m"), outcome, chart_path):
                    ep["chart_url"] = f"/journal_files/{day_str}/charts/{ep['id']}.png?v={int(time.time())}"
                changed = True

        if changed:
            self._rewrite_day_episodes(day_str, episodes)

    def list_days(self) -> list[str]:
        if not self.journal_dir.exists():
            return []
        return sorted(
            [p.name for p in self.journal_dir.iterdir() if p.is_dir() and (p / "episodes.jsonl").exists()],
            reverse=True,
        )

    def load_day_episodes(self, day_str: str) -> list[dict[str, Any]]:
        ep_file = self.journal_dir / day_str / "episodes.jsonl"
        if not ep_file.exists():
            return []
        out = []
        with ep_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
        return out

    def _rewrite_day_episodes(self, day_str: str, episodes: list[dict[str, Any]]) -> None:
        ep_file = self.journal_dir / day_str / "episodes.jsonl"
        with ep_file.open("w", encoding="utf-8") as f:
            for ep in episodes:
                f.write(json.dumps(ep) + "\n")

    def update_episode(self, day_str: str, ep_id: str, transcript: str | None, tags: list[str] | None, notes: str | None) -> dict[str, Any] | None:
        episodes = self.load_day_episodes(day_str)
        updated = None
        for ep in episodes:
            if ep.get("id") == ep_id:
                if transcript is not None:
                    ep["transcript"] = transcript
                if tags is not None:
                    ep["tags"] = tags
                if notes is not None:
                    ep["notes"] = notes
                updated = ep
                break
        if updated is not None:
            self._rewrite_day_episodes(day_str, episodes)
        return updated