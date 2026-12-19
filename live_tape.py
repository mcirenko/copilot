r"""
Daily Live Tape Recorder for NinjaTrader 8 Streams (`data/live_tape/<YYYY-MM-DD>/`)
===================================================================================

Archives every live NT8 1-minute bar (NQ/ES/YM), 1-second NQ bar, and 1-minute
engineered feature snapshot to newline-delimited JSON (`bars_1m.jsonl`,
`bars_1s.jsonl`, `features_1m.jsonl`) partitioned by CME Globex trading day
(18:00 ET rollover).

Design goals:
  - Strictly additive, non-intrusive, never mutates models/alerts/triggers.
  - Thread-safe, lightweight (~150 B/sec -> ~5 MB/session), fails softly on I/O errors.
  - Deduplicates repeated `(sym, bar_end_utc)` 1m bars on NT8 reconnects.
  - Provides `load_day_tape()` helper for instant forensic episode analysis.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any

import pandas as pd


def _trading_day_from_ts(ts_et: pd.Timestamp) -> str:
    if ts_et.tzinfo is None:
        ts_et = ts_et.tz_localize("America/New_York")
    else:
        ts_et = ts_et.tz_convert("America/New_York")
    return (ts_et + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")


class LiveTapeRecorder:
    r"""Appends live NT8 1m bars, 1s bars, and 1m feature snapshots by trading day."""

    def __init__(self, tape_dir: Path):
        self.tape_dir = Path(tape_dir)
        self._lock = threading.Lock()
        self._seen_1m: set[tuple[str, str]] = set()
        self._seen_day: str = ""

    def _day_dir(self, tday: str) -> Path:
        d = self.tape_dir / tday
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def record_1m_bar(self, bar: dict[str, Any]) -> str | None:
        r"""Archive a single live NT8 1-minute bar (NQ, ES, or YM). Returns trading_day."""
        if not isinstance(bar, dict):
            return None
        ts_utc = bar.get("bar_end_utc") or bar.get("bar_end_et")
        if not ts_utc:
            return None
        try:
            ts_et = pd.to_datetime(ts_utc, utc=True).tz_convert("America/New_York")
            tday = _trading_day_from_ts(ts_et)
            sym = str(bar.get("symbol") or bar.get("sym") or "NQ").upper()
            dedup_key = (sym, str(ts_utc))
            received_utc = datetime.now(timezone.utc).isoformat()
            with self._lock:
                if self._seen_day != tday:
                    self._seen_1m.clear()
                    self._seen_day = tday
                if dedup_key in self._seen_1m:
                    return tday
                self._seen_1m.add(dedup_key)
                rec = {
                    **bar,
                    "sym": sym,
                    "symbol": sym,
                    "trading_day": tday,
                    "bar_end_et": ts_et.isoformat(),
                    "received_utc": received_utc,
                }
                self._append_jsonl(self._day_dir(tday) / "bars_1m.jsonl", rec)
            return tday
        except Exception as exc:
            print(f"[LiveTape WARN] record_1m_bar failed: {exc!r}")
            return None

    def record_1s_bar(self, bar: dict[str, Any]) -> str | None:
        r"""Archive a single live NT8 1-second NQ bar. Returns trading_day."""
        if not isinstance(bar, dict):
            return None
        ts_utc = bar.get("sec_end_utc") or bar.get("sec_end_et")
        if not ts_utc:
            return None
        try:
            ts_et = pd.to_datetime(ts_utc, utc=True).tz_convert("America/New_York")
            tday = _trading_day_from_ts(ts_et)
            rec = {
                **bar,
                "trading_day": tday,
                "sec_end_et": ts_et.isoformat(),
            }
            with self._lock:
                self._append_jsonl(self._day_dir(tday) / "bars_1s.jsonl", rec)
            return tday
        except Exception as exc:
            print(f"[LiveTape WARN] record_1s_bar failed: {exc!r}")
            return None

    def record_1m_features(
        self,
        ts_et: pd.Timestamp,
        features: dict[str, Any],
        regime: dict[str, Any] | None = None,
        sync_meta: dict[str, Any] | None = None,
    ) -> str | None:
        r"""Archive the 1-minute NQ feature vector, regime probabilities, and ES/YM sync telemetry."""
        try:
            tday = _trading_day_from_ts(ts_et)
            rec = {
                "trading_day": tday,
                "bar_end_et": ts_et.isoformat(),
                "regime": regime or {},
                "features": features,
            }
            if sync_meta:
                rec["sync"] = sync_meta
            with self._lock:
                self._append_jsonl(self._day_dir(tday) / "features_1m.jsonl", rec)
            return tday
        except Exception as exc:
            print(f"[LiveTape WARN] record_1m_features failed: {exc!r}")
            return None

    def list_days(self) -> list[str]:
        if not self.tape_dir.exists():
            return []
        return sorted(
            [p.name for p in self.tape_dir.iterdir() if p.is_dir()],
            reverse=True,
        )


def load_day_tape(tape_dir: Path, trading_day: str) -> dict[str, pd.DataFrame]:
    r"""Load `bars_1m`, `bars_1s`, and `features_1m` for a recorded trading day."""
    d = Path(tape_dir) / str(trading_day)

    def _read(name: str) -> pd.DataFrame:
        p = d / name
        if not p.exists():
            return pd.DataFrame()
        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
        return pd.DataFrame(rows)

    return {
        "bars_1m": _read("bars_1m.jsonl"),
        "bars_1s": _read("bars_1s.jsonl"),
        "features_1m": _read("features_1m.jsonl"),
    }
