r"""
Verification Suite: Voice Timestamp Normalization & Daily Live Tape Recorder
============================================================================

Runs strictly against temporary directories so live runtime files are untouched.

Usage:
  python test_voice_and_tape.py
"""

from __future__ import annotations

from pathlib import Path
import py_compile
import tempfile
import unittest

import pandas as pd

from live_feature_engine import LiveFeatureEngine
from live_tape import LiveTapeRecorder, load_day_tape
from voice_journal import VOICE_PROMPT, _clean_transcript, _normalize_spoken_timestamps, parse_spoken_anchor


class TestVoiceAndTape(unittest.TestCase):
    def test_1_timestamp_normalization_and_safety_guards(self):
        self.assertIn("14:09", VOICE_PROMPT)
        self.assertIn("10:05", VOICE_PROMPT)

        # User's exact 2026-12-16 voice transcript snippet
        raw = (
            "the last one was the bar that closed at 1409 the one before that "
            "closed at 1346 the one before that closed at 1336 before that we had "
            "a bar that closed at 1144 another one closed at 1118 another one that "
            "closed at 10 0 5 and then 10 0 6 for 3, 4, 5 bars off EMA 9 giving 30 to 50 points"
        )
        cleaned = _clean_transcript(raw)
        for expected in ("at 14:09", "at 13:46", "at 13:36", "at 11:44", "at 11:18", "at 10:05", "then 10:06"):
            self.assertIn(expected, cleaned, f"Missing '{expected}' in: {cleaned}")
        # Untouched non-time phrases
        self.assertIn("3, 4, 5 bars", cleaned)
        self.assertIn("EMA 9", cleaned)
        self.assertIn("30 to 50 points", cleaned)

        # Additional spoken forms: 3-digit HMM, 'oh', spaced HH MM
        self.assertEqual(_normalize_spoken_timestamps("opened at 930 and paused at 14 09"), "opened at 09:30 and paused at 14:09")
        self.assertEqual(_normalize_spoken_timestamps("bounced at 9 oh 5"), "bounced at 09:05")

        # Safety guards: NEVER mutate NQ prices, calendar years, or ATR/point units
        safe_txt = "NQ broke at 26500 in 2026 after 2025 highs, stop at 1500 dollars, 1.50 ATR, 1200 contracts"
        self.assertEqual(_normalize_spoken_timestamps(safe_txt), safe_txt)

    def test_2_parse_spoken_anchor_snaps_normalized_timestamps(self):
        ref = pd.Timestamp("2026-12-16 14:15:00", tz="America/New_York")
        ts, tf = parse_spoken_anchor("the bar that closed at 1409 on the 1-minute", ref)
        self.assertEqual(ts.strftime("%H:%M:%S"), "14:09:00")
        self.assertEqual(tf, "1m")

        ref2 = pd.Timestamp("2026-12-16 10:12:00", tz="America/New_York")
        ts2, tf2 = parse_spoken_anchor("check the 2-minute bar at 10 0 5", ref2)
        self.assertEqual(ts2.strftime("%H:%M:%S"), "10:05:00")
        self.assertEqual(tf2, "2m")

    def test_3_live_tape_recorder_rollover_dedup_and_reload(self):
        with tempfile.TemporaryDirectory() as td:
            tape_dir = Path(td) / "live_tape"
            rec = LiveTapeRecorder(tape_dir)

            # 14:09 ET on 2026-12-18 (EST = UTC-5 -> 19:09 UTC) -> trading_day 2026-12-18
            bar_nq = {
                "sym": "NQ", "bar_end_utc": "2026-12-18T19:09:00Z",
                "o": 26500.0, "h": 26520.0, "l": 26495.0, "c": 26518.0, "v": 1200,
                "delta_ratio_1m": 0.14,
            }
            bar_es = {
                "sym": "ES", "bar_end_utc": "2026-12-18T19:09:00Z",
                "o": 6100.0, "h": 6104.0, "l": 6099.0, "c": 6103.5, "v": 4000,
            }
            self.assertEqual(rec.record_1m_bar(bar_nq), "2026-12-18")
            # Duplicate reconnect send of same NQ bar must be ignored
            self.assertEqual(rec.record_1m_bar(bar_nq), "2026-12-18")
            # Different symbol at same timestamp must be recorded
            self.assertEqual(rec.record_1m_bar(bar_es), "2026-12-18")

            # Record 1s bars + 1m feature snapshot
            self.assertEqual(
                rec.record_1s_bar({
                    "sec_end_utc": "2026-12-18T19:09:15Z",
                    "o": 26518.0, "h": 26524.0, "l": 26517.0, "c": 26523.5,
                    "buy_v": 42, "sell_v": 11, "large_ntr": 2,
                }),
                "2026-12-18",
            )
            ts_et = pd.Timestamp("2026-12-18 14:09:00", tz="America/New_York")
            self.assertEqual(
                rec.record_1m_features(ts_et, {"atr_14": 22.5, "vwap_z": 1.1}, {"dominant": "TREND UP"}),
                "2026-12-18",
            )

            # Globex rollover: 18:05 ET on Dec 18 (23:05 UTC) -> trading_day 2026-12-19
            self.assertEqual(
                rec.record_1s_bar({
                    "sec_end_utc": "2026-12-18T23:05:00Z",
                    "o": 26530.0, "h": 26531.0, "l": 26529.0, "c": 26530.5,
                    "buy_v": 5, "sell_v": 3, "large_ntr": 0,
                }),
                "2026-12-19",
            )

            self.assertEqual(rec.list_days(), ["2026-12-19", "2026-12-18"])
            day18 = load_day_tape(tape_dir, "2026-12-18")
            self.assertEqual(len(day18["bars_1m"]), 2)
            self.assertEqual(set(day18["bars_1m"]["sym"]), {"NQ", "ES"})
            self.assertEqual(len(day18["bars_1s"]), 1)
            self.assertEqual(len(day18["features_1m"]), 1)
            self.assertAlmostEqual(day18["bars_1s"].iloc[0]["buy_v"], 42)

            day19 = load_day_tape(tape_dir, "2026-12-19")
            self.assertEqual(len(day19["bars_1s"]), 1)
            self.assertTrue(day19["bars_1m"].empty)

    def test_4_ym_premarket_gap_preserves_structure_without_stale_flow(self):
        eng = LiveFeatureEngine()
        base_ts = pd.Timestamp("2026-12-18T12:00:00Z")
        for i in range(45):
            ts_str = (base_ts + pd.Timedelta(minutes=i)).isoformat()
            eng.ingest_live_bar({
                "symbol": "NQ", "bar_end_utc": ts_str,
                "o": 27500.0 - i, "h": 27505.0 - i, "l": 27495.0 - i, "c": 27499.0 - i, "v": 200,
                "delta_ratio_1m": -0.20, "dlt_ratio_15s": -0.25,
            })
            eng.ingest_live_bar({
                "symbol": "ES", "bar_end_utc": ts_str,
                "o": 6100.0 - 0.2 * i, "h": 6101.0 - 0.2 * i, "l": 6099.0 - 0.2 * i, "c": 6099.5 - 0.2 * i, "v": 300,
                "delta_ratio_1m": -0.15, "dlt_ratio_15s": -0.15,
            })
            # Simulate YM going quiet for the final 4 minutes (thin pre-market)
            if i <= 40:
                eng.ingest_live_bar({
                    "symbol": "YM", "bar_end_utc": ts_str,
                    "o": 44000.0 - 2 * i, "h": 44005.0 - 2 * i, "l": 43995.0 - 2 * i, "c": 43998.0 - 2 * i, "v": 40,
                    "delta_ratio_1m": -0.30, "dlt_ratio_15s": -0.30,
                })

        row_df = eng.build_latest_feature_row()
        self.assertIsNotNone(row_df)
        r = row_df.iloc[0]
        # Structural YM features & 3-index alignment MUST stay populated across a 4m gap
        self.assertTrue(pd.notna(r["ym_ema_spread_5m"]))
        self.assertTrue(pd.notna(r["ym_dist_ema9_5m"]))
        self.assertTrue(pd.notna(r["idx_align_5m"]))
        # Stale 4-minute-old instantaneous YM 1m flow MUST remain NaN (no stale flow leak)
        self.assertTrue(pd.isna(r["ym_m_delta_ratio_1m"]))

    def test_5_py_compile(self):
        base = Path(__file__).resolve().parent
        for fname in ("voice_journal.py", "live_tape.py", "live_feature_engine.py", "copilot_server.py"):
            py_compile.compile(str(base / fname), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
