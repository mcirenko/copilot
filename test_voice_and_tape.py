r"""
Verification Suite: Voice Timestamp Normalization & Daily Live Tape Recorder
============================================================================

Runs strictly against temporary directories so live runtime files are untouched.

Usage:
  python test_voice_and_tape.py
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
import py_compile
import tempfile
import unittest

import numpy as np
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

    def test_6_multi_symbol_tape_and_received_utc(self):
        with tempfile.TemporaryDirectory() as td:
            rec = LiveTapeRecorder(Path(td))
            ts = "2026-12-21T15:04:00Z"
            # CopilotStreamer sends "symbol" (not "sym"); all 3 MUST be archived separately
            for sym, px in [("NQ", 25000.0), ("ES", 6000.0), ("YM", 44000.0)]:
                rec.record_1m_bar({
                    "symbol": sym, "bar_end_utc": ts,
                    "o": px, "h": px + 2, "l": px - 2, "c": px + 1, "v": 100,
                })
            # Duplicate ES bar at same timestamp MUST be deduped
            rec.record_1m_bar({
                "symbol": "ES", "bar_end_utc": ts,
                "o": 6000.0, "h": 6002.0, "l": 5998.0, "c": 6001.0, "v": 100,
            })
            rec.record_1m_features(
                pd.Timestamp("2026-12-21 10:04:00-05:00"),
                {"atr_14": 22.5},
                {"dominant": "CHOP"},
                sync_meta={"sync_wait_ms": 42.0, "es_aligned": True, "ym_aligned": True, "reason": "aligned"},
            )
            tape = load_day_tape(Path(td), "2026-12-21")
            b1m = tape["bars_1m"]
            self.assertEqual(len(b1m), 3)
            self.assertEqual(list(b1m["symbol"]), ["NQ", "ES", "YM"])
            self.assertTrue(all(isinstance(v, str) and len(v) >= 20 for v in b1m["received_utc"]))
            f1m = tape["features_1m"]
            self.assertEqual(len(f1m), 1)
            self.assertEqual(f1m.iloc[0]["sync"]["reason"], "aligned")

    def test_7_async_es_ym_sync_micro_barrier(self):
        import copilot_server as cs

        def _make_bar(sym: str, ts_utc: str, px: float, dlt: float) -> dict:
            return {
                "symbol": sym, "bar_end_utc": ts_utc,
                "o": px, "h": px + 3.0, "l": px - 3.0, "c": px + 1.0, "v": 100,
                "vol_1m": 100, "delta_1m": dlt * 100, "delta_ratio_1m": dlt, "ntr_1m": 50,
                "avg_sz_1m": 2.0, "large_ntr_1m": 2, "spread_mean_1m": 0.25, "spread_max_1m": 0.5,
                "active_secs_1m": 50, "delta_1s_std": 2.0, "max_abs_delta_1s": 5.0,
                "pos_delta_sec_ratio": 0.5, "dlt_ratio_5s": dlt, "ntr_5s": 10,
                "dlt_ratio_15s": dlt, "ntr_15s": 20, "large_ntr_15s": 1, "spread_15s": 0.25,
                "dlt_ratio_30s": dlt, "ntr_30s": 30,
            }

        async def _run_cases():
            eng = LiveFeatureEngine()
            t0 = pd.Timestamp("2026-12-21 14:00:00Z")
            # Warmup 40 aligned bars (prior minute has delta = -0.50 on ES/YM)
            for i in range(40):
                ts_s = (t0 + pd.Timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
                eng.append_live_bar(_make_bar("NQ", ts_s, 25000.0 + i, 0.10))
                eng.append_live_bar(_make_bar("ES", ts_s, 6000.0 + i * 0.25, -0.50))
                eng.append_live_bar(_make_bar("YM", ts_s, 44000.0 + i * 2.0, -0.50))

            flushed: list[tuple[pd.DataFrame, dict]] = []

            async def _cb(row_df: pd.DataFrame, meta: dict):
                flushed.append((row_df, meta))

            coord = cs.LiveBarSyncCoordinator(eng, on_flush_cb=_cb, max_wait_sec=0.15)

            # Case A: NQ arrives FIRST for min 40, then ES (+20ms) & YM (+40ms) with delta = +0.77
            ts40 = (t0 + pd.Timedelta(minutes=40)).strftime("%Y-%m-%dT%H:%M:%SZ")
            await coord.on_live_bar(_make_bar("NQ", ts40, 25040.0, 0.20))
            self.assertEqual(len(flushed), 0)  # Waiting cleanly for ES/YM
            await asyncio.sleep(0.02)
            await coord.on_live_bar(_make_bar("ES", ts40, 6010.0, 0.77))
            self.assertEqual(len(flushed), 0)  # Still waiting for YM
            await asyncio.sleep(0.02)
            await coord.on_live_bar(_make_bar("YM", ts40, 44080.0, 0.88))
            await coord.drain()
            self.assertEqual(len(flushed), 1)
            df40, m40 = flushed[-1]
            self.assertEqual(m40["reason"], "aligned")
            self.assertTrue(m40["es_aligned"] and m40["ym_aligned"])
            self.assertLess(m40["sync_wait_ms"], 140.0)
            self.assertGreaterEqual(m40["compute_ms"], 0.0)
            # Crucial: same-minute ES (+0.77) & YM (+0.88) attached — NOT stale -0.50!
            self.assertAlmostEqual(float(df40.iloc[0]["es_m_delta_ratio_1m"]), 0.77, places=6)
            self.assertAlmostEqual(float(df40.iloc[0]["ym_m_delta_ratio_1m"]), 0.88, places=6)

            # Case B: Fast path (ES & YM arrive BEFORE NQ for min 41 -> 0ms immediate)
            ts41 = (t0 + pd.Timedelta(minutes=41)).strftime("%Y-%m-%dT%H:%M:%SZ")
            await coord.on_live_bar(_make_bar("ES", ts41, 6011.0, 0.33))
            await coord.on_live_bar(_make_bar("YM", ts41, 44082.0, 0.44))
            await coord.on_live_bar(_make_bar("NQ", ts41, 25041.0, 0.25))
            await coord.drain()
            self.assertEqual(len(flushed), 2)
            df41, m41 = flushed[-1]
            self.assertEqual(m41["reason"], "immediate")
            self.assertEqual(m41["sync_wait_ms"], 0.0)
            self.assertAlmostEqual(float(df41.iloc[0]["es_m_delta_ratio_1m"]), 0.33, places=6)

            # Case C: Thin pre-market fallback (YM missing -> flushes after 150ms timeout)
            ts42 = (t0 + pd.Timedelta(minutes=42)).strftime("%Y-%m-%dT%H:%M:%SZ")
            await coord.on_live_bar(_make_bar("NQ", ts42, 25042.0, 0.15))
            await coord.on_live_bar(_make_bar("ES", ts42, 6012.0, 0.55))
            await asyncio.sleep(0.22)
            await coord.drain()
            self.assertEqual(len(flushed), 3)
            _, m42 = flushed[-1]
            self.assertEqual(m42["reason"], "timeout")
            self.assertTrue(m42["es_aligned"])
            self.assertFalse(m42["ym_aligned"])

            # Case D: Back-to-back NQ burst flushes older bar strictly before newer bar
            ts43 = (t0 + pd.Timedelta(minutes=43)).strftime("%Y-%m-%dT%H:%M:%SZ")
            ts44 = (t0 + pd.Timedelta(minutes=44)).strftime("%Y-%m-%dT%H:%M:%SZ")
            await coord.on_live_bar(_make_bar("NQ", ts43, 25043.0, 0.11))
            await coord.on_live_bar(_make_bar("NQ", ts44, 25044.0, 0.12))
            await coord.drain()
            self.assertEqual(len(flushed), 4)
            df43, m43 = flushed[-1]
            self.assertEqual(m43["reason"], "next_nq_arrived")
            self.assertEqual(pd.Timestamp(df43.iloc[0]["bar_end_et"]).minute, 43)
            coord.cancel()

        asyncio.run(_run_cases())

    def test_8_streamer_auto_contract_syntax(self):
        cs_txt = (Path(__file__).resolve().parent / "nt8" / "CopilotStreamer.cs").read_text(encoding="utf-8")
        self.assertEqual(cs_txt.count("{"), cs_txt.count("}"))
        self.assertIn('EsSymbol = "AUTO";', cs_txt)
        self.assertIn('YmSymbol = "AUTO";', cs_txt)
        self.assertIn("ResolveSecondarySymbol", cs_txt)

    def test_9_production_import_boundary_guard(self):
        r"""Ensure NO production module or `features/` file imports from research/training scripts."""
        base = Path(__file__).resolve().parent
        prod_files = [
            base / "copilot_server.py",
            base / "live_feature_engine.py",
            base / "live_1s_engine.py",
            base / "pivot_retest_features.py",
            base / "short_mr_v2_features.py",
            base / "intraday_levels.py",
            base / "analytics_engine.py",
            base / "feedback_store.py",
            base / "weekly_audit.py",
            base / "specialist_registry.py",
            base / "risk_sizer.py",
            base / "live_tape.py",
            base / "news_calendar.py",
            base / "news_wire.py",
            base / "voice_journal.py",
            base / "features" / "__init__.py",
            base / "features" / "core.py",
            base / "features" / "indicators.py",
            base / "features" / "triggers.py",
        ]
        forbidden_prefixes = ("train_", "optimize_", "validate_", "research_", "promote_")
        violations = []
        for path in prod_files:
            py_compile.compile(str(path), doraise=True)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(forbidden_prefixes):
                    violations.append(f"{path.name}: from {node.module} import ...")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(forbidden_prefixes):
                            violations.append(f"{path.name}: import {alias.name}")
        self.assertEqual(violations, [], f"Production imports research scripts:\n" + "\n".join(violations))

    def test_10_shared_indicator_parity_across_etl_1m_and_1s(self):
        r"""Verify exact ATR, EMA, and VWAP parity across ETL, 1m engine, and 1s engine."""
        from etl_1min import add_globex_vwap_and_atr, add_mtf_emas
        from live_1s_engine import Live1sSpecialistEngine
        from live_feature_engine import _compute_symbol_base_indicators

        # Build 120 realistic 1m NQ bars spanning 2 hours
        idx = pd.date_range("2026-12-16 09:00", periods=120, freq="1min", tz="America/New_York")
        rng = np.random.default_rng(42)
        close = 25000.0 + np.cumsum(rng.normal(0.0, 4.0, size=len(idx)))
        high = close + rng.uniform(1.0, 6.0, size=len(idx))
        low = close - rng.uniform(1.0, 6.0, size=len(idx))
        open_ = np.r_[close[0], close[:-1]]
        vol = rng.integers(100, 1500, size=len(idx)).astype(float)

        raw = pd.DataFrame({
            "bar_end_et": idx,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        })

        etl_df = add_globex_vwap_and_atr(add_mtf_emas(raw.copy()))
        live_df = _compute_symbol_base_indicators(raw.copy(), is_nq=True)

        # After the first 5m boundary (bar 5+), ETL and 1m engine must match bit-for-bit
        for col in ("atr_14", "ema9_1m", "ema20_1m", "ema9_2m", "ema20_2m", "ema9_5m", "ema20_5m", "vwap", "vwap_std"):
            diff = float(np.max(np.abs(etl_df[col].iloc[5:].to_numpy() - live_df[col].iloc[5:].to_numpy())))
            self.assertLess(diff, 1e-12, f"ETL vs 1m mismatch on {col}: {diff}")

        # Verify 1s engine update_1m_context matches 1m & ETL bit-for-bit on latest bar
        dummy_bundle = {
            "config": {},
            "specialists_1s": {
                "short_ema9_pb_1s": {
                    "title": "Test", "side": "SHORT", "tier": "LIVE", "note": "",
                    "stop_atr": 1.0, "target_atr": 1.5, "thr_alert": 0.5, "thr_a_plus": 0.6,
                    "features": ["atr_14"], "model": None,
                }
            },
        }
        eng_1s = Live1sSpecialistEngine(dummy_bundle)
        row_df = pd.DataFrame([{"bar_end_et": idx[-1]}])
        eng_1s.update_1m_context(raw.to_dict("records"), row_df)
        self.assertIsNotNone(eng_1s.ctx)
        self.assertLess(abs(eng_1s.ctx["atr_14"] - float(live_df["atr_14"].iloc[-1])), 1e-12)
        self.assertLess(abs(eng_1s.ctx["ema9_1m"] - float(live_df["ema9_1m"].iloc[-1])), 1e-12)
        self.assertLess(abs(eng_1s.ctx["ema9_5m"] - float(live_df["ema9_5m"].iloc[-1])), 1e-12)
        self.assertLess(abs(eng_1s.ctx["vwap_std"] - float(live_df["vwap_std"].iloc[-1])), 1e-12)

        # Verify tiny-range (< 0.25) bars do NOT distort raw atr_14 in 1s engine, yet ratios stay finite
        tiny = pd.DataFrame({
            "bar_end_et": idx[:50],
            "open": np.full(50, 25000.0),
            "high": np.full(50, 25000.05),
            "low": np.full(50, 25000.0),
            "close": np.full(50, 25000.02),
            "volume": np.full(50, 10.0),
        })
        live_tiny = _compute_symbol_base_indicators(tiny.copy(), is_nq=True)
        eng_1s.update_1m_context(tiny.to_dict("records"), pd.DataFrame([{"bar_end_et": idx[49]}]))
        self.assertLess(abs(eng_1s.ctx["atr_14"] - float(live_tiny["atr_14"].iloc[-1])), 1e-12)
        self.assertLess(eng_1s.ctx["atr_14"], 0.25)
        self.assertTrue(np.isfinite(eng_1s.ctx["ema_spread_1m_atr"]))
        self.assertTrue(np.isfinite(eng_1s.ctx["ema_spread_5m_atr"]))

    def test_11_nonblocking_1m_offload_shared_nq_parity_and_ordering(self):
        r"""Verify off-loop 1m worker does not block 1s ticks, preserves FIFO order, and matches shared-NQ 1s context bit-for-bit."""
        import time
        from unittest.mock import patch
        import copilot_server as cs
        from live_1s_engine import Live1sSpecialistEngine
        from live_feature_engine import build_feature_row_from_snapshots

        def _make_bar(sym: str, ts_utc: str, px: float) -> dict:
            return {
                "symbol": sym, "bar_end_utc": ts_utc,
                "o": px, "h": px + 4.0, "l": px - 4.0, "c": px + 1.0, "v": 250,
                "vol_1m": 250, "delta_1m": 25.0, "delta_ratio_1m": 0.10, "ntr_1m": 60,
                "avg_sz_1m": 2.0, "large_ntr_1m": 2, "spread_mean_1m": 0.25, "spread_max_1m": 0.5,
                "active_secs_1m": 55, "delta_1s_std": 2.0, "max_abs_delta_1s": 5.0,
                "pos_delta_sec_ratio": 0.55, "dlt_ratio_5s": 0.1, "ntr_5s": 10,
                "dlt_ratio_15s": 0.1, "ntr_15s": 20, "large_ntr_15s": 1, "spread_15s": 0.25,
                "dlt_ratio_30s": 0.1, "ntr_30s": 30,
            }

        # 1. Shared-NQ context snapshot must match raw-bars context snapshot bit-for-bit
        eng = LiveFeatureEngine()
        t0 = pd.Timestamp("2026-12-21 14:00:00Z")
        for i in range(60):
            ts_s = (t0 + pd.Timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
            eng.append_live_bar(_make_bar("NQ", ts_s, 25000.0 + i * 1.5))
            eng.append_live_bar(_make_bar("ES", ts_s, 6000.0 + i * 0.25))
            eng.append_live_bar(_make_bar("YM", ts_s, 44000.0 + i * 2.0))

        snaps = eng.snapshot_buffers()
        row_df, nq_base = build_feature_row_from_snapshots(snaps["NQ"], snaps["ES"], snaps["YM"], return_nq_df=True)
        dummy_bundle = {
            "config": {},
            "specialists_1s": {
                "short_ema9_pb_1s": {
                    "title": "Test", "side": "SHORT", "tier": "LIVE", "note": "",
                    "stop_atr": 1.0, "target_atr": 1.5, "thr_alert": 0.5, "thr_a_plus": 0.6,
                    "features": ["atr_14"], "model": None,
                }
            },
        }
        eng_1s = Live1sSpecialistEngine(dummy_bundle)
        ctx_raw = eng_1s.compute_1m_context_snapshot(snaps["NQ"], row_df, nq_base_df=None)
        ctx_reused = eng_1s.compute_1m_context_snapshot(snaps["NQ"], row_df, nq_base_df=nq_base)
        self.assertIsNotNone(ctx_raw)
        self.assertIsNotNone(ctx_reused)
        self.assertEqual(set(ctx_raw.keys()), set(ctx_reused.keys()))
        for k, v_raw in ctx_raw.items():
            v_new = ctx_reused[k]
            if isinstance(v_raw, float):
                if np.isnan(v_raw) and np.isnan(v_new):
                    continue
                self.assertLess(abs(v_raw - v_new), 1e-12, f"Mismatch on ctx[{k}]: {v_raw} vs {v_new}")
            else:
                self.assertEqual(v_raw, v_new, f"Mismatch on ctx[{k}]")

        # 2. Verify non-blocking return & concurrent 1s ticks while slow 1m build runs off-loop + FIFO order
        orig_compute = cs._compute_live_1m_snapshot

        def _slow_compute(s, e1s):
            time.sleep(0.12)
            return orig_compute(s, e1s)

        async def _run_nonblocking():
            flushed_mins: list[int] = []
            flushed_metas: list[dict] = []

            async def _cb(rdf: pd.DataFrame, meta: dict):
                flushed_mins.append(pd.Timestamp(rdf.iloc[0]["bar_end_et"]).minute)
                flushed_metas.append(meta)

            coord = cs.LiveBarSyncCoordinator(
                eng, on_flush_cb=_cb, max_wait_sec=0.20, engine_1s=eng_1s, offload_to_thread=True
            )

            ticks_during_build = 0
            stop_ticks = False

            async def _sim_1s_receiver():
                nonlocal ticks_during_build
                while not stop_ticks:
                    await asyncio.sleep(0.015)
                    ticks_during_build += 1

            with patch.object(cs, "_compute_live_1m_snapshot", side_effect=_slow_compute):
                tick_task = asyncio.create_task(_sim_1s_receiver())

                # Enqueue minute 60 (aligned immediately) -> must return in < 30ms despite 120ms worker sleep
                ts60 = (t0 + pd.Timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
                await coord.on_live_bar(_make_bar("ES", ts60, 6020.0))
                await coord.on_live_bar(_make_bar("YM", ts60, 44120.0))
                t_call = time.perf_counter()
                await coord.on_live_bar(_make_bar("NQ", ts60, 25090.0))
                call_ms = (time.perf_counter() - t_call) * 1000.0
                self.assertLess(call_ms, 50.0, f"on_live_bar blocked event loop for {call_ms:.1f}ms")

                # Enqueue minute 61 immediately while minute 60 is still computing -> strict FIFO order
                ts61 = (t0 + pd.Timedelta(minutes=61)).strftime("%Y-%m-%dT%H:%M:%SZ")
                await coord.on_live_bar(_make_bar("ES", ts61, 6021.0))
                await coord.on_live_bar(_make_bar("YM", ts61, 44122.0))
                await coord.on_live_bar(_make_bar("NQ", ts61, 25095.0))

                await coord.drain()
                stop_ticks = True
                await tick_task
                coord.cancel()

            # Multiple simulated 1s frames ran on the event loop while the two 120ms 1m builds were in flight
            self.assertGreaterEqual(ticks_during_build, 6)
            self.assertEqual(flushed_mins, [0, 1])  # 15:00 then 15:01 in strict chronological order
            self.assertIsNotNone(eng_1s.ctx)
            self.assertTrue(all(m.get("compute_ms", 0.0) >= 100.0 for m in flushed_metas))

        asyncio.run(_run_nonblocking())


if __name__ == "__main__":
    unittest.main(verbosity=2)
