r"""
Verification Suite for Pillar 4: Weighted VETO Matcher & Read-Only Analytics
============================================================================

Runs strictly against temporary directories/files so live `data/live_alerts_log.csv`
and `data/feedback_episodes.jsonl` are never mutated.

Checks:
  1. Coefficient-weighted VETO matching, match_count, top_shared_features,
     preserved return keys, and non-linear (`coef_`-less) fallback.
  2. Atomic outcome backfill on `AlertTracker.update_on_bar()` (`SL HIT`) and
     `close_remaining_eod()` (`EOD`) with zero duplicate JSONL rows.
  3. `analytics_engine.py` scorecard math (`ev_r`, `profit_factor`, `rolling_20_ev_r`,
     `est_pnl_usd`, `saved_r`), status badges (`READY FOR PROMOTION REVIEW`,
     `DRIFT WARNING`, `COLLECTING`, `KEEP SHADOW`, `WARMING UP`, `HEALTHY`),
     time-of-day buckets, lookback/tier filters, equity curve, and empty/missing files.
  4. FastAPI `GET /api/analytics` and `GET /analytics`, `py_compile`, and
     `node --check` on `analytics.html` and `dashboard.html` scripts.

Usage:
  python test_pillar4_analytics.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import py_compile
import re
import subprocess
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import analytics_engine as ae
import copilot_server as cs
from feedback_store import FeedbackStore, format_feature_label


class _NoCoefEstimator(BaseEstimator, ClassifierMixin):
    r"""Minimal tree-like dummy classifier without `coef_` for fallback testing."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


class TestPillar4Analytics(unittest.TestCase):
    def test_1_weighted_veto_matching_and_nonlinear_fallback(self):
        feats = ["vwap_z"] + [f"noise_{i}" for i in range(1, 10)]
        rng = np.random.RandomState(42)
        X_fit = pd.DataFrame(rng.randn(80, 10), columns=feats)
        y_fit = (X_fit["vwap_z"] > 0).astype(int)

        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression()),
        ])
        pipe.fit(X_fit, y_fit)
        # Override coef_ cleanly: feature 0 has huge weight, features 1..9 have zero weight
        pipe.named_steps["clf"].coef_ = np.array([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        spec = {"model": pipe, "features": feats}

        with tempfile.TemporaryDirectory() as td:
            fb_path = Path(td) / "feedback_episodes.jsonl"
            store = FeedbackStore(fb_path)

            # Query: feature 0 = +3.0, features 1..9 = +2.0
            cur = {"vwap_z": 3.0, **{f"noise_{i}": 2.0 for i in range(1, 10)}}
            X_cur = pd.DataFrame([[cur[f] for f in feats]], columns=feats)

            # Episode A: matches ONLY on noisy features 1..9, OPPOSITE on key feature 0
            ep_noise = {
                "alert_id": 1,
                "trading_day": "2026-12-01",
                "time_et": "09:40:00",
                "spec_key": "short_fb_stop1.0",
                "vote": "VETO",
                "tag": "NoiseOnly",
                "note": "Matched noisy cols only",
                "outcome": "TP HIT",
                "net_r": 1.9,
                "features": {"vwap_z": -3.0, **{f"noise_{i}": 2.0 for i in range(1, 10)}},
            }
            # Episode B: matches on key feature 0, OPPOSITE on all 9 noisy features
            ep_signal = {
                "alert_id": 2,
                "trading_day": "2026-12-02",
                "time_et": "10:15:00",
                "spec_key": "short_fb_stop1.0",
                "vote": "VETO",
                "tag": "Bear EMA Stack",
                "note": "Key feature match",
                "outcome": "SL HIT",
                "net_r": -1.01,
                "features": {"vwap_z": 3.0, **{f"noise_{i}": -2.0 for i in range(1, 10)}},
            }
            # Episode C: second matching key-feature veto to test match_count == 2
            ep_signal_2 = {
                "alert_id": 3,
                "trading_day": "2026-12-03",
                "time_et": "10:20:00",
                "spec_key": "short_fb_stop1.0",
                "vote": "VETO",
                "tag": "Fake-Out",
                "note": "Second match",
                "outcome": "SL HIT",
                "net_r": -1.02,
                "features": {"vwap_z": 2.5, **{f"noise_{i}": -1.5 for i in range(1, 10)}},
            }

            # With only ep_noise, weighted cosine sim is -1.0 -> must NOT match
            store.save_episode(ep_noise)
            self.assertIsNone(store.find_veto_match("short_fb_stop1.0", spec, X_cur, min_sim=0.72))

            # Add ep_signal and ep_signal_2 -> must match ep_signal with ~100% sim, match_count == 2
            store.save_episode(ep_signal)
            store.save_episode(ep_signal_2)
            match = store.find_veto_match("short_fb_stop1.0", spec, X_cur, min_sim=0.72)
            self.assertIsNotNone(match)
            self.assertGreaterEqual(match["similarity"], 99.0)
            self.assertEqual(match["tag"], "Bear EMA Stack")
            self.assertEqual(match["note"], "Key feature match")
            self.assertEqual(match["ref_time"], "2026-12-02 10:15:00")
            self.assertEqual(match["ref_outcome"], "SL HIT")
            self.assertEqual(match["match_count"], 2)
            self.assertEqual(match["top_shared_features"], [format_feature_label("vwap_z")])

            # Non-linear (coef_-less) fallback: uniform weights -> ep_noise (9/10 matching dims) wins
            tree_pipe = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", _NoCoefEstimator()),
            ])
            tree_pipe.fit(X_fit, y_fit)
            tree_spec = {"model": tree_pipe, "features": feats}
            m_tree = store.find_veto_match("short_fb_stop1.0", tree_spec, X_cur, min_sim=0.50)
            self.assertIsNotNone(m_tree)
            self.assertEqual(m_tree["tag"], "NoiseOnly")
            self.assertEqual(m_tree["match_count"], 1)
            self.assertEqual(len(m_tree["top_shared_features"]), 3)

    def test_2_atomic_outcome_backfill_on_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            fb_path = Path(td) / "feedback_episodes.jsonl"
            csv_path = Path(td) / "live_alerts_log.csv"
            store = FeedbackStore(fb_path)

            orig_csv = cs.ALERTS_CSV_PATH
            cs.ALERTS_CSV_PATH = csv_path
            try:
                tracker = cs.AlertTracker(
                    slippage_pts=0.50,
                    on_resolve_cb=lambda a: store.update_episode_outcome(
                        trading_day=str(a.get("trading_day", "")),
                        time_et=str(a.get("time_et", "")),
                        spec_key=str(a.get("spec_key", "")),
                        alert_id=a.get("id"),
                        outcome=str(a.get("status", "UNKNOWN")),
                        net_r=float(a.get("net_r", 0.0)),
                        net_pts=float(a.get("net_pts", 0.0)),
                    ),
                )

                # Register two OPEN LIVE_NT8 alerts
                a1 = tracker.register(
                    {
                        "mode": "LIVE_NT8",
                        "spec_key": "short_ema9_pb_1s",
                        "time_et": "09:45:12",
                        "trading_day": "2026-12-12",
                        "specialist": "Short EMA9 Pullback (1s)",
                        "side": "SHORT",
                        "tier": "LIVE",
                        "grade": "A+",
                        "pct_rank": 91.2,
                        "entry_px": 25000.0,
                        "stop_px": 25020.0,
                        "tgt_px": 24970.0,
                        "stop_atr": 1.0,
                        "target_atr": 1.5,
                        "horizon_bars": 20,
                        "atr_14": 20.0,
                        "regime": "TREND DOWN",
                    },
                    feature_snapshot={"dlt_5s": -0.35},
                )
                a2 = tracker.register(
                    {
                        "mode": "LIVE_NT8",
                        "spec_key": "long_mr_stop1.5",
                        "time_et": "15:55:00",
                        "trading_day": "2026-12-12",
                        "specialist": "Long VWAP Mean-Rev",
                        "side": "LONG",
                        "tier": "CONDITIONAL",
                        "grade": "A+",
                        "pct_rank": 90.0,
                        "entry_px": 25000.0,
                        "stop_px": 24970.0,
                        "tgt_px": 25040.0,
                        "stop_atr": 1.5,
                        "target_atr": 2.0,
                        "horizon_bars": 15,
                        "atr_14": 20.0,
                        "regime": "CHOP",
                    },
                    feature_snapshot={"vwap_z": -1.8},
                )

                # User votes while both alerts are OPEN
                store.save_episode({
                    "alert_id": a1["id"],
                    "trading_day": "2026-12-12",
                    "time_et": "09:45:12",
                    "spec_key": "short_ema9_pb_1s",
                    "specialist": "Short EMA9 Pullback (1s)",
                    "side": "SHORT",
                    "pct_rank": 91.2,
                    "outcome": "OPEN",
                    "net_r": 0.0,
                    "vote": "VETO",
                    "tag": "Fake-Out",
                    "note": "Chasing into support",
                    "features": {"dlt_5s": -0.35},
                })
                store.save_episode({
                    "alert_id": a2["id"],
                    "trading_day": "2026-12-12",
                    "time_et": "15:55:00",
                    "spec_key": "long_mr_stop1.5",
                    "specialist": "Long VWAP Mean-Rev",
                    "side": "LONG",
                    "pct_rank": 90.0,
                    "outcome": "OPEN",
                    "net_r": 0.0,
                    "vote": "APPROVE",
                    "tag": "Clean Confluence",
                    "note": "Good bounce",
                    "features": {"vwap_z": -1.8},
                })

                # Bar hits a1's SL (high >= 25020), while a2 stays OPEN
                tracker.update_on_bar(high_px=25025.0, low_px=24995.0, close_px=25015.0, time_str="09:46:00")

                # Reload from disk and assert atomic in-place update with zero duplicates
                reloaded = FeedbackStore(fb_path)
                self.assertEqual(len(reloaded.episodes), 2)
                ep1 = next(e for e in reloaded.episodes if e["spec_key"] == "short_ema9_pb_1s")
                ep2 = next(e for e in reloaded.episodes if e["spec_key"] == "long_mr_stop1.5")
                self.assertEqual(ep1["outcome"], "SL HIT")
                self.assertAlmostEqual(ep1["net_r"], -1.025, places=3)
                self.assertAlmostEqual(ep1["net_pts"], -20.5, places=2)
                self.assertEqual(ep2["outcome"], "OPEN")

                # Close remaining EOD -> a2 should backfill to EOD
                tracker.close_remaining_eod(close_px=25015.0, time_str="16:00:00")
                reloaded2 = FeedbackStore(fb_path)
                self.assertEqual(len(reloaded2.episodes), 2)
                ep2_after = next(e for e in reloaded2.episodes if e["spec_key"] == "long_mr_stop1.5")
                self.assertEqual(ep2_after["outcome"], "EOD")
                self.assertGreater(ep2_after["net_r"], 0.0)
                self.assertAlmostEqual(ep2_after["net_pts"], 14.5, places=2)
            finally:
                cs.ALERTS_CSV_PATH = orig_csv

    def test_3_analytics_math_badges_buckets_and_empty_handling(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # A. Missing files handled gracefully
            empty_res = ae.compute_analytics(td_p / "missing.csv", td_p / "missing.jsonl")
            self.assertEqual(empty_res["meta"]["total_resolved_trades"], 0)
            self.assertEqual(empty_res["rollups"]["actionable"]["n"], 0)
            self.assertEqual(empty_res["feedback_audit"]["veto"]["saved_r"], 0.0)
            self.assertEqual(len(empty_res["specialists"]), len(ae.BASELINE_BENCHMARKS))
            self.assertEqual(len(empty_res["time_of_day"]), 4)

            # B. Synthetic CSV covering badges, rollups, est_pnl_usd, and time-of-day buckets
            csv_path = td_p / "live_alerts_log.csv"
            cols = [
                "trading_day", "time_et", "spec_key", "specialist", "side", "tier",
                "grade", "pct_rank", "entry_px", "stop_px", "tgt_px", "status",
                "exit_px", "exit_time_et", "net_r", "atr_14", "regime",
                "sizing_label", "sizing_qty", "actual_risk_usd",
            ]
            rows = []

            # 1) long_5m_ema9_dip_1s (SHADOW): 32 trades -> 20 wins (+1.6R), 12 losses (-1.0R)
            #    EV > 0, PF = 32/12 = 2.67 >= 1.15, Roll-20 EV > 0 -> READY FOR PROMOTION REVIEW
            for i in range(32):
                is_win = (i % 8) < 5  # 5 wins, 3 losses every 8 trades -> 20W / 12L
                rows.append({
                    "trading_day": f"2026-11-{(i % 20) + 1:02d}",
                    "time_et": "08:15:00" if i < 10 else ("09:45:00" if i < 20 else "11:30:00"),
                    "spec_key": "long_5m_ema9_dip_1s",
                    "specialist": "Long 5m-EMA9 Dip (1s)",
                    "side": "LONG",
                    "tier": "SHADOW",
                    "grade": "A+",
                    "pct_rank": 90.0,
                    "entry_px": 25000.0,
                    "stop_px": 24970.0,
                    "tgt_px": 25050.0,
                    "status": "TP HIT" if is_win else "SL HIT",
                    "exit_px": 25050.0 if is_win else 24970.0,
                    "exit_time_et": "08:30:00",
                    "net_r": 1.60 if is_win else -1.00,
                    "atr_14": 20.0,
                    "regime": "TREND UP",
                    "sizing_label": "8 MNQ ($480)",
                    "sizing_qty": 8,
                    "actual_risk_usd": 480.0,
                })

            # 2) short_fb_stop1.0 (LIVE): 22 trades, last 20 mostly SL -> rolling_20_ev_r < -0.15 -> DRIFT WARNING
            for i in range(22):
                is_win = i < 4  # 4 wins early (Dec 1-4), 18 consecutive losses (Dec 5-22)
                rows.append({
                    "trading_day": f"2026-12-{i + 1:02d}",
                    "time_et": "14:20:00" if i % 2 == 0 else "09:50:00",
                    "spec_key": "short_fb_stop1.0",
                    "specialist": "Short Fresh Break",
                    "side": "SHORT",
                    "tier": "LIVE",
                    "grade": "ALERT",
                    "pct_rank": 82.0,
                    "entry_px": 25000.0,
                    "stop_px": 25020.0,
                    "tgt_px": 24960.0,
                    "status": "TP HIT" if is_win else "SL HIT",
                    "exit_px": 24960.0 if is_win else 25020.0,
                    "exit_time_et": "14:30:00",
                    "net_r": 1.90 if is_win else -1.00,
                    "atr_14": 20.0,
                    "regime": "TREND DOWN",
                    "sizing_label": "10 MNQ ($500)",
                    "sizing_qty": 10,
                    "actual_risk_usd": 500.0 if i < 2 else "",
                })

            # 3) short_ema9_pb_1s (LIVE): 5 trades -> WARMING UP
            for i in range(5):
                rows.append({
                    "trading_day": "2026-12-10",
                    "time_et": "10:05:00",
                    "spec_key": "short_ema9_pb_1s",
                    "specialist": "Short EMA9 Pullback (1s)",
                    "side": "SHORT",
                    "tier": "LIVE",
                    "grade": "A+",
                    "pct_rank": 88.0,
                    "entry_px": 25000.0,
                    "stop_px": 25020.0,
                    "tgt_px": 24970.0,
                    "status": "TP HIT" if i < 3 else "SL HIT",
                    "exit_px": 24970.0 if i < 3 else 25020.0,
                    "exit_time_et": "10:12:00",
                    "net_r": 1.45 if i < 3 else -1.02,
                    "atr_14": 20.0,
                    "regime": "TREND DOWN",
                    "sizing_label": "10 MNQ ($400)",
                    "sizing_qty": 10,
                    "actual_risk_usd": 400.0,
                })

            # 4) long_mr_stop1.5 (CONDITIONAL): 16 trades, positive EV -> HEALTHY
            for i in range(16):
                is_win = (i % 2) == 0
                rows.append({
                    "trading_day": "2026-12-09",
                    "time_et": "12:15:00",
                    "spec_key": "long_mr_stop1.5",
                    "specialist": "Long VWAP Mean-Rev",
                    "side": "LONG",
                    "tier": "CONDITIONAL",
                    "grade": "A+",
                    "pct_rank": 90.0,
                    "entry_px": 25000.0,
                    "stop_px": 24970.0,
                    "tgt_px": 25040.0,
                    "status": "TP HIT" if is_win else "SL HIT",
                    "exit_px": 25040.0 if is_win else 24970.0,
                    "exit_time_et": "12:25:00",
                    "net_r": 1.30 if is_win else -1.00,
                    "atr_14": 20.0,
                    "regime": "CHOP",
                    "sizing_label": "",
                    "sizing_qty": "",
                    "actual_risk_usd": "",
                })

            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)

            # Feedback JSONL (resolved + 1 open episode)
            fb_path = td_p / "feedback_episodes.jsonl"
            eps = [
                {"trading_day": "2026-12-10", "time_et": "09:50:00", "spec_key": "short_fb_stop1.0", "vote": "VETO", "tag": "Fake-Out", "outcome": "SL HIT", "net_r": -1.02},
                {"trading_day": "2026-12-10", "time_et": "10:15:00", "spec_key": "short_fb_stop1.0", "vote": "VETO", "tag": "Fake-Out", "outcome": "SL HIT", "net_r": -1.01},
                {"trading_day": "2026-12-10", "time_et": "11:00:00", "spec_key": "long_mr_stop1.5", "vote": "VETO", "tag": "Bear EMA Stack", "outcome": "TP HIT", "net_r": 1.30},
                {"trading_day": "2026-12-10", "time_et": "12:00:00", "spec_key": "short_ema9_pb_1s", "vote": "APPROVE", "tag": "Clean Confluence", "outcome": "TP HIT", "net_r": 1.45},
                {"trading_day": "2026-12-10", "time_et": "13:00:00", "spec_key": "short_ema9_pb_1s", "vote": "VETO", "tag": "Fake-Out", "outcome": "OPEN", "net_r": 0.0},
            ]
            with fb_path.open("w", encoding="utf-8") as f:
                for e in eps:
                    f.write(json.dumps(e) + "\n")

            res = ae.compute_analytics(csv_path, fb_path)
            by_key = {s["spec_key"]: s for s in res["specialists"]}

            # Badges & key metrics
            s_l5 = by_key["long_5m_ema9_dip_1s"]
            self.assertEqual(s_l5["n"], 32)
            self.assertEqual(s_l5["status"], "READY FOR PROMOTION REVIEW")
            self.assertAlmostEqual(s_l5["profit_factor"], round((20 * 1.6) / 12.0, 2), places=2)
            self.assertAlmostEqual(s_l5["est_pnl_usd"], round(480.0 * (20 * 1.6 - 12.0), 2), places=2)

            s_fb = by_key["short_fb_stop1.0"]
            self.assertEqual(s_fb["status"], "DRIFT WARNING")
            self.assertLess(s_fb["rolling_20_ev_r"], -0.15)
            self.assertEqual(s_fb["max_consec_losses"], 18)

            self.assertEqual(by_key["short_ema9_pb_1s"]["status"], "WARMING UP")
            self.assertEqual(by_key["long_mr_stop1.5"]["status"], "HEALTHY")
            self.assertIsNone(by_key["long_mr_stop1.5"]["est_pnl_usd"])
            self.assertEqual(by_key["short_mr_stop1.5"]["status"], "COLLECTING (0/30)")

            # Feedback audit: VETO saved_r = -(-1.02 - 1.01 + 1.30) = +0.73
            fb = res["feedback_audit"]
            self.assertEqual(fb["open_episodes"], 1)
            self.assertEqual(fb["resolved_episodes"], 4)
            self.assertEqual(fb["veto"]["n"], 3)
            self.assertAlmostEqual(fb["veto"]["saved_r"], 0.73, places=2)
            self.assertEqual(fb["approve"]["n"], 1)
            self.assertAlmostEqual(fb["approve"]["net_r"], 1.45, places=2)
            fake_out_tag = next(t for t in fb["by_tag"] if t["tag"] == "Fake-Out" and t["vote"] == "VETO")
            self.assertAlmostEqual(fake_out_tag["saved_r"], 2.03, places=2)

            # Time-of-day buckets populated
            tod = {b["bucket"]: b for b in res["time_of_day"]}
            self.assertGreater(tod["Pre-Market (06:00-09:29)"]["n"], 0)
            self.assertGreater(tod["Open (09:30-10:29)"]["n"], 0)
            self.assertGreater(tod["Midday (10:30-13:59)"]["n"], 0)
            self.assertGreater(tod["Power Hour (14:00-16:00)"]["n"], 0)
            self.assertEqual(sum(b["n"] for b in res["time_of_day"]), 32 + 22 + 5 + 16)

            # Equity curve length & final cum_r matches rollup net_r
            eq_act = res["equity_curve"]["actionable"]
            eq_shd = res["equity_curve"]["shadow"]
            self.assertEqual(len(eq_act), 22 + 5 + 16)
            self.assertEqual(len(eq_shd), 32)
            self.assertAlmostEqual(eq_act[-1]["cum_r"], res["rollups"]["actionable"]["net_r"], places=1)
            self.assertAlmostEqual(eq_shd[-1]["cum_r"], res["rollups"]["shadow"]["net_r"], places=1)

            # Lookback filter (`days=5`) excludes November trades
            res_5d = ae.compute_analytics(csv_path, fb_path, days=5)
            self.assertEqual(res_5d["rollups"]["shadow"]["n"], 0)
            self.assertGreater(res_5d["rollups"]["actionable"]["n"], 0)

    def test_5_net_pts_math_session_stats_csv_migration_and_legacy_fallback(self):
        import shutil

        # 5a. Exact LONG and SHORT net_pts on OPEN, TP HIT, SL HIT, TIMEOUT, EOD (0.50 pt slippage)
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "live_alerts_log.csv"
            orig_csv = cs.ALERTS_CSV_PATH
            cs.ALERTS_CSV_PATH = csv_path
            try:
                tracker = cs.AlertTracker(slippage_pts=0.50)

                def _mk(spec_key, side, tier, entry, stop, tgt, horizon=5, mode="REPLAY", t_et="09:40:00"):
                    return tracker.register({
                        "mode": mode, "spec_key": spec_key, "time_et": t_et, "trading_day": "2026-12-12",
                        "specialist": spec_key, "side": side, "tier": tier, "grade": "A+", "pct_rank": 90.0,
                        "entry_px": entry, "stop_px": stop, "tgt_px": tgt,
                        "stop_atr": 1.0, "target_atr": 1.5, "horizon_bars": horizon, "atr_14": 20.0, "regime": "CHOP",
                    })

                a_long_tp = _mk("long_mr_stop1.5", "LONG", "CONDITIONAL", 25000.0, 24970.0, 25040.0, horizon=5)
                a_short_sl = _mk("short_fb_stop1.0", "SHORT", "LIVE", 25000.0, 25020.0, 24960.0, horizon=5)
                a_short_to = _mk("short_ema9_pb_1s", "SHORT", "LIVE", 25000.0, 25050.0, 24925.0, horizon=2)
                a_long_eod = _mk("long_mr_stop1.5", "LONG", "CONDITIONAL", 25000.0, 24940.0, 25100.0, horizon=10)
                a_shadow_tp = _mk("short_mr_stop1.5", "SHORT", "SHADOW", 25000.0, 25050.0, 24990.0, horizon=5)

                # Initialized to 0.0 on register
                self.assertEqual(a_long_tp["net_pts"], 0.0)

                # Bar 1: close=25010 -> LONG floating = +10 - 0.5 = +9.50; SHORT floating = -10 - 0.5 = -10.50
                #        a_shadow_tp hits TP (low=24985 <= 24990 -> +10 - 0.5 = +9.50, SHADOW excluded from live_net_pts)
                tracker.update_on_bar(high_px=25015.0, low_px=24985.0, close_px=25010.0, time_str="09:41:00")
                self.assertEqual(a_long_tp["status"], "OPEN")
                self.assertAlmostEqual(a_long_tp["net_pts"], 9.50, places=2)
                self.assertAlmostEqual(a_short_sl["net_pts"], -10.50, places=2)
                self.assertAlmostEqual(a_short_to["net_pts"], -10.50, places=2)
                self.assertEqual(a_shadow_tp["status"], "TP HIT")
                self.assertAlmostEqual(a_shadow_tp["net_pts"], 9.50, places=2)
                # Shadow TP + OPEN actionable alerts must NOT count toward live_net_pts
                self.assertEqual(tracker.get_session_stats()["live_net_pts"], 0.0)

                # Bar 2: high=25042, low=24990, close=25012
                #   - a_long_tp hits TP (25040 - 25000 - 0.5 = +39.50)
                #   - a_short_sl hits SL (25000 - 25020 - 0.5 = -20.50)
                #   - a_short_to hits TIMEOUT at close 25012 (25000 - 25012 - 0.5 = -12.50)
                #   - a_long_eod stays OPEN (25012 - 25000 - 0.5 = +11.50, excluded until closed)
                tracker.update_on_bar(high_px=25042.0, low_px=24990.0, close_px=25012.0, time_str="09:42:00")
                self.assertEqual(a_long_tp["status"], "TP HIT")
                self.assertAlmostEqual(a_long_tp["net_pts"], 39.50, places=2)
                self.assertEqual(a_short_sl["status"], "SL HIT")
                self.assertAlmostEqual(a_short_sl["net_pts"], -20.50, places=2)
                self.assertEqual(a_short_to["status"], "TIMEOUT")
                self.assertAlmostEqual(a_short_to["net_pts"], -12.50, places=2)
                self.assertEqual(a_long_eod["status"], "OPEN")
                self.assertAlmostEqual(a_long_eod["net_pts"], 11.50, places=2)
                # Closed actionable sum = 39.50 - 20.50 - 12.50 = +6.50
                self.assertAlmostEqual(tracker.get_session_stats()["live_net_pts"], 6.50, places=2)

                # EOD close at 25025 -> a_long_eod = 25025 - 25000 - 0.5 = +24.50
                tracker.close_remaining_eod(close_px=25025.0, time_str="16:00:00")
                self.assertEqual(a_long_eod["status"], "EOD")
                self.assertAlmostEqual(a_long_eod["net_pts"], 24.50, places=2)
                self.assertAlmostEqual(tracker.get_session_stats()["live_net_pts"], 31.00, places=2)

                # 5b. Atomic CSV migration on an isolated copy of the real legacy 17-col CSV
                real_csv = cs.BASE_DIR / "data" / "live_alerts_log.csv"
                shutil.copy2(real_csv, csv_path)
                with csv_path.open("r", encoding="utf-8") as rf:
                    orig_rows = list(csv.DictReader(rf))
                orig_count = len(orig_rows)

                a_live = _mk(
                    "short_ema9_pb_1s", "SHORT", "LIVE",
                    entry=26000.0, stop=26020.0, tgt=25970.0,
                    horizon=5, mode="LIVE_NT8", t_et="10:15:00",
                )
                tracker.update_on_bar(high_px=26005.0, low_px=25968.0, close_px=25975.0, time_str="10:16:00")
                self.assertEqual(a_live["status"], "TP HIT")
                self.assertAlmostEqual(a_live["net_pts"], 29.50, places=2)

                with csv_path.open("r", encoding="utf-8") as rf:
                    migrated_rows = list(csv.DictReader(rf))
                self.assertEqual(len(migrated_rows), orig_count + 1)
                self.assertIn("net_pts", migrated_rows[-1])
                self.assertEqual(migrated_rows[-1]["net_pts"], "29.5")
                self.assertEqual(migrated_rows[0]["net_pts"], "")  # legacy row preserved intact

                # 5c. Legacy fallback derivation in analytics_engine.py + feedback saved_pts/net_pts
                fb_path = Path(td) / "feedback_episodes.jsonl"
                # First legacy row in live_alerts_log.csv: 2026-12-11, 06:21:00, short_mr_stop1.5, SHORT, entry=26073.0, exit=26088.25 -> (26073 - 26088.25) - 0.50 = -15.75 pts
                with fb_path.open("w", encoding="utf-8") as wf:
                    wf.write(json.dumps({
                        "trading_day": "2026-12-11", "time_et": "06:21:00", "spec_key": "short_mr_stop1.5",
                        "vote": "VETO", "tag": "Fake-Out", "outcome": "TIMEOUT", "net_r": -0.631,
                    }) + "\n")
                    wf.write(json.dumps({
                        "trading_day": "2026-12-12", "time_et": "10:15:00", "spec_key": "short_ema9_pb_1s",
                        "vote": "APPROVE", "tag": "Clean Confluence", "outcome": "TP HIT", "net_r": 1.475,
                    }) + "\n")

                an = ae.compute_analytics(csv_path, fb_path)
                # Legacy row derived points should populate shadow & actionable net_pts/avg_pts & equity cum_pts
                self.assertNotEqual(an["rollups"]["shadow"]["net_pts"], 0.0)
                self.assertIsNotNone(an["rollups"]["shadow"]["avg_pts"])
                self.assertIsNotNone(an["rollups"]["actionable"]["avg_pts"])
                eq_act = an["equity_curve"]["actionable"]
                self.assertIn("cum_pts", eq_act[-1])
                self.assertAlmostEqual(eq_act[-1]["cum_pts"], an["rollups"]["actionable"]["net_pts"], places=2)
                # Feedback audit should resolve exact saved_pts (+15.75) from legacy CSV fallback and approve net_pts (+29.5)
                self.assertAlmostEqual(an["feedback_audit"]["veto"]["saved_pts"], 15.75, places=2)
                self.assertAlmostEqual(an["feedback_audit"]["approve"]["net_pts"], 29.50, places=2)
                # Time-of-day buckets include net_pts and avg_pts
                self.assertIn("net_pts", an["time_of_day"][0])
                self.assertIn("avg_pts", an["time_of_day"][0])
            finally:
                cs.ALERTS_CSV_PATH = orig_csv

    def test_6_day_rollover_1s_realtime_outcome_and_mae_mfe(self):
        from fastapi.testclient import TestClient

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "live_alerts_log.csv"
            orig_csv = cs.ALERTS_CSV_PATH
            orig_alerts = list(cs.state.tracker.alerts)
            orig_tday = cs.state.tracker.active_trading_day
            orig_next_id = cs.state.tracker.next_id
            cs.ALERTS_CSV_PATH = csv_path
            try:
                tracker = cs.AlertTracker(slippage_pts=0.50)

                # 6a. Real-time 1s MAE/MFE, TP1 milestone, TP HIT resolution & no double-log on 1m close
                a_short = tracker.register({
                    "mode": "LIVE_NT8", "spec_key": "short_ema9_pb_1s",
                    "time_et": "09:40:10", "trading_day": "2026-12-16",
                    "specialist": "Short EMA9 Pullback (1s)", "side": "SHORT", "tier": "LIVE",
                    "grade": "A+", "pct_rank": 90.0,
                    "entry_px": 25000.0, "stop_px": 25020.0, "tgt_px": 24970.0,
                    "stop_atr": 1.0, "target_atr": 1.5, "horizon_bars": 20, "atr_14": 20.0,
                    "regime": "TREND DOWN",
                })
                self.assertEqual(a_short["mfe_pts"], 0.0)
                self.assertEqual(a_short["mae_pts"], 0.0)

                # 1s tick 1: floating update only -> ticks=[a_short], milestones=[], bars_elapsed stays 0
                ms1, tk1 = tracker.update_on_1s_bar(25006.0, 24992.0, 24995.0, "09:40:11")
                self.assertEqual(len(ms1), 0)
                self.assertEqual(len(tk1), 1)
                self.assertEqual(a_short["status"], "OPEN")
                self.assertEqual(a_short["bars_elapsed"], 0)
                self.assertAlmostEqual(a_short["mfe_pts"], 8.0, places=2)
                self.assertAlmostEqual(a_short["mae_pts"], 6.0, places=2)
                self.assertAlmostEqual(a_short["mfe_r"], 0.40, places=2)
                self.assertAlmostEqual(a_short["mae_r"], 0.30, places=2)
                self.assertAlmostEqual(a_short["net_pts"], 4.50, places=2)

                # 1s tick 2: crosses TP1 (24980.0) -> milestone emitted immediately
                ms2, tk2 = tracker.update_on_1s_bar(24996.0, 24979.0, 24982.0, "09:40:12")
                self.assertEqual(len(ms2), 1)
                self.assertEqual(len(tk2), 0)
                self.assertTrue(a_short["tp1_hit"])
                self.assertEqual(a_short["tp1_time_et"], "09:40:12")
                self.assertEqual(a_short["status"], "OPEN")
                self.assertAlmostEqual(a_short["mfe_pts"], 21.0, places=2)
                self.assertAlmostEqual(a_short["mae_pts"], 6.0, places=2)

                # 1s tick 3: crosses TP (24970.0) with overshoot to 24965.0 -> resolves immediately & caps MFE at 30.0
                ms3, tk3 = tracker.update_on_1s_bar(24983.0, 24965.0, 24968.0, "09:40:13")
                self.assertEqual(len(ms3), 1)
                self.assertEqual(a_short["status"], "TP HIT")
                self.assertEqual(a_short["exit_px"], 24970.0)
                self.assertEqual(a_short["exit_time_et"], "09:40:13")
                self.assertAlmostEqual(a_short["net_pts"], 29.50, places=2)
                self.assertAlmostEqual(a_short["mfe_pts"], 30.0, places=2)
                self.assertAlmostEqual(a_short["mae_pts"], 6.0, places=2)
                self.assertAlmostEqual(a_short["mfe_r"], 1.50, places=2)

                # Subsequent 1m bar close must NOT double-resolve or double-log
                upd_1m = tracker.update_on_bar(25030.0, 24950.0, 24960.0, "09:41:00")
                self.assertEqual(len(upd_1m), 0)
                with csv_path.open("r", encoding="utf-8") as rf:
                    csv_rows = list(csv.DictReader(rf))
                self.assertEqual(len(csv_rows), 1)
                self.assertEqual(csv_rows[0]["mfe_pts"], "30.0")
                self.assertEqual(csv_rows[0]["mae_pts"], "6.0")

                # 6b. Conservative same-1s-bar SL + TP touch resolves as SL HIT and caps MAE at stop distance
                a_long = tracker.register({
                    "mode": "REPLAY", "spec_key": "long_mr_stop1.5",
                    "time_et": "09:42:00", "trading_day": "2026-12-16",
                    "specialist": "Long VWAP Mean-Rev", "side": "LONG", "tier": "CONDITIONAL",
                    "grade": "A+", "pct_rank": 90.0,
                    "entry_px": 25000.0, "stop_px": 24970.0, "tgt_px": 25040.0,
                    "stop_atr": 1.5, "target_atr": 2.0, "horizon_bars": 15, "atr_14": 20.0,
                    "regime": "CHOP",
                })
                tracker.update_on_1s_bar(25010.0, 24995.0, 25005.0, "09:42:01")
                self.assertAlmostEqual(a_long["mfe_pts"], 10.0, places=2)
                ms_sl, _ = tracker.update_on_1s_bar(25045.0, 24960.0, 24965.0, "09:42:02")
                self.assertEqual(len(ms_sl), 1)
                self.assertEqual(a_long["status"], "SL HIT")
                self.assertAlmostEqual(a_long["mae_pts"], 30.0, places=2)
                self.assertAlmostEqual(a_long["mfe_pts"], 10.0, places=2)

                # 6c. Prior-day rollover pruning + /ws/ui stale-day hiding
                self.assertFalse(tracker.prune_to_trading_day("2026-12-16"))
                self.assertEqual(len(tracker.alerts), 2)
                self.assertTrue(tracker.prune_to_trading_day("2026-12-17"))
                self.assertEqual(len(tracker.alerts), 0)
                self.assertEqual(tracker.active_trading_day, "2026-12-17")

                # Verify /ws/ui hides stale prior-day LIVE_NT8 alerts
                cs.state.tracker.reset()
                cs.state.tracker.register({
                    "mode": "LIVE_NT8", "spec_key": "short_fb_stop1.0",
                    "time_et": "14:00:00", "trading_day": "2020-01-01",
                    "specialist": "Short Fresh Break", "side": "SHORT", "tier": "LIVE",
                    "grade": "A+", "pct_rank": 90.0,
                    "entry_px": 25000.0, "stop_px": 25020.0, "tgt_px": 24960.0,
                    "stop_atr": 1.0, "target_atr": 2.0, "horizon_bars": 15, "atr_14": 20.0,
                    "regime": "TREND DOWN",
                })
                client = TestClient(cs.app)
                with client.websocket_connect("/ws/ui") as ws:
                    _st = ws.receive_json()
                    sync = ws.receive_json()
                    self.assertEqual(sync["type"], "session_sync")
                    self.assertEqual(sync["alerts"], [])
                    self.assertEqual(sync["session_stats"]["total_alerts"], 0)
            finally:
                cs.ALERTS_CSV_PATH = orig_csv
                cs.state.tracker.alerts = orig_alerts
                cs.state.tracker.active_trading_day = orig_tday
                cs.state.tracker.next_id = orig_next_id

    def test_4_fastapi_endpoints_py_compile_and_js_syntax(self):
        from fastapi.testclient import TestClient

        csv_before = cs.ALERTS_CSV_PATH.read_bytes() if cs.ALERTS_CSV_PATH.exists() else None
        fb_before = cs.FEEDBACK_LOG_PATH.read_bytes() if cs.FEEDBACK_LOG_PATH.exists() else None

        client = TestClient(cs.app)
        r_api = client.get("/api/analytics")
        self.assertEqual(r_api.status_code, 200)
        data = r_api.json()
        self.assertIn("rollups", data)
        self.assertIn("specialists", data)
        self.assertIn("feedback_audit", data)
        self.assertIn("time_of_day", data)
        self.assertIn("equity_curve", data)
        self.assertEqual(len(data["specialists"]), len(ae.BASELINE_BENCHMARKS))

        r_7d = client.get("/api/analytics?days=7&tier=SHADOW")
        self.assertEqual(r_7d.status_code, 200)
        self.assertEqual(r_7d.json()["filters"]["days"], 7)
        self.assertEqual(r_7d.json()["filters"]["tier"], "SHADOW")

        r_html = client.get("/analytics")
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("LIVE CALIBRATION", r_html.text)

        # Verify strictly read-only: live data files untouched byte-for-byte
        self.assertEqual(cs.ALERTS_CSV_PATH.read_bytes() if cs.ALERTS_CSV_PATH.exists() else None, csv_before)
        self.assertEqual(cs.FEEDBACK_LOG_PATH.read_bytes() if cs.FEEDBACK_LOG_PATH.exists() else None, fb_before)

        # py_compile check on modified/new Python modules
        for fname in ("feedback_store.py", "analytics_engine.py", "copilot_server.py"):
            py_compile.compile(str(cs.BASE_DIR / fname), doraise=True)

        # node --check on extracted <script> blocks in analytics.html & dashboard.html
        with tempfile.TemporaryDirectory() as td:
            for html_name in ("analytics.html", "dashboard.html"):
                html_text = (cs.BASE_DIR / html_name).read_text(encoding="utf-8")
                scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_text, flags=re.S | re.I)
                self.assertGreater(len(scripts), 0, f"No <script> found in {html_name}")
                js_path = Path(td) / f"{html_name}.js"
                js_path.write_text("\n\n".join(scripts), encoding="utf-8")
                proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"JS syntax error in {html_name}: {proc.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
