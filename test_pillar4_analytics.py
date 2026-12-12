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
                self.assertEqual(ep2["outcome"], "OPEN")

                # Close remaining EOD -> a2 should backfill to EOD
                tracker.close_remaining_eod(close_px=25015.0, time_str="16:00:00")
                reloaded2 = FeedbackStore(fb_path)
                self.assertEqual(len(reloaded2.episodes), 2)
                ep2_after = next(e for e in reloaded2.episodes if e["spec_key"] == "long_mr_stop1.5")
                self.assertEqual(ep2_after["outcome"], "EOD")
                self.assertGreater(ep2_after["net_r"], 0.0)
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
            self.assertEqual(len(empty_res["specialists"]), 5)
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
        self.assertEqual(len(data["specialists"]), 5)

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
