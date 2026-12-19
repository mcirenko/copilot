r"""
Feruza Pillar 2 — Fixed-Dollar Risk & Contract Sizer Verification Suite
=======================================================================

Tests:
  1. Exact CME math & floor guarantee (`actual_risk_usd <= budget_usd`) across
     ATR = 10, 25, 40, 60 and stop_atr = 1.0, 1.5.
  2. `OVER_RISK` guard (`qty == 0`, `over_risk == True`, never clamps to 1).
  3. Low-ATR cap (`ATR = 4`, `risk_usd = 500`, `max_mnq = 20`, `max_nq = 2`):
     `20 MNQ ($180) CAP` under `MNQ_ONLY` and `2 NQ ($180) CAP` under `AUTO`.
  4. `AUTO` mode switchover (`nq_actual_risk >= 0.80 * mnq_actual_risk`) and
     `MNQ_ONLY` / `NQ_ONLY` overrides.
  5. End-to-end 1m vs 1s parity, `/api/risk_config` persistence + WS broadcast
     + handshake, atomic legacy CSV migration, `CopilotOverlay.cs` regex
     contract, and `dashboard.html` JS syntax check.
  6. Bundle v1.2 regression check (`short_ema9_pb_1s` LIVE & `long_5m_ema9_dip_1s`
     SHADOW p85 / horizon_bars=30).

Usage:
  python test_risk_sizer.py
"""

import csv
import json
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import tempfile
import unittest

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd

import copilot_server as cs
from live_1s_engine import Live1sSpecialistEngine
from risk_sizer import (
    DEFAULT_RISK_CONFIG,
    compute_position_size,
    load_risk_config,
    save_risk_config,
)


class _NoNews:
    def is_in_blackout(self, _ts):
        return False, None


class _NoFeedback:
    def find_veto_match(self, *_args, **_kwargs):
        return None


class _AlwaysFireModel:
    def predict_proba(self, _X):
        return np.array([[0.05, 0.95]])


class TestRiskSizer(unittest.TestCase):

    def test_1_exact_cme_math_and_floor_guarantee(self):
        cfg = dict(DEFAULT_RISK_CONFIG, risk_usd=500.0, instrument_mode="AUTO")
        for atr in (10.0, 25.0, 40.0, 60.0):
            s10 = compute_position_size(1.0 * atr, "LIVE", cfg)
            s15 = compute_position_size(1.5 * atr, "LIVE", cfg)
            for s in (s10, s15):
                self.assertLessEqual(s["actual_risk_usd"], s["budget_usd"])
                self.assertFalse(s["over_risk"])
                self.assertGreaterEqual(s["qty"], 1)
            # 1.0 ATR and 1.5 ATR specialists must differ in effective stop & sizing
            self.assertNotEqual(s10["eff_stop_pts"], s15["eff_stop_pts"])
            self.assertNotEqual(s10["label"], s15["label"])

        # Exact manual check: ATR=25, stop_atr=1.0 -> eff_stop=25.5 -> MNQ=$51, NQ=$510 (>500) -> 9 MNQ ($459)
        s_25_10 = compute_position_size(25.0, "LIVE", cfg)
        self.assertEqual(s_25_10["instrument"], "MNQ")
        self.assertEqual(s_25_10["qty"], 9)
        self.assertEqual(s_25_10["actual_risk_usd"], 459.0)
        self.assertEqual(s_25_10["label"], "9 MNQ ($459)")

        # Same ATR=25, stop_atr=1.5 -> eff_stop=38.0 -> MNQ=$76 -> floor(500/76)=6 MNQ ($456)
        s_25_15 = compute_position_size(37.5, "LIVE", cfg)
        self.assertEqual(s_25_15["instrument"], "MNQ")
        self.assertEqual(s_25_15["qty"], 6)
        self.assertEqual(s_25_15["actual_risk_usd"], 456.0)
        self.assertEqual(s_25_15["label"], "6 MNQ ($456)")

    def test_2_over_risk_guard(self):
        cfg = dict(DEFAULT_RISK_CONFIG, risk_usd=100.0, instrument_mode="AUTO")
        s = compute_position_size(60.0, "LIVE", cfg)
        self.assertEqual(s["qty"], 0)
        self.assertTrue(s["over_risk"])
        self.assertFalse(s["capped"])
        self.assertEqual(s["actual_risk_usd"], 0.0)
        self.assertEqual(s["label"], "OVER RISK (1 MNQ = $121)")

        cfg_nq = dict(DEFAULT_RISK_CONFIG, risk_usd=400.0, instrument_mode="NQ_ONLY")
        s_nq = compute_position_size(25.0, "LIVE", cfg_nq)  # 1 NQ = 25.5 * 20 = $510 > $400
        self.assertEqual(s_nq["qty"], 0)
        self.assertTrue(s_nq["over_risk"])
        self.assertEqual(s_nq["instrument"], "NQ")
        self.assertEqual(s_nq["label"], "OVER RISK (1 NQ = $510)")

    def test_3_low_atr_cap_mnq_only_vs_auto(self):
        # Pre-Market ATR=4, eff_stop=4.5, risk_usd=500, max_mnq=20, max_nq=2
        cfg_mnq = dict(DEFAULT_RISK_CONFIG, risk_usd=500.0, instrument_mode="MNQ_ONLY", max_mnq=20, max_nq=2)
        s_mnq = compute_position_size(4.0, "LIVE", cfg_mnq)
        self.assertEqual(s_mnq["instrument"], "MNQ")
        self.assertEqual(s_mnq["qty"], 20)
        self.assertTrue(s_mnq["capped"])
        self.assertEqual(s_mnq["actual_risk_usd"], 180.0)
        self.assertEqual(s_mnq["label"], "20 MNQ ($180) CAP")

        # Under AUTO, both hit cap at $180 -> prefers 2 NQ CAP to save 20 micro commissions
        cfg_auto = dict(DEFAULT_RISK_CONFIG, risk_usd=500.0, instrument_mode="AUTO", max_mnq=20, max_nq=2)
        s_auto = compute_position_size(4.0, "LIVE", cfg_auto)
        self.assertEqual(s_auto["instrument"], "NQ")
        self.assertEqual(s_auto["qty"], 2)
        self.assertTrue(s_auto["capped"])
        self.assertEqual(s_auto["actual_risk_usd"], 180.0)
        self.assertEqual(s_auto["label"], "2 NQ ($180) CAP")

    def test_4_auto_mode_switchover_and_modes(self):
        cfg = dict(DEFAULT_RISK_CONFIG, risk_usd=500.0, instrument_mode="AUTO", auto_mini_efficiency=0.80)
        # stop_pts=20.0 -> eff=20.5 -> 1 NQ ($410) vs 12 MNQ ($492): 410/492 = 83.3% >= 80% -> NQ
        s_nq = compute_position_size(20.0, "LIVE", cfg)
        self.assertEqual(s_nq["instrument"], "NQ")
        self.assertEqual(s_nq["qty"], 1)
        self.assertEqual(s_nq["label"], "1 NQ ($410)")

        # stop_pts=15.0 -> eff=15.5 -> 1 NQ ($310) vs 16 MNQ ($496): 310/496 = 62.5% < 80% -> MNQ
        s_mnq = compute_position_size(15.0, "LIVE", cfg)
        self.assertEqual(s_mnq["instrument"], "MNQ")
        self.assertEqual(s_mnq["qty"], 16)
        self.assertEqual(s_mnq["label"], "16 MNQ ($496)")

        # MNQ_ONLY overrides NQ selection at stop_pts=20.0
        s_force_mnq = compute_position_size(20.0, "LIVE", dict(cfg, instrument_mode="MNQ_ONLY"))
        self.assertEqual(s_force_mnq["instrument"], "MNQ")
        self.assertEqual(s_force_mnq["qty"], 12)

        # NQ_ONLY overrides MNQ selection at stop_pts=15.0
        s_force_nq = compute_position_size(15.0, "LIVE", dict(cfg, instrument_mode="NQ_ONLY"))
        self.assertEqual(s_force_nq["instrument"], "NQ")
        self.assertEqual(s_force_nq["qty"], 1)

    def test_5_end_to_end_1m_1s_parity_api_csv_and_overlay(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            tmp_cfg_path = td_path / "risk_config.json"
            tmp_csv_path = td_path / "live_alerts_log.csv"

            orig_cfg_path = cs.RISK_CONFIG_PATH
            orig_cfg = dict(cs.state.risk_config)
            orig_csv = cs.ALERTS_CSV_PATH
            orig_tracker = cs.state.tracker
            orig_last_bar = cs.state.last_bar_payload
            orig_last_live = cs.state.last_live_payload
            try:
                cs.RISK_CONFIG_PATH = tmp_cfg_path
                cs.ALERTS_CSV_PATH = tmp_csv_path
                cs.state.risk_config = load_risk_config(tmp_cfg_path)
                cs.state.tracker = cs.AlertTracker(slippage_pts=0.50)

                # 5a. Build a synthetic 1m row for score_row() with ATR=20.0, close=21000.0
                row_data = {f: 0.0 for f in cs.state.bundle["required_features"]}
                row_data.update({
                    "bar_end_et": pd.Timestamp("2026-12-12 10:15:00-05:00"),
                    "trading_day": "2026-12-12",
                    "open": 21005.0, "high": 21010.0, "low": 20995.0, "close": 21000.0,
                    "atr_14": 20.0, "vwap": 21010.0, "vwap_std": 15.0, "vwap_z": -0.67,
                    "short_fb": False, "long_mr": False, "short_mr": False,
                })
                p1m = cs.score_row(pd.DataFrame([row_data]), mode="REPLAY")
                sz_1m_short_fb = p1m["specialists"]["short_fb_stop1.0"]["sizing_label"]
                sz_1m_long_mr = p1m["specialists"]["long_mr_stop1.5"]["sizing_label"]
                self.assertEqual(sz_1m_short_fb, "1 NQ ($410)")  # 1.0 * 20 = 20 pts
                self.assertEqual(sz_1m_long_mr, "8 MNQ ($488)")  # 1.5 * 20 = 30 pts -> eff 30.5 -> floor(500/61)=8

                # 5b. Run 1s engine on identical ATR=20.0, stop_atr=1.0 (short_ema9_pb_1s) -> MUST match 1m short_fb!
                spec_s = dict(cs.state.bundle["specialists_1s"]["short_ema9_pb_1s"])
                spec_s["model"] = _AlwaysFireModel()
                eng = Live1sSpecialistEngine({"config": cs.state.bundle["config"], "specialists_1s": {"short_ema9_pb_1s": spec_s}})
                eng.ctx = {
                    "trading_day": "2026-12-12", "atr_14": 20.0, "ema9_1m": 21000.0, "ema9_5m": 21020.0,
                    "bear_stack": 1, "is_transition_bear": 0.0, "bull_stack": 0, "bull_5m_trend": 0,
                    "room_to_support_atr": 3.0, "levels": {},
                }
                bar_1s = {
                    "sec_end_utc": "2026-12-12T15:15:10Z",
                    "o": 21001.0, "h": 21002.0, "l": 20999.0, "c": 21000.0,
                    "buy_v": 5.0, "sell_v": 25.0, "large_ntr": 1.0,
                }
                fired = eng.on_1s_bar(bar_1s, _NoNews(), cs.state.tracker, _NoFeedback(), risk_cfg=cs.state.risk_config)
                self.assertEqual(len(fired), 1)
                rec_1s, st_1s = fired[0]
                self.assertEqual(rec_1s["sizing_label"], sz_1m_short_fb)
                self.assertEqual(st_1s["sizing_label"], sz_1m_short_fb)

                # 5c. Verify CopilotOverlay.cs ExtractString regex on real serialized alert JSON
                raw_alert_json = json.dumps(rec_1s)
                m_sz = re.search(r'"sizing_label"\s*:\s*"([^"]*)"', raw_alert_json)
                self.assertIsNotNone(m_sz)
                self.assertEqual(m_sz.group(1), sz_1m_short_fb)

                # 5d. Verify GET/POST /api/risk_config, validation, persistence, WS handshake & live broadcast
                client = TestClient(cs.app)
                r_bad = client.post("/api/risk_config", json={"risk_usd": -50})
                self.assertEqual(r_bad.status_code, 400)
                r_bad_mode = client.post("/api/risk_config", json={"instrument_mode": "BOGUS"})
                self.assertEqual(r_bad_mode.status_code, 400)

                with client.websocket_connect("/ws/ui") as ws:
                    st_msg = ws.receive_json()
                    self.assertEqual(st_msg["type"], "status")
                    self.assertEqual(st_msg["risk_config"]["risk_usd"], 500.0)
                    _sync = ws.receive_json()  # session_sync for rec_1s

                    r_ok = client.post("/api/risk_config", json={"risk_usd": 300.0, "instrument_mode": "MNQ_ONLY"})
                    self.assertEqual(r_ok.status_code, 200)
                    d_ok = r_ok.json()
                    self.assertEqual(d_ok["risk_config"]["risk_usd"], 300.0)
                    self.assertEqual(d_ok["risk_config"]["instrument_mode"], "MNQ_ONLY")
                    # Instant recompute on live specialist cards
                    self.assertEqual(d_ok["specialists"]["short_fb_stop1.0"]["sizing_label"], "7 MNQ ($287)")
                    self.assertEqual(d_ok["specialists"]["long_mr_stop1.5"]["sizing_label"], "4 MNQ ($244)")

                    ws_upd = ws.receive_json()
                    self.assertEqual(ws_upd["type"], "risk_config_update")
                    self.assertEqual(ws_upd["risk_config"]["risk_usd"], 300.0)
                    self.assertEqual(ws_upd["ref_sizing_label"], "7 MNQ ($287)")

                # Persisted on disk and reloadable
                self.assertTrue(tmp_cfg_path.exists())
                reloaded_cfg = load_risk_config(tmp_cfg_path)
                self.assertEqual(reloaded_cfg["risk_usd"], 300.0)
                self.assertEqual(reloaded_cfg["instrument_mode"], "MNQ_ONLY")

                # Fired alert stays frozen at its entry-time sizing_label ("1 NQ ($410)")
                self.assertEqual(rec_1s["sizing_label"], "1 NQ ($410)")

                # 5e. Atomic legacy 17-column CSV migration preserving all existing rows
                real_csv = Path("data/live_alerts_log.csv")
                shutil.copy2(real_csv, tmp_csv_path)
                with tmp_csv_path.open("r", encoding="utf-8") as cf:
                    orig_count = sum(1 for _ in cf) - 1
                cs.state.tracker.update_on_1s_bar(
                    high_px=21025.0,
                    low_px=20998.0,
                    close_px=21022.0,
                    time_str="10:15:30",
                    sec_epoch=float(rec_1s["entry_epoch"]) + 20.0,
                )
                with tmp_csv_path.open("r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), orig_count + 1)
                self.assertIn("sizing_label", rows[-1])
                self.assertEqual(rows[-1]["sizing_label"], "1 NQ ($410)")
                self.assertEqual(rows[-1]["sizing_qty"], "1")
                self.assertEqual(rows[-1]["actual_risk_usd"], "410.0")
                # Historical rows preserved with blank new columns
                self.assertEqual(rows[0]["sizing_label"], "")
            finally:
                cs.RISK_CONFIG_PATH = orig_cfg_path
                cs.state.risk_config = orig_cfg
                cs.ALERTS_CSV_PATH = orig_csv
                cs.state.tracker = orig_tracker
                cs.state.last_bar_payload = orig_last_bar
                cs.state.last_live_payload = orig_last_live

        # 5f. Syntax checks on Python, C#, and Dashboard JS
        for fn in ("risk_sizer.py", "live_1s_engine.py", "copilot_server.py"):
            py_compile.compile(fn, doraise=True)
        ovl_txt = Path("nt8/CopilotOverlay.cs").read_text(encoding="utf-8")
        self.assertEqual(ovl_txt.count("{"), ovl_txt.count("}"))
        self.assertIn('ExtractString(objJson, "sizing_label", "")', ovl_txt)

        html = Path("dashboard.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
        self.assertEqual(len(scripts), 1)
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(scripts[0])
            js_path = tf.name
        try:
            res = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"JS syntax error:\n{res.stderr}")
        finally:
            Path(js_path).unlink(missing_ok=True)

    def test_6_bundle_v12_regression(self):
        bundle = joblib.load(Path("data/copilot_live_bundle.joblib"))
        self.assertIn(bundle["version"], ("v1.2", "v1.3", "v1.4"))
        s1 = bundle["specialists_1s"]

        short_spec = s1["short_ema9_pb_1s"]
        self.assertEqual(short_spec["tier"], "LIVE")
        self.assertAlmostEqual(float(short_spec["thr_alert"]), 0.5588, places=4)
        self.assertAlmostEqual(float(short_spec["thr_a_plus"]), 0.5746, places=4)

        long_spec = s1["long_5m_ema9_dip_1s"]
        self.assertEqual(long_spec["tier"], "SHADOW")
        self.assertEqual(long_spec["horizon_bars"], 30)
        self.assertTrue(long_spec.get("enforce_a_plus_only", False))
        self.assertAlmostEqual(float(long_spec["thr_alert"]), 0.5981, places=4)
        self.assertAlmostEqual(float(long_spec["thr_a_plus"]), 0.5981, places=4)
        self.assertEqual(len(long_spec["features"]), 39)


if __name__ == "__main__":
    unittest.main(verbosity=2)
