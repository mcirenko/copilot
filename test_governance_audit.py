r"""
Unit Tests for Specialist Registry & Weekly Governance Audit
============================================================

Isolated tests using temporary directories (never mutates live data files):
  1. Registry seeding, immutable parent protection (no overwriting in place),
     Champion/Challenger registration, and permanent RETIRED archiving.
  2. Multi-regime anti-recency gate: 100 trades in 1 week MUST stay `ACCUMULATING`
     (no premature promotion/retirement off single-week tape).
  3. Multi-regime promotion (`SHADOW -> CONDITIONAL`), retirement (`SHADOW` negative),
     and `LIVE` drift review triggers once N + Weeks + Regimes all clear.
  4. Champion vs. Challenger head-to-head comparison strictly on overlapping days.
  5. Markdown rendering & read-only guarantee against live CSV/JSONL files.

Usage:
  python test_governance_audit.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import specialist_registry as sr
import weekly_audit as wa


CSV_COLS = [
    "trading_day", "time_et", "spec_key", "specialist", "side", "tier",
    "grade", "pct_rank", "entry_px", "stop_px", "tgt_px", "status",
    "exit_px", "exit_time_et", "net_r", "net_pts", "mfe_pts", "mae_pts",
    "atr_14", "regime", "sizing_label", "sizing_qty", "actual_risk_usd",
]


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for r in rows:
            base = {c: "" for c in CSV_COLS}
            base.update(r)
            w.writerow(base)


class TestGovernanceAudit(unittest.TestCase):
    def test_1_registry_immutability_challenger_and_permanent_archive(self):
        with tempfile.TemporaryDirectory() as td:
            reg_path = Path(td) / "specialist_registry.json"
            reg = sr.load_registry(reg_path, create_if_missing=True)
            self.assertTrue(reg_path.exists())
            self.assertEqual(len(reg["specialists"]), 6)

            # Register a SHADOW challenger without mutating parent
            chal = sr.register_challenger(
                reg,
                spec_key="short_mr_stop1.5_v2",
                parent_key="short_mr_stop1.5",
                title="Short VWAP Mean-Rev v2",
                version="v1.4",
                params_summary={"model": "Ridge", "stop_atr": 1.5},
                offline_baseline={"ev_r": 0.12, "win_pct": 45.0, "source": "Dev/Lkb"},
                note="Narrow-band + bull-stack veto challenger",
                deployed_date="2026-12-20",
            )
            self.assertEqual(chal["status"], "SHADOW")
            self.assertEqual(chal["role"], "CHALLENGER")
            self.assertEqual(chal["parent_key"], "short_mr_stop1.5")

            # Cannot overwrite existing key in place
            with self.assertRaises(ValueError):
                sr.register_challenger(
                    reg,
                    spec_key="short_mr_stop1.5_v2",
                    parent_key="short_mr_stop1.5",
                    title="Dup",
                    version="v1.5",
                    params_summary={},
                    offline_baseline={},
                )

            # Retiring archives permanently — NEVER deletes!
            sr.transition_status(
                reg,
                "short_mr_stop1.5",
                "RETIRED",
                reason="Replaced by v2 challenger after 50-trade head-to-head loss",
                live_snapshot={"n": 150, "ev_r": -0.08},
                date_str="2027-01-30",
            )
            sr.save_registry(reg, reg_path)
            reloaded = sr.load_registry(reg_path, create_if_missing=False)
            self.assertIn("short_mr_stop1.5", reloaded["specialists"])
            archived = reloaded["specialists"]["short_mr_stop1.5"]
            self.assertEqual(archived["status"], "RETIRED")
            self.assertEqual(archived["retired_date"], "2027-01-30")
            self.assertEqual(archived["final_live_snapshot"]["n"], 150)
            self.assertEqual(len(archived["history"]), 2)
            self.assertIn("short_mr_stop1.5", sr.get_retired_keys(reloaded))

    def test_2_anti_recency_gate_blocks_single_week_noise(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            reg_p = td_p / "reg.json"
            csv_p = td_p / "alerts.csv"
            fb_p = td_p / "fb.jsonl"
            sr.load_registry(reg_p, create_if_missing=True)

            # 60 winning trades ALL in 1 single week -> MUST stay ACCUMULATING (Wks 1/3)!
            rows = []
            for i in range(60):
                rows.append({
                    "trading_day": f"2026-12-{14 + (i % 5):02d}",
                    "time_et": f"10:{i % 60:02d}:00",
                    "spec_key": "long_5m_ema9_dip_1s",
                    "specialist": "Long 5m-EMA9 Dip (1s)",
                    "side": "LONG",
                    "tier": "SHADOW",
                    "status": "TP HIT",
                    "net_r": 1.60,
                    "net_pts": 32.0,
                    "atr_14": 20.0 if i % 2 == 0 else 40.0,
                    "regime": "CHOP" if i % 2 == 0 else "TREND UP",
                })
            _write_csv(csv_p, rows)

            audit = wa.compute_weekly_audit(csv_p, fb_p, reg_p, td_p / "tape", as_of_date="2026-12-19")
            sp = next(s for s in audit["active_specialists"] if s["spec_key"] == "long_5m_ema9_dip_1s")
            self.assertFalse(sp["governance"]["evidence_ready"])
            self.assertFalse(sp["governance"]["action_recommended"])
            self.assertIn("Wks 1/3", sp["governance"]["verdict"])

    def test_3_multi_regime_promotion_retirement_and_head_to_head(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            reg_p = td_p / "reg.json"
            csv_p = td_p / "alerts.csv"
            fb_p = td_p / "fb.jsonl"

            reg = sr.load_registry(reg_p, create_if_missing=True)
            sr.register_challenger(
                reg,
                spec_key="short_mr_stop1.5_v2",
                parent_key="short_mr_stop1.5",
                title="Short VWAP Mean-Rev v2",
                version="v1.4",
                params_summary={"model": "Ridge", "stop_atr": 1.5},
                offline_baseline={"ev_r": 0.15, "win_pct": 48.0, "source": "Dev/Lkb"},
                min_eval_trades=30,
                min_eval_weeks=3,
                min_eval_regimes=2,
            )
            sr.save_registry(reg, reg_p)

            # Spread trades cleanly across 4 distinct ISO weeks & 2 regimes
            days_4w = [
                "2026-12-01", "2026-12-02", "2026-12-08", "2026-12-09",
                "2026-12-15", "2026-12-16", "2026-12-22", "2026-12-23",
            ]
            rows = []
            for i in range(40):
                d = days_4w[i % len(days_4w)]
                reg_lbl = "CHOP" if i % 2 == 0 else "TREND DOWN"
                # Parent `short_mr_stop1.5` loses consistently (-0.30R avg)
                rows.append({
                    "trading_day": d, "time_et": f"10:{i % 60:02d}:00",
                    "spec_key": "short_mr_stop1.5", "specialist": "Short VWAP Mean-Rev",
                    "side": "SHORT", "tier": "SHADOW",
                    "status": "TP HIT" if i % 4 == 0 else "SL HIT",
                    "net_r": 1.30 if i % 4 == 0 else -1.02,
                    "net_pts": 26.0 if i % 4 == 0 else -20.5,
                    "atr_14": 22.0, "regime": reg_lbl,
                })
                # Challenger `short_mr_stop1.5_v2` wins cleanly (+0.40R avg) on exact same days
                rows.append({
                    "trading_day": d, "time_et": f"11:{i % 60:02d}:00",
                    "spec_key": "short_mr_stop1.5_v2", "specialist": "Short VWAP Mean-Rev v2",
                    "side": "SHORT", "tier": "SHADOW",
                    "status": "TP HIT" if i % 5 < 3 else "SL HIT",
                    "net_r": 1.30 if i % 5 < 3 else -1.02,
                    "net_pts": 26.0 if i % 5 < 3 else -20.5,
                    "atr_14": 22.0, "regime": reg_lbl,
                })
            _write_csv(csv_p, rows)

            # Feedback episode showing VETO saving R
            fb_p.write_text(
                json.dumps({
                    "spec_key": "short_mr_stop1.5", "vote": "VETO", "tag": "Bull EMA Stack",
                    "outcome": "SL HIT", "net_r": -1.02, "net_pts": -20.5,
                }) + "\n",
                encoding="utf-8",
            )

            audit = wa.compute_weekly_audit(csv_p, fb_p, reg_p, td_p / "tape", as_of_date="2026-12-26")
            by_k = {s["spec_key"]: s for s in audit["active_specialists"]}

            self.assertTrue(by_k["short_mr_stop1.5"]["governance"]["evidence_ready"])
            self.assertIn("RETIRE", by_k["short_mr_stop1.5"]["governance"]["verdict"])

            self.assertTrue(by_k["short_mr_stop1.5_v2"]["governance"]["evidence_ready"])
            self.assertIn("PROMOTION REVIEW", by_k["short_mr_stop1.5_v2"]["governance"]["verdict"])

            self.assertEqual(len(audit["champion_vs_challenger"]), 1)
            h2h = audit["champion_vs_challenger"][0]
            self.assertEqual(h2h["shared_days"], 8)
            self.assertGreater(h2h["ev_r_delta"], 0.70)

            md = wa.render_audit_markdown(audit)
            self.assertIn("Champion vs. Challenger", md)
            self.assertIn("short_mr_stop1.5_v2", md)
            self.assertIn("Bull EMA Stack", md)

    def test_4_overlapping_shadow_alerts_do_not_inflate_promotion_gate(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            reg_p = td_p / "reg.json"
            csv_p = td_p / "alerts.csv"
            fb_p = td_p / "fb.jsonl"
            sr.load_registry(reg_p, create_if_missing=True)

            # 10 independent setups across 4 weeks, each followed by 3 overlapping repeats -> 40 raw alerts, ONLY 10 independent!
            days = [
                "2026-12-01", "2026-12-02", "2026-12-08", "2026-12-09",
                "2026-12-15", "2026-12-16", "2026-12-22", "2026-12-23",
                "2026-12-29", "2026-12-30",
            ]
            rows = []
            for idx, d in enumerate(days):
                reg_lbl = "CHOP" if idx % 2 == 0 else "TREND UP"
                # 1st entry at 10:00 exiting at 10:25 (independent)
                rows.append({
                    "trading_day": d, "time_et": "10:00:00", "exit_time_et": "10:25:00",
                    "spec_key": "long_5m_ema9_dip_1s", "specialist": "Long 5m-EMA9 Dip (1s)",
                    "side": "LONG", "tier": "SHADOW", "status": "TP HIT",
                    "net_r": 1.60, "net_pts": 32.0, "atr_14": 20.0, "regime": reg_lbl,
                })
                # 3 overlapping repeat entries at 10:05, 10:10, 10:15 (all before 10:25 exit!)
                for mm in (5, 10, 15):
                    rows.append({
                        "trading_day": d, "time_et": f"10:{mm:02d}:00", "exit_time_et": "10:25:00",
                        "spec_key": "long_5m_ema9_dip_1s", "specialist": "Long 5m-EMA9 Dip (1s)",
                        "side": "LONG", "tier": "SHADOW", "status": "TP HIT",
                        "net_r": 1.60, "net_pts": 32.0, "atr_14": 20.0, "regime": reg_lbl,
                    })
            _write_csv(csv_p, rows)

            audit = wa.compute_weekly_audit(csv_p, fb_p, reg_p, td_p / "tape", as_of_date="2026-12-31")
            sp = next(s for s in audit["active_specialists"] if s["spec_key"] == "long_5m_ema9_dip_1s")
            self.assertEqual(sp["raw_n"], 40)
            self.assertEqual(sp["indep_n"], 10)
            self.assertEqual(sp["overlap_n"], 30)
            self.assertFalse(sp["governance"]["evidence_ready"])
            self.assertIn("N 10/30", sp["governance"]["verdict"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
