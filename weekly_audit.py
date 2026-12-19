r"""
Feruza Weekly Read-Only Governance & Lifecycle Audit (`weekly_audit.py`)
========================================================================

Strictly READ-ONLY weekly diagnostic over:
  - `data/specialist_registry.json` (permanent lineage & retired archive)
  - `data/live_alerts_log.csv` (resolved live trades)
  - `data/feedback_episodes.jsonl` (human VETO / APPROVE outcomes)
  - `data/live_tape/` (optional daily live tape coverage for quarterly refits)

Core Anti-Overfit Principles:
  1. Never mutates production parameters, bundle weights, or specialist tiers.
  2. Never reacts to a single week's noise: requires ALL THREE evidence bars
     before recommending promotion, demotion, fine-tuning, or retirement:
       - Minimum resolved trade count (`min_eval_trades`, 30-40+)
       - Minimum distinct calendar weeks (`min_eval_weeks`, 3-4+)
       - Multi-regime coverage (`min_eval_regimes`, >=2 regimes with >=3 trades each)
  3. Reports `Ex-Top1-Day EV(R)` and a deterministic 90% bootstrap confidence
     interval on `EV(R)` to separate genuine edge/decay from normal variance.
  4. Compares Champion vs. Challenger pairs strictly on overlapping trading days.
  5. Preserves permanently archived `RETIRED` specialists in a dedicated Archive section.

Usage:
  python weekly_audit.py
  python weekly_audit.py --no-write
  python weekly_audit.py --out data/audits/custom_report.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from analytics_engine import (
    _compute_trade_stats,
    _load_alerts_csv,
    _load_feedback_jsonl,
    _parse_float,
    _parse_iso_date,
    partition_independent_trades,
)
from specialist_registry import (
    DEFAULT_REGISTRY_PATH,
    get_champion_challenger_pairs,
    load_registry,
)


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = BASE_DIR / "data" / "live_alerts_log.csv"
DEFAULT_FEEDBACK_PATH = BASE_DIR / "data" / "feedback_episodes.jsonl"
DEFAULT_TAPE_DIR = BASE_DIR / "data" / "live_tape"
DEFAULT_AUDITS_DIR = BASE_DIR / "data" / "audits"

MIN_TRADES_PER_REGIME_BUCKET = 3
BOOTSTRAP_ITERS = 2000


def _iso_week_key(day_str: str) -> tuple[int, int] | None:
    d = _parse_iso_date(day_str)
    if d is None:
        return None
    iso = d.isocalendar()
    return (int(iso.year), int(iso.week))


def _compute_ex_top1_day(trades: list[dict[str, Any]]) -> tuple[float | None, float | None, str | None]:
    r"""Return `(ex_top1_ev_r, top1_day_share_pct, top1_day)` across trading days."""
    if not trades:
        return None, None, None
    day_totals: dict[str, float] = defaultdict(float)
    for t in trades:
        day_totals[t["trading_day"]] += float(t["net_r"])
    if not day_totals:
        return None, None, None

    top1_day = max(day_totals.items(), key=lambda kv: kv[1])[0]
    tot_r = sum(day_totals.values())
    top1_pct = round(100.0 * day_totals[top1_day] / tot_r, 1) if tot_r > 0.0 else None

    rem = [float(t["net_r"]) for t in trades if t["trading_day"] != top1_day]
    if not rem:
        return None, top1_pct, top1_day
    return round(sum(rem) / len(rem), 3), top1_pct, top1_day


def _bootstrap_ev_ci90(r_vals: list[float], seed: int = 42) -> tuple[float | None, float | None]:
    r"""Deterministic 90% bootstrap confidence interval `(p05, p95)` for mean EV(R)."""
    n = len(r_vals)
    if n < 5:
        return None, None
    arr = np.asarray(r_vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(BOOTSTRAP_ITERS, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return round(float(lo), 3), round(float(hi), 3)


def _compute_regime_coverage(
    trades: list[dict[str, Any]],
    csv_raw_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    r"""Compute distinct trading days, calendar weeks, regime buckets, and ATR buckets."""
    days = sorted({t["trading_day"] for t in trades if t.get("trading_day")})
    weeks = sorted({w for d in days if (w := _iso_week_key(d)) is not None})

    regime_counts: dict[str, int] = defaultdict(int)
    atr_counts: dict[str, int] = defaultdict(int)
    for t in trades:
        reg = str(t.get("regime", "") or "").strip().upper()
        if reg:
            regime_counts[reg] += 1
        atr = _parse_float(t.get("atr_14"))
        if atr is not None:
            if atr < 20.0:
                atr_counts["LOW (<20)"] += 1
            elif atr <= 35.0:
                atr_counts["MID (20-35)"] += 1
            else:
                atr_counts["HIGH (>35)"] += 1

    qualified_regimes = sorted(k for k, v in regime_counts.items() if v >= MIN_TRADES_PER_REGIME_BUCKET)
    qualified_atr = sorted(k for k, v in atr_counts.items() if v >= MIN_TRADES_PER_REGIME_BUCKET)
    return {
        "trading_days": len(days),
        "first_day": days[0] if days else None,
        "last_day": days[-1] if days else None,
        "calendar_weeks": len(weeks),
        "regime_counts": dict(sorted(regime_counts.items())),
        "qualified_regimes": qualified_regimes,
        "atr_counts": dict(sorted(atr_counts.items())),
        "qualified_atr_buckets": qualified_atr,
    }


def _load_enriched_alerts(csv_path: Path) -> list[dict[str, Any]]:
    r"""Load resolved alerts from CSV including `regime` and `atr_14` for multi-regime auditing."""
    base_rows = _load_alerts_csv(csv_path)
    if not base_rows or not csv_path.exists():
        return base_rows
    import csv

    raw_by_idx: dict[int, dict[str, Any]] = {}
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            raw_by_idx[idx] = r

    for row in base_rows:
        raw = raw_by_idx.get(row["_idx"], {})
        row["regime"] = str(raw.get("regime", "") or "").strip().upper()
        row["atr_14"] = _parse_float(raw.get("atr_14"))
    return base_rows


def _evaluate_governance_verdict(
    reg_entry: dict[str, Any],
    stats: dict[str, Any],
    pf_raw: float,
    coverage: dict[str, Any],
    ex1_ev: float | None,
    ci90_lo: float | None,
    ci90_hi: float | None,
) -> dict[str, Any]:
    r"""
    Compute anti-overfit governance verdict requiring multi-regime evidence
    (minimum trades + minimum calendar weeks + minimum distinct regimes).
    """
    status = str(reg_entry.get("status", "SHADOW")).upper()
    if status == "RETIRED":
        return {
            "verdict": "ARCHIVED (RETIRED)",
            "evidence_ready": True,
            "action_recommended": False,
            "reason": str(reg_entry.get("retire_reason") or "Retired specialist preserved in archive."),
        }

    min_n = int(reg_entry.get("min_eval_trades", 30))
    min_wks = int(reg_entry.get("min_eval_weeks", 3))
    min_regs = int(reg_entry.get("min_eval_regimes", 2))

    n = int(stats["n"])
    wks = int(coverage["calendar_weeks"])
    n_regs = len(coverage["qualified_regimes"])
    # Also accept >=2 distinct ATR volatility regimes if Regime label wasn't logged on older rows
    eff_regs = max(n_regs, len(coverage["qualified_atr_buckets"]))

    gaps = []
    if n < min_n:
        gaps.append(f"N {n}/{min_n}")
    if wks < min_wks:
        gaps.append(f"Wks {wks}/{min_wks}")
    if eff_regs < min_regs:
        gaps.append(f"Regimes {eff_regs}/{min_regs}")

    ev_r = stats["ev_r"]
    roll20 = stats["rolling_20_ev_r"]

    if gaps:
        extra = ""
        if status in ("LIVE", "CONDITIONAL") and n >= 20 and roll20 is not None and roll20 < -0.15:
            extra = " | EARLY DRIFT WATCH (monitor only — wait for multi-week span before acting)"
        elif status == "SHADOW" and n >= 25 and ev_r is not None and ev_r <= -0.25 and pf_raw < 0.70 and wks >= 2:
            extra = " | SEVERE EARLY UNDERPERFORMANCE WATCH"
        return {
            "verdict": f"ACCUMULATING ({', '.join(gaps)})",
            "evidence_ready": False,
            "action_recommended": False,
            "reason": f"Hold steady — insufficient multi-regime evidence ({', '.join(gaps)}).{extra}",
        }

    # Evidence gate satisfied: all 3 bars (trades, weeks, regimes) cleared!
    if status == "SHADOW":
        ex1_ok = (ex1_ev is None) or (ex1_ev >= -0.02)
        if ev_r is not None and ev_r > 0.0 and pf_raw >= 1.15 and roll20 is not None and roll20 > 0.0 and ex1_ok:
            return {
                "verdict": "READY FOR PROMOTION REVIEW (SHADOW -> CONDITIONAL)",
                "evidence_ready": True,
                "action_recommended": True,
                "reason": (
                    f"Cleared all multi-regime gates (N={n}, {wks}w, {eff_regs} regimes) with "
                    f"EV {ev_r:+.3f}R, PF {stats['profit_factor']}, Roll20 {roll20:+.3f}R."
                ),
            }
        if (ev_r is not None and ev_r <= -0.05) or pf_raw < 0.95:
            return {
                "verdict": "REVIEW: RETIRE OR REDESIGN CHALLENGER",
                "evidence_ready": True,
                "action_recommended": True,
                "reason": (
                    f"Negative multi-regime live proof (EV {ev_r:+.3f}R, PF {stats['profit_factor']}). "
                    "Archive as RETIRED or build an offline-validated SHADOW challenger."
                ),
            }
        return {
            "verdict": "KEEP SHADOW / CONSIDER CHALLENGER",
            "evidence_ready": True,
            "action_recommended": False,
            "reason": (
                f"Marginal live proof (EV {ev_r:+.3f}R, PF {stats['profit_factor']}). "
                "Keep observing or test a cleaner offline-validated SHADOW challenger."
            ),
        }

    if status == "CONDITIONAL":
        ex1_ok = (ex1_ev is None) or (ex1_ev >= 0.0)
        if ev_r is not None and ev_r >= 0.05 and pf_raw >= 1.20 and roll20 is not None and roll20 > 0.0 and ex1_ok:
            return {
                "verdict": "READY FOR PROMOTION REVIEW (CONDITIONAL -> LIVE)",
                "evidence_ready": True,
                "action_recommended": True,
                "reason": (
                    f"Strong multi-regime performance (EV {ev_r:+.3f}R, PF {stats['profit_factor']}, "
                    f"Ex1 {ex1_ev:+.3f}R) across {wks}w and {eff_regs} regimes."
                ),
            }
        if (roll20 is not None and roll20 < -0.15) or (ev_r is not None and ev_r <= -0.05):
            return {
                "verdict": "REVIEW: SPAWN SHADOW CHALLENGER / DEMOTE CHECK",
                "evidence_ready": True,
                "action_recommended": True,
                "reason": (
                    f"Sustained multi-regime weakness (EV {ev_r:+.3f}R, Roll20 {roll20:+.3f}R). "
                    "Keep original immutable; evaluate demotion to SHADOW or deploy a fine-tuned challenger."
                ),
            }
        return {
            "verdict": "HOLD CONDITIONAL",
            "evidence_ready": True,
            "action_recommended": False,
            "reason": f"Stable across {wks}w ({eff_regs} regimes); continue monitoring.",
        }

    # LIVE Champion
    if (roll20 is not None and roll20 < -0.15 and ev_r is not None and ev_r < 0.0) or (
        ci90_hi is not None and ci90_hi < 0.0
    ):
        return {
            "verdict": "REVIEW: SPAWN SHADOW CHALLENGER / DEMOTE CHECK",
            "evidence_ready": True,
            "action_recommended": True,
            "reason": (
                f"Multi-regime edge decay detected (EV {ev_r:+.3f}R, 90% CI [{ci90_lo}, {ci90_hi}], "
                f"Roll20 {roll20:+.3f}R). Spawn a SHADOW challenger rather than mutating live params."
            ),
        }
    return {
        "verdict": "HEALTHY CHAMPION",
        "evidence_ready": True,
        "action_recommended": False,
        "reason": f"Multi-regime evidence healthy (EV {ev_r:+.3f}R, PF {stats['profit_factor']}).",
    }


def compute_weekly_audit(
    csv_path: Path = DEFAULT_CSV_PATH,
    feedback_path: Path = DEFAULT_FEEDBACK_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    tape_dir: Path = DEFAULT_TAPE_DIR,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    r"""Run the complete read-only weekly governance & multi-regime calibration audit."""
    reg = load_registry(registry_path, create_if_missing=False)
    alerts = _load_enriched_alerts(csv_path)
    episodes = _load_feedback_jsonl(feedback_path)

    all_days = sorted({a["trading_day"] for a in alerts if a.get("trading_day")})
    recent_5d = set(all_days[-5:]) if all_days else set()

    tape_days = []
    if tape_dir and Path(tape_dir).exists():
        tape_days = sorted(p.name for p in Path(tape_dir).iterdir() if p.is_dir() and len(p.name) == 10)

    by_spec: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in alerts:
        by_spec[a["spec_key"]].append(a)

    # Include all registry specialists + any legacy CSV key not yet in registry
    spec_entries = dict(reg.get("specialists", {}))
    for k in by_spec:
        if k not in spec_entries:
            spec_entries[k] = {
                "spec_key": k,
                "title": by_spec[k][0].get("specialist", k),
                "side": by_spec[k][0].get("side", ""),
                "cadence": "1m",
                "status": by_spec[k][0].get("tier", "SHADOW"),
                "role": "STANDALONE",
                "parent_key": None,
                "min_eval_trades": 30,
                "min_eval_weeks": 3,
                "min_eval_regimes": 2,
                "offline_baseline": {},
            }

    active_rows = []
    retired_rows = []
    for key, entry in spec_entries.items():
        trades = by_spec.get(key, [])
        raw_stats, _ = _compute_trade_stats(trades)
        indep_trades, overlap_trades = partition_independent_trades(trades)
        stats, pf_raw = _compute_trade_stats(indep_trades)
        ov_stats, _ = _compute_trade_stats(overlap_trades)
        cov = _compute_regime_coverage(indep_trades)
        ex1_ev, top1_pct, top1_day = _compute_ex_top1_day(indep_trades)
        ci_lo, ci_hi = _bootstrap_ev_ci90([float(t["net_r"]) for t in indep_trades])

        recent_tr = [t for t in indep_trades if t["trading_day"] in recent_5d]
        recent_ev = round(sum(float(t["net_r"]) for t in recent_tr) / len(recent_tr), 3) if recent_tr else None

        gov = _evaluate_governance_verdict(entry, stats, pf_raw, cov, ex1_ev, ci_lo, ci_hi)
        row = {
            "spec_key": key,
            "title": entry.get("title", key),
            "side": entry.get("side", ""),
            "status": str(entry.get("status", "SHADOW")).upper(),
            "role": entry.get("role", "STANDALONE"),
            "parent_key": entry.get("parent_key"),
            "deployed_date": entry.get("deployed_date"),
            "retired_date": entry.get("retired_date"),
            "retire_reason": entry.get("retire_reason"),
            "offline_baseline": entry.get("offline_baseline") or {},
            **stats,
            "indep_n": stats["n"],
            "raw_n": raw_stats["n"],
            "raw_ev_r": raw_stats["ev_r"],
            "overlap_n": ov_stats["n"],
            "overlap_ev_r": ov_stats["ev_r"],
            "overlap_win_pct": ov_stats["win_pct"],
            "coverage": cov,
            "ex_top1_day_ev_r": ex1_ev,
            "top1_day_pct": top1_pct,
            "top1_day": top1_day,
            "ci90_lo": ci_lo,
            "ci90_hi": ci_hi,
            "recent_5d_n": len(recent_tr),
            "recent_5d_ev_r": recent_ev,
            "governance": gov,
        }
        if row["status"] == "RETIRED":
            retired_rows.append(row)
        else:
            active_rows.append(row)

    # Champion vs. Challenger head-to-head on strictly overlapping trading days (independent trades)
    head_to_head = []
    for parent_key, chal_key in get_champion_challenger_pairs(reg):
        p_trades, _ = partition_independent_trades(by_spec.get(parent_key, []))
        c_trades, _ = partition_independent_trades(by_spec.get(chal_key, []))
        shared_days = sorted(
            {t["trading_day"] for t in p_trades if t.get("trading_day")}
            & {t["trading_day"] for t in c_trades if t.get("trading_day")}
        )
        p_shared = [t for t in p_trades if t["trading_day"] in shared_days]
        c_shared = [t for t in c_trades if t["trading_day"] in shared_days]
        p_st, _ = _compute_trade_stats(p_shared)
        c_st, _ = _compute_trade_stats(c_shared)
        p_ex1, _, _ = _compute_ex_top1_day(p_shared)
        c_ex1, _, _ = _compute_ex_top1_day(c_shared)
        ev_delta = (
            round(float(c_st["ev_r"]) - float(p_st["ev_r"]), 3)
            if (c_st["ev_r"] is not None and p_st["ev_r"] is not None)
            else None
        )
        head_to_head.append({
            "champion_key": parent_key,
            "challenger_key": chal_key,
            "shared_days": len(shared_days),
            "champion": {**p_st, "ex_top1_day_ev_r": p_ex1},
            "challenger": {**c_st, "ex_top1_day_ev_r": c_ex1},
            "ev_r_delta": ev_delta,
        })

    # Human VETO / APPROVE research leads grouped by (spec_key, vote, tag)
    fb_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        out = str(ep.get("outcome", "") or "").strip().upper()
        if out in ("", "OPEN", "UNKNOWN", "PENDING", "NONE"):
            continue
        r_val = _parse_float(ep.get("net_r"))
        if r_val is None:
            continue
        k = (
            str(ep.get("spec_key", "") or "unknown"),
            str(ep.get("vote", "") or "").upper(),
            str(ep.get("tag", "") or "Untagged"),
        )
        fb_groups[k].append({"net_r": r_val, "net_pts": _parse_float(ep.get("net_pts"))})

    veto_leads = []
    for (skey, vote, tag), rows in fb_groups.items():
        rs = [x["net_r"] for x in rows]
        n_fb = len(rs)
        tot_r = round(sum(rs), 2)
        ev_fb = round(tot_r / n_fb, 3)
        saved_r = round(-tot_r, 2) if vote == "VETO" else None
        veto_leads.append({
            "spec_key": skey,
            "vote": vote,
            "tag": tag,
            "n": n_fb,
            "win_pct": round(100.0 * sum(1 for r in rs if r > 0) / n_fb, 1),
            "ev_r": ev_fb,
            "net_r": tot_r,
            "saved_r": saved_r,
        })
    veto_leads.sort(key=lambda x: (x["vote"] != "VETO", -(x["saved_r"] or 0.0), -x["n"]))

    # Quarterly refit readiness
    pol = reg.get("governance_policy", {})
    q_days = int(pol.get("quarterly_refit_days", 60))
    live_days_total = len(set(all_days) | set(tape_days))
    active_shadows = sum(1 for r in active_rows if r["status"] == "SHADOW")
    max_shadows = int(pol.get("max_active_shadow_slots", 4))

    return {
        "as_of_date": as_of_date or date.today().isoformat(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "portfolio_meta": {
            "total_resolved_trades": len(alerts),
            "live_trading_days": len(all_days),
            "tape_days_recorded": len(tape_days),
            "first_day": all_days[0] if all_days else None,
            "last_day": all_days[-1] if all_days else None,
            "active_shadow_slots": f"{active_shadows}/{max_shadows}",
            "quarterly_refit_progress": f"{live_days_total}/{q_days} trading days",
            "quarterly_refit_due": live_days_total >= q_days,
        },
        "active_specialists": active_rows,
        "retired_archive": retired_rows,
        "champion_vs_challenger": head_to_head,
        "feedback_research_leads": veto_leads,
    }


def _fmt(val: float | None, fmt_str: str = "{:+.3f}", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "--"
    return fmt_str.format(val) + suffix


def render_audit_markdown(audit: dict[str, Any]) -> str:
    r"""Format the weekly governance audit dict as a readable markdown report."""
    meta = audit["portfolio_meta"]
    lines = [
        f"# Feruza Weekly Governance & Calibration Audit — {audit['as_of_date']}",
        "",
        "> **Strictly Read-Only Report:** No live parameters, thresholds, or tiers were modified.",
        "> Action recommendations require clearing **all three** multi-regime evidence gates on **independent non-overlapping trades** (Indep N + Calendar Weeks + Distinct Regimes).",
        "",
        "## 1. Portfolio Snapshot",
        f"- **Live History:** {meta['first_day'] or '--'} → {meta['last_day'] or '--'} ({meta['live_trading_days']} alert days, {meta['total_resolved_trades']} resolved trades)",
        f"- **Active SHADOW Slots:** `{meta['active_shadow_slots']}`",
        f"- **Quarterly Refit Readiness:** `{meta['quarterly_refit_progress']}` ({'DUE — schedule expanding-window refit' if meta['quarterly_refit_due'] else 'not due yet'})",
        f"- **Live Tape Days Recorded:** `{meta['tape_days_recorded']}`",
        "",
        "## 2. Active Specialist Governance Scorecard (Independent Non-Overlapping Trades)",
        "| Specialist | Status | Role | Indep N / Raw (Days / Wks) | Regimes (≥3 tr) | WR% | Indep EV(R) | 90% CI | Ex-Top1 EV | PF | Roll-20 EV | Overlap Repeat EV (N) | Governance Verdict |",
        "| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for s in audit["active_specialists"]:
        cov = s["coverage"]
        regs_txt = ", ".join(f"{k}:{v}" for k, v in cov["regime_counts"].items()) or "--"
        ci_txt = (
            f"[{s['ci90_lo']:+.2f}, {s['ci90_hi']:+.2f}]"
            if (s["ci90_lo"] is not None and s["ci90_hi"] is not None)
            else "--"
        )
        ov_txt = (
            f"{s['overlap_ev_r']:+.3f}R ({s['overlap_n']})"
            if s.get("overlap_n", 0) > 0 and s.get("overlap_ev_r") is not None
            else "0"
        )
        n_txt = (
            f"{s['indep_n']}/{s['raw_n']} ({cov['trading_days']}d / {cov['calendar_weeks']}w)"
            if s.get("raw_n", s["n"]) != s["indep_n"]
            else f"{s['indep_n']} ({cov['trading_days']}d / {cov['calendar_weeks']}w)"
        )
        parent_suffix = f" (vs `{s['parent_key']}`)" if s.get("parent_key") else ""
        lines.append(
            f"| **{s['title']}** (`{s['spec_key']}`){parent_suffix} | `{s['status']}` | {s['role']} | "
            f"{n_txt} | {regs_txt} | "
            f"{_fmt(s['win_pct'], '{:.1f}', '%')} | {_fmt(s['ev_r'], '{:+.3f}', 'R')} | {ci_txt} | "
            f"{_fmt(s['ex_top1_day_ev_r'], '{:+.3f}', 'R')} | {_fmt(s['profit_factor'], '{:.2f}')} | "
            f"{_fmt(s['rolling_20_ev_r'], '{:+.3f}', 'R')} | {ov_txt} | **{s['governance']['verdict']}** |"
        )

    action_items = [s for s in audit["active_specialists"] if s["governance"]["action_recommended"]]
    lines.append("")
    lines.append("## 3. Actionable Governance Items")
    if not action_items:
        lines.append("- **None this week.** All specialists are either still accumulating multi-regime coverage or operating within normal bounds. Do not react to single-week variance.")
    else:
        for s in action_items:
            lines.append(f"- **{s['spec_key']}** (`{s['governance']['verdict']}`): {s['governance']['reason']}")

    lines.append("")
    lines.append("## 4. Champion vs. Challenger Head-to-Head (Shared Overlapping Days)")
    if not audit["champion_vs_challenger"]:
        lines.append("- No active Champion/Challenger pairs registered yet. Deploy fine-tuned copies as `SHADOW` challengers via `specialist_registry.register_challenger()`.")
    else:
        lines.append("| Champion | Challenger | Shared Days | Champ N / EV(R) / Ex1 | Chal N / EV(R) / Ex1 | Δ EV(R) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
        for h in audit["champion_vs_challenger"]:
            c1, c2 = h["champion"], h["challenger"]
            lines.append(
                f"| `{h['champion_key']}` | `{h['challenger_key']}` | {h['shared_days']} | "
                f"{c1['n']} / {_fmt(c1['ev_r'], '{:+.3f}', 'R')} / {_fmt(c1['ex_top1_day_ev_r'], '{:+.3f}', 'R')} | "
                f"{c2['n']} / {_fmt(c2['ev_r'], '{:+.3f}', 'R')} / {_fmt(c2['ex_top1_day_ev_r'], '{:+.3f}', 'R')} | "
                f"**{_fmt(h['ev_r_delta'], '{:+.3f}', 'R')}** |"
            )

    lines.append("")
    lines.append("## 5. Human VETO / APPROVE Research Leads")
    if not audit["feedback_research_leads"]:
        lines.append("- No resolved VETO/APPROVE feedback episodes yet.")
    else:
        lines.append("| Specialist | Vote | Reason Tag | N | Win% | EV(R) | Net R | Saved R (Veto) |")
        lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for fb in audit["feedback_research_leads"]:
            lines.append(
                f"| `{fb['spec_key']}` | `{fb['vote']}` | {fb['tag']} | {fb['n']} | "
                f"{fb['win_pct']:.1f}% | {fb['ev_r']:+.3f}R | {fb['net_r']:+.2f}R | "
                f"{_fmt(fb['saved_r'], '{:+.2f}', 'R')} |"
            )

    lines.append("")
    lines.append("## 6. Retired Specialist Archive (Institutional Memory — Never Deleted)")
    if not audit["retired_archive"]:
        lines.append("- No retired specialists yet.")
    else:
        lines.append("| Specialist | Parent | Deployed → Retired | Live N | Final EV(R) | Retirement Reason |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :--- |")
        for r in audit["retired_archive"]:
            lines.append(
                f"| **{r['title']}** (`{r['spec_key']}`) | `{r['parent_key'] or '--'}` | "
                f"{r['deployed_date'] or '--'} → {r['retired_date'] or '--'} | {r['n']} | "
                f"{_fmt(r['ev_r'], '{:+.3f}', 'R')} | {r['retire_reason'] or '--'} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Feruza Read-Only Weekly Governance Audit")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--feedback", type=Path, default=DEFAULT_FEEDBACK_PATH)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--tape-dir", type=Path, default=DEFAULT_TAPE_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-write", action="store_true", help="Print report without writing markdown file")
    parser.add_argument("--json", action="store_true", help="Print JSON payload instead of markdown")
    args = parser.parse_args()

    # Ensure registry exists on first run
    load_registry(args.registry, create_if_missing=True)
    audit = compute_weekly_audit(
        csv_path=args.csv,
        feedback_path=args.feedback,
        registry_path=args.registry,
        tape_dir=args.tape_dir,
    )

    if args.json:
        print(json.dumps(audit, indent=2))
        return

    md = render_audit_markdown(audit)
    print(md)

    if not args.no_write:
        out_path = args.out or (DEFAULT_AUDITS_DIR / f"{audit['as_of_date']}.md")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"[Saved Weekly Audit] -> {out_path}")


if __name__ == "__main__":
    main()
