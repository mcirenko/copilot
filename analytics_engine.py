r"""
Read-Only Live Calibration & Human-in-the-Loop Feedback Analytics Engine (Pillar 4)
===================================================================================

Strictly read-only analytics over `data/live_alerts_log.csv`,
`data/feedback_episodes.jsonl`, and static/bundle OOF & Lockbox benchmarks.
Computes:
  1. Per-specialist live calibration scorecard + ACTIONABLE vs SHADOW rollups +
     advisory status badges (`COLLECTING`, `READY FOR PROMOTION REVIEW`,
     `KEEP SHADOW`, `WARMING UP`, `HEALTHY`, `DRIFT WARNING`).
  2. Human-in-the-loop VETO / APPROVE audit + Reason Tag value-add (`saved_r`).
  3. Session / Time-of-Day ET breakdown and chronological cumulative Net R
     equity curves for Actionable and Shadow trades.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
import json
import math
from pathlib import Path
from typing import Any


BASELINE_BENCHMARKS: dict[str, dict[str, Any]] = {
    "short_ema9_pb_1s": {
        "title": "Short EMA9 Pullback (1s)",
        "side": "SHORT",
        "tier": "LIVE",
        "ev_r": 0.074,
        "win_pct": 42.8,
        "source": "Lockbox +2s / OOF p80",
    },
    "short_fb_stop1.0": {
        "title": "Short Fresh Break",
        "side": "SHORT",
        "tier": "LIVE",
        "ev_r": 0.072,
        "win_pct": 35.0,
        "source": "OOF (Lockbox +0.094R)",
    },
    "long_mr_stop1.5": {
        "title": "Long VWAP Mean-Rev",
        "side": "LONG",
        "tier": "CONDITIONAL",
        "ev_r": 0.017,
        "win_pct": 36.7,
        "source": "Full-Yr OOF",
    },
    "short_mr_stop1.5": {
        "title": "Short VWAP Mean-Rev",
        "side": "SHORT",
        "tier": "SHADOW",
        "ev_r": -0.047,
        "win_pct": 34.8,
        "source": "Full-Yr OOF",
    },
    "long_5m_ema9_dip_1s": {
        "title": "Long 5m-EMA9 Dip (1s)",
        "side": "LONG",
        "tier": "SHADOW",
        "ev_r": 0.023,
        "win_pct": 41.1,
        "source": "OOF A+ >=p85 (+2s)",
    },
    "long_pivot_retest_60m": {
        "title": "Long Pivot Retest (60m)",
        "side": "LONG",
        "tier": "SHADOW",
        "ev_r": 0.190,
        "win_pct": 34.3,
        "source": "Full-Yr Purged OOF A+ >=p85 (Trail 2m EMA9)",
    },
    "short_mr_v2_2sig": {
        "title": "Short VWAP 2σ Failed-Pop (v2)",
        "side": "SHORT",
        "tier": "SHADOW",
        "ev_r": 0.204,
        "win_pct": 47.5,
        "source": "Dev 230d (+0.204R) / Lkb 31d (+0.846R) Pure Structural",
    },
}

TIME_BUCKETS: list[tuple[str, int, int]] = [
    ("Pre-Market (06:00-09:29)", 6 * 60, 9 * 60 + 29),
    ("Open (09:30-10:29)", 9 * 60 + 30, 10 * 60 + 29),
    ("Midday (10:30-13:59)", 10 * 60 + 30, 13 * 60 + 59),
    ("Power Hour (14:00-16:00)", 14 * 60, 16 * 60),
]

UNRESOLVED_OUTCOMES = {"", "OPEN", "UNKNOWN", "PENDING", "NONE"}
DEFAULT_SLIPPAGE_PTS = 0.50


def _derive_net_pts(
    raw_net_pts: Any,
    entry_px: Any,
    exit_px: Any,
    side: str,
    slippage_pts: float = DEFAULT_SLIPPAGE_PTS,
) -> float | None:
    r"""Return finite net_pts if logged, else derive from entry_px/exit_px/side minus slippage."""
    parsed = _parse_float(raw_net_pts)
    if parsed is not None:
        return round(parsed, 2)
    epx = _parse_float(entry_px)
    xpx = _parse_float(exit_px)
    if epx is None or xpx is None:
        return None
    s_u = str(side or "").strip().upper()
    raw = (xpx - epx) if s_u == "LONG" else (epx - xpx)
    return round(raw - slippage_pts, 2)


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _parse_iso_date(val: Any) -> date | None:
    s = str(val or "").strip()
    if len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None


def _parse_time_minutes(time_et: Any) -> int | None:
    s = str(time_et or "").strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) < 2:
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
        return hh * 60 + mm
    except Exception:
        return None


def _parse_time_seconds(time_et: Any) -> int | None:
    s = str(time_et or "").strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) < 2:
        return None
    try:
        hh = int(parts[0])
        mm = int(parts[1])
        ss = int(parts[2]) if len(parts) >= 3 else 0
        return hh * 3600 + mm * 60 + ss
    except Exception:
        return None


def partition_independent_trades(
    trades: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    r"""
    Split a single specialist's chronological trades into `(independent, overlapping)`.
    An alert is `overlapping` if it enters while the currently accepted independent
    trade for the same specialist on the same trading day is still OPEN
    (`entry_sec < active_exit_sec`). Prevents correlated repeat alerts from
    inflating live sample counts while preserving overlapping SHADOW entries for
    entry-timing research.
    """
    independent: list[dict[str, Any]] = []
    overlapping: list[dict[str, Any]] = []
    cur_day: str | None = None
    active_exit_sec: int | None = None

    for t in trades:
        day = str(t.get("trading_day", "") or "")
        if day != cur_day:
            cur_day = day
            active_exit_sec = None

        entry_sec = _parse_time_seconds(t.get("time_et"))
        exit_sec = _parse_time_seconds(t.get("exit_time_et"))

        if entry_sec is not None and active_exit_sec is not None and entry_sec < active_exit_sec:
            overlapping.append(t)
            continue

        independent.append(t)
        if entry_sec is not None and exit_sec is not None and exit_sec > entry_sec:
            active_exit_sec = exit_sec
        else:
            active_exit_sec = None

    return independent, overlapping


def _classify_time_bucket(time_et: Any) -> str:
    mins = _parse_time_minutes(time_et)
    if mins is None:
        return "Off-Window"
    for label, lo, hi in TIME_BUCKETS:
        if lo <= mins <= hi:
            return label
    return "Off-Window"


def _load_alerts_csv(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path or not csv_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, r in enumerate(reader):
                status = str(r.get("status", "") or "").strip().upper()
                if status in UNRESOLVED_OUTCOMES:
                    continue
                net_r = _parse_float(r.get("net_r"))
                if net_r is None:
                    continue
                spec_key = str(r.get("spec_key", "") or "").strip()
                tier = str(r.get("tier", "") or "").strip().upper()
                if not tier and spec_key in BASELINE_BENCHMARKS:
                    tier = BASELINE_BENCHMARKS[spec_key]["tier"]
                side = str(r.get("side", "") or "").strip().upper() or BASELINE_BENCHMARKS.get(spec_key, {}).get("side", "")
                net_pts = _derive_net_pts(
                    r.get("net_pts"),
                    r.get("entry_px"),
                    r.get("exit_px"),
                    side,
                )
                rows.append({
                    "_idx": idx,
                    "trading_day": str(r.get("trading_day", "") or "").strip(),
                    "time_et": str(r.get("time_et", "") or "").strip(),
                    "exit_time_et": str(r.get("exit_time_et", "") or "").strip(),
                    "spec_key": spec_key,
                    "specialist": str(r.get("specialist", "") or "").strip()
                    or BASELINE_BENCHMARKS.get(spec_key, {}).get("title", spec_key),
                    "side": side,
                    "tier": tier or "LIVE",
                    "grade": str(r.get("grade", "") or "").strip(),
                    "status": status,
                    "net_r": net_r,
                    "net_pts": net_pts,
                    "actual_risk_usd": _parse_float(r.get("actual_risk_usd")),
                })
    except Exception:
        return []
    rows.sort(key=lambda x: (x["trading_day"], x["time_et"], x["_idx"]))
    return rows


def _load_feedback_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path or not jsonl_path.exists():
        return []
    episodes: list[dict[str, Any]] = []
    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ep = json.loads(line)
                except Exception:
                    continue
                if isinstance(ep, dict):
                    episodes.append(ep)
    except Exception:
        return []
    return episodes


def _compute_trade_stats(trades: list[dict[str, Any]]) -> tuple[dict[str, Any], float]:
    r"""Compute core trade metrics and return (metrics_dict, raw_profit_factor)."""
    n = len(trades)
    if n == 0:
        return (
            {
                "n": 0,
                "tp": 0,
                "sl": 0,
                "to_eod": 0,
                "win_pct": None,
                "ev_r": None,
                "net_r": 0.0,
                "net_pts": 0.0,
                "avg_pts": None,
                "profit_factor": None,
                "avg_win_r": None,
                "avg_loss_r": None,
                "max_consec_losses": 0,
                "rolling_20_ev_r": None,
                "est_pnl_usd": None,
            },
            0.0,
        )

    rs = [float(t["net_r"]) for t in trades]
    tp = sum(1 for t in trades if t["status"] == "TP HIT")
    sl = sum(1 for t in trades if t["status"] == "SL HIT")
    to_eod = sum(1 for t in trades if t["status"] in ("TIMEOUT", "EOD", "TRAIL EXIT"))

    wins = [r for r in rs if r > 0.0]
    losses = [r for r in rs if r < 0.0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    if gross_loss > 0.0:
        pf_raw = gross_win / gross_loss
        pf_out: float | None = round(pf_raw, 2)
    elif gross_win > 0.0:
        pf_raw = math.inf
        pf_out = 99.99
    else:
        pf_raw = 0.0
        pf_out = 0.0

    max_streak = 0
    cur_streak = 0
    for r in rs:
        if r < 0.0:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
        else:
            cur_streak = 0

    last_20 = rs[-20:]
    rolling_20_ev = round(sum(last_20) / len(last_20), 3)

    pts_vals = [float(t["net_pts"]) for t in trades if t.get("net_pts") is not None]
    net_pts_total = round(sum(pts_vals), 2) if pts_vals else 0.0
    avg_pts = round(sum(pts_vals) / len(pts_vals), 2) if pts_vals else None

    sized_pnls = [
        float(t["actual_risk_usd"]) * float(t["net_r"])
        for t in trades
        if t.get("actual_risk_usd") is not None and float(t["actual_risk_usd"]) > 0.0
    ]
    est_pnl_usd = round(sum(sized_pnls), 2) if sized_pnls else None

    return (
        {
            "n": n,
            "tp": tp,
            "sl": sl,
            "to_eod": to_eod,
            "win_pct": round(100.0 * len(wins) / n, 1),
            "ev_r": round(sum(rs) / n, 3),
            "net_r": round(sum(rs), 2),
            "net_pts": net_pts_total,
            "avg_pts": avg_pts,
            "profit_factor": pf_out,
            "avg_win_r": round(sum(wins) / len(wins), 3) if wins else None,
            "avg_loss_r": round(sum(losses) / len(losses), 3) if losses else None,
            "max_consec_losses": max_streak,
            "rolling_20_ev_r": rolling_20_ev,
            "est_pnl_usd": est_pnl_usd,
        },
        pf_raw,
    )


def _compute_status_badge(
    tier: str,
    n: int,
    ev_r: float | None,
    pf_raw: float,
    rolling_20_ev_r: float | None,
) -> dict[str, str]:
    r"""Return advisory status label + tone class for UI rendering."""
    tier_u = str(tier or "").upper()
    if tier_u == "SHADOW":
        if n < 30:
            return {"status": f"COLLECTING ({n}/30)", "status_tone": "blue"}
        if (
            ev_r is not None
            and ev_r > 0.0
            and pf_raw >= 1.15
            and rolling_20_ev_r is not None
            and rolling_20_ev_r > 0.0
        ):
            return {"status": "READY FOR PROMOTION REVIEW", "status_tone": "green"}
        return {"status": "KEEP SHADOW", "status_tone": "muted"}

    # LIVE / CONDITIONAL
    if n >= 20 and rolling_20_ev_r is not None and rolling_20_ev_r < -0.15:
        return {"status": "DRIFT WARNING", "status_tone": "red"}
    if n < 15:
        return {"status": "WARMING UP", "status_tone": "amber"}
    return {"status": "HEALTHY", "status_tone": "green"}


def _filter_by_days(
    alerts: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    days: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    if days is None or days <= 0:
        return alerts, episodes, None

    all_dates = [
        d for d in (
            [_parse_iso_date(a.get("trading_day")) for a in alerts]
            + [_parse_iso_date(e.get("trading_day")) for e in episodes]
        )
        if d is not None
    ]
    if not all_dates:
        return alerts, episodes, None

    anchor = max(all_dates)
    cutoff = anchor - timedelta(days=int(days) - 1)
    cutoff_str = cutoff.isoformat()

    f_alerts = [a for a in alerts if (d := _parse_iso_date(a.get("trading_day"))) is not None and d >= cutoff]
    f_eps = [e for e in episodes if (d := _parse_iso_date(e.get("trading_day"))) is not None and d >= cutoff]
    return f_alerts, f_eps, cutoff_str


def _filter_by_tier(
    alerts: list[dict[str, Any]],
    tier: str | None,
) -> list[dict[str, Any]]:
    if not tier:
        return alerts
    t_u = tier.strip().upper()
    if t_u in ("ALL", ""):
        return alerts
    if t_u == "ACTIONABLE":
        return [a for a in alerts if a["tier"] != "SHADOW"]
    return [a for a in alerts if a["tier"] == t_u]


def _build_equity_series(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    series: list[dict[str, Any]] = []
    cum = 0.0
    cum_pts = 0.0
    for idx, t in enumerate(trades, start=1):
        cum += float(t["net_r"])
        p_val = float(t["net_pts"]) if t.get("net_pts") is not None else 0.0
        cum_pts += p_val
        series.append({
            "idx": idx,
            "trading_day": t["trading_day"],
            "time_et": t["time_et"],
            "ts": f"{t['trading_day']} {t['time_et']}".strip(),
            "spec_key": t["spec_key"],
            "status": t["status"],
            "net_r": round(float(t["net_r"]), 3),
            "cum_r": round(cum, 3),
            "net_pts": round(p_val, 2) if t.get("net_pts") is not None else None,
            "cum_pts": round(cum_pts, 2),
        })
    return series


def _compute_feedback_audit(
    episodes: list[dict[str, Any]],
    alert_pts_lookup: dict[tuple[str, str, str], float] | None = None,
) -> dict[str, Any]:
    pts_map = alert_pts_lookup or {}
    resolved: list[dict[str, Any]] = []
    open_count = 0
    for ep in episodes:
        vote = str(ep.get("vote", "") or "").strip().upper()
        if vote not in ("VETO", "APPROVE"):
            continue
        outcome = str(ep.get("outcome", "") or "").strip().upper()
        net_r = _parse_float(ep.get("net_r"))
        if outcome in UNRESOLVED_OUTCOMES or net_r is None:
            open_count += 1
            continue
        ep_key = (
            str(ep.get("trading_day", "") or "").strip(),
            str(ep.get("time_et", "") or "").strip(),
            str(ep.get("spec_key", "") or "").strip(),
        )
        ep_pts = _parse_float(ep.get("net_pts"))
        if ep_pts is None and all(ep_key):
            ep_pts = pts_map.get(ep_key)
        resolved.append({
            "vote": vote,
            "tag": str(ep.get("tag", "") or "Other").strip() or "Other",
            "outcome": outcome,
            "net_r": net_r,
            "net_pts": round(ep_pts, 2) if ep_pts is not None else None,
            "spec_key": ep_key[2],
        })

    def _agg_vote(items: list[dict[str, Any]], include_saved: bool) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            base: dict[str, Any] = {"n": 0, "win_pct": None, "ev_r": None, "net_r": 0.0, "net_pts": None}
            if include_saved:
                base["saved_r"] = 0.0
                base["saved_pts"] = None
            return base
        rs = [x["net_r"] for x in items]
        pts = [x["net_pts"] for x in items if x.get("net_pts") is not None]
        sum_r = sum(rs)
        sum_pts = round(sum(pts), 2) if pts else None
        out: dict[str, Any] = {
            "n": n,
            "win_pct": round(100.0 * sum(1 for r in rs if r > 0.0) / n, 1),
            "ev_r": round(sum_r / n, 3),
            "net_r": round(sum_r, 2),
            "net_pts": sum_pts,
        }
        if include_saved:
            out["saved_r"] = round(-sum_r, 2)
            out["saved_pts"] = round(-sum_pts, 2) if sum_pts is not None else None
        return out

    vetoes = [e for e in resolved if e["vote"] == "VETO"]
    approves = [e for e in resolved if e["vote"] == "APPROVE"]

    tag_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in resolved:
        tag_groups.setdefault((e["tag"], e["vote"]), []).append(e)

    by_tag: list[dict[str, Any]] = []
    for (tag, vote), items in tag_groups.items():
        rs = [x["net_r"] for x in items]
        pts = [x["net_pts"] for x in items if x.get("net_pts") is not None]
        sum_r = sum(rs)
        sum_pts = round(sum(pts), 2) if pts else None
        by_tag.append({
            "tag": tag,
            "vote": vote,
            "n": len(items),
            "win_pct": round(100.0 * sum(1 for r in rs if r > 0.0) / len(items), 1),
            "ev_r": round(sum_r / len(items), 3),
            "net_r": round(sum_r, 2),
            "net_pts": sum_pts,
            "saved_r": round(-sum_r, 2) if vote == "VETO" else None,
            "saved_pts": (round(-sum_pts, 2) if sum_pts is not None else None) if vote == "VETO" else None,
        })
    by_tag.sort(key=lambda r: (-r["n"], r["vote"], r["tag"]))

    return {
        "total_episodes": len(episodes),
        "resolved_episodes": len(resolved),
        "open_episodes": open_count,
        "veto": _agg_vote(vetoes, include_saved=True),
        "approve": _agg_vote(approves, include_saved=False),
        "by_tag": by_tag,
    }


def compute_analytics(
    alerts_csv_path: Path,
    feedback_jsonl_path: Path,
    days: int | None = None,
    tier: str | None = None,
    bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    r"""
    Build the complete read-only Pillar 4 analytics payload for `GET /api/analytics`.
    Never mutates any data files or runtime model state.
    """
    raw_alerts = _load_alerts_csv(Path(alerts_csv_path))
    raw_episodes = _load_feedback_jsonl(Path(feedback_jsonl_path))

    alerts, episodes, cutoff_day = _filter_by_days(raw_alerts, raw_episodes, days)
    alerts = _filter_by_tier(alerts, tier)

    # Enrich static benchmarks with bundle metadata (read-only) when provided
    benchmarks: dict[str, dict[str, Any]] = {k: dict(v) for k, v in BASELINE_BENCHMARKS.items()}
    if isinstance(bundle, dict):
        for k, spec in (bundle.get("specialists") or {}).items():
            oof = spec.get("oof_stats") or {}
            if k in benchmarks and oof:
                if oof.get("net_ev") is not None:
                    benchmarks[k]["ev_r"] = round(float(oof["net_ev"]), 3)
                if oof.get("wr") is not None:
                    benchmarks[k]["win_pct"] = round(float(oof["wr"]) * 100.0, 1)

    # Group trades by spec_key
    by_spec: dict[str, list[dict[str, Any]]] = {}
    for a in alerts:
        by_spec.setdefault(a["spec_key"], []).append(a)

    # Ordered specialist list: canonical 5 first, then any extra keys seen in CSV
    spec_keys = list(benchmarks.keys()) + [k for k in sorted(by_spec.keys()) if k not in benchmarks]
    if tier:
        t_u = tier.strip().upper()
        if t_u == "ACTIONABLE":
            spec_keys = [k for k in spec_keys if benchmarks.get(k, {}).get("tier", "LIVE") != "SHADOW" or k in by_spec]
        elif t_u in ("LIVE", "CONDITIONAL", "SHADOW"):
            spec_keys = [k for k in spec_keys if benchmarks.get(k, {}).get("tier", "") == t_u or k in by_spec]

    specialists_out: list[dict[str, Any]] = []
    for k in spec_keys:
        trades = by_spec.get(k, [])
        bm = benchmarks.get(k, {})
        spec_tier = bm.get("tier") or (trades[-1]["tier"] if trades else "LIVE")
        title = bm.get("title") or (trades[-1]["specialist"] if trades else k)
        side = bm.get("side") or (trades[-1]["side"] if trades else "")

        metrics, pf_raw = _compute_trade_stats(trades)
        indep_trades, overlap_trades = partition_independent_trades(trades)
        indep_metrics, indep_pf_raw = _compute_trade_stats(indep_trades)
        badge_n = indep_metrics["n"] if str(spec_tier).upper() == "SHADOW" else metrics["n"]
        badge_ev = indep_metrics["ev_r"] if str(spec_tier).upper() == "SHADOW" else metrics["ev_r"]
        badge_pf = indep_pf_raw if str(spec_tier).upper() == "SHADOW" else pf_raw
        badge_r20 = indep_metrics["rolling_20_ev_r"] if str(spec_tier).upper() == "SHADOW" else metrics["rolling_20_ev_r"]
        badge = _compute_status_badge(
            tier=spec_tier,
            n=badge_n,
            ev_r=badge_ev,
            pf_raw=badge_pf,
            rolling_20_ev_r=badge_r20,
        )
        bm_ev = bm.get("ev_r")
        ev_delta = (
            round(metrics["ev_r"] - float(bm_ev), 3)
            if (metrics["ev_r"] is not None and bm_ev is not None)
            else None
        )
        specialists_out.append({
            "spec_key": k,
            "title": title,
            "side": side,
            "tier": spec_tier,
            **metrics,
            "indep_n": indep_metrics["n"],
            "overlap_n": len(overlap_trades),
            "indep_ev_r": indep_metrics["ev_r"],
            "indep_win_pct": indep_metrics["win_pct"],
            "baseline_ev_r": bm_ev,
            "baseline_win_pct": bm.get("win_pct"),
            "baseline_source": bm.get("source", ""),
            "ev_r_delta": ev_delta,
            **badge,
        })

    actionable_trades = [a for a in alerts if a["tier"] != "SHADOW"]
    shadow_trades = [a for a in alerts if a["tier"] == "SHADOW"]
    act_stats, _ = _compute_trade_stats(actionable_trades)
    shd_stats, _ = _compute_trade_stats(shadow_trades)
    all_stats, _ = _compute_trade_stats(alerts)

    # Time-of-Day ET breakdown (over filtered trades; also report actionable_n for clarity)
    tod_map: dict[str, list[dict[str, Any]]] = {label: [] for label, _, _ in TIME_BUCKETS}
    off_window: list[dict[str, Any]] = []
    for a in alerts:
        b = _classify_time_bucket(a["time_et"])
        if b in tod_map:
            tod_map[b].append(a)
        else:
            off_window.append(a)

    tod_out: list[dict[str, Any]] = []
    ordered_buckets = [(label, tod_map[label]) for label, _, _ in TIME_BUCKETS]
    if off_window:
        ordered_buckets.append(("Off-Window", off_window))
    for label, b_trades in ordered_buckets:
        n_b = len(b_trades)
        if n_b == 0:
            tod_out.append({
                "bucket": label,
                "n": 0,
                "win_pct": None,
                "ev_r": None,
                "net_r": 0.0,
                "net_pts": 0.0,
                "avg_pts": None,
            })
        else:
            rs = [t["net_r"] for t in b_trades]
            pts = [float(t["net_pts"]) for t in b_trades if t.get("net_pts") is not None]
            tod_out.append({
                "bucket": label,
                "n": n_b,
                "win_pct": round(100.0 * sum(1 for r in rs if r > 0.0) / n_b, 1),
                "ev_r": round(sum(rs) / n_b, 3),
                "net_r": round(sum(rs), 2),
                "net_pts": round(sum(pts), 2) if pts else 0.0,
                "avg_pts": round(sum(pts) / len(pts), 2) if pts else None,
            })

    alert_pts_lookup = {
        (a["trading_day"], a["time_et"], a["spec_key"]): float(a["net_pts"])
        for a in raw_alerts
        if a.get("net_pts") is not None and a["trading_day"] and a["time_et"] and a["spec_key"]
    }
    feedback_audit = _compute_feedback_audit(episodes, alert_pts_lookup=alert_pts_lookup)
    unique_days = sorted({a["trading_day"] for a in alerts if a["trading_day"]})

    return {
        "filters": {
            "days": days,
            "tier": tier.upper() if tier else None,
            "cutoff_day": cutoff_day,
        },
        "meta": {
            "total_resolved_trades": len(alerts),
            "trading_days": len(unique_days),
            "first_day": unique_days[0] if unique_days else None,
            "last_day": unique_days[-1] if unique_days else None,
            "bundle_version": (bundle or {}).get("version"),
        },
        "rollups": {
            "actionable": act_stats,
            "shadow": shd_stats,
            "all": all_stats,
        },
        "specialists": specialists_out,
        "feedback_audit": feedback_audit,
        "time_of_day": tod_out,
        "equity_curve": {
            "actionable": _build_equity_series(actionable_trades),
            "shadow": _build_equity_series(shadow_trades),
        },
    }
