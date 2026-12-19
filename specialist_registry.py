r"""
Permanent Specialist Registry & Champion/Challenger Lineage Archive
===================================================================

Institutional memory for Feruza's specialist portfolio (`data/specialist_registry.json`):
  - Never mutates an active specialist in place: fine-tuned variants register as
    new `SHADOW` challengers referencing `parent_key`.
  - Never deletes retired specialists: retired agents transition to `status = "RETIRED"`
    with frozen `final_live_snapshot`, `retired_date`, `retire_reason`, and full
    lifecycle `history` so failed hypotheses are never accidentally re-tested.
  - Encodes per-specialist multi-regime governance bars (`min_eval_trades`,
    `min_eval_weeks`, `min_eval_regimes`) so 1 week of noisy tape never triggers
    premature churn.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_REGISTRY_PATH = BASE_DIR / "data" / "specialist_registry.json"

VALID_STATUSES = ("LIVE", "CONDITIONAL", "SHADOW", "RETIRED")
VALID_ROLES = ("CHAMPION", "CHALLENGER", "STANDALONE", "RETIRED")


DEFAULT_SEED_SPECIALISTS: dict[str, dict[str, Any]] = {
    "short_ema9_pb_1s": {
        "spec_key": "short_ema9_pb_1s",
        "title": "Short EMA9 Pullback (1s)",
        "side": "SHORT",
        "cadence": "1s",
        "status": "LIVE",
        "role": "CHAMPION",
        "parent_key": None,
        "version": "v1.1",
        "deployed_date": "2026-12-01",
        "retired_date": None,
        "retire_reason": None,
        "payoff_profile": "standard",
        "min_eval_trades": 30,
        "min_eval_weeks": 3,
        "min_eval_regimes": 2,
        "params_summary": {
            "model": "StdLogReg",
            "n_features": 34,
            "stop_atr": 1.0,
            "target_atr": 1.5,
            "exit_mode": "fixed",
            "horizon_bars": 20,
            "threshold_policy": "p80 alert (0.5588) / p85 A+ (0.5746)",
        },
        "offline_baseline": {
            "ev_r": 0.074,
            "win_pct": 42.8,
            "source": "Lockbox +2s / OOF p80",
        },
        "final_live_snapshot": None,
        "history": [
            {
                "date": "2026-12-01",
                "action": "DEPLOYED",
                "from_status": None,
                "to_status": "LIVE",
                "note": "Primary 1s short pullback specialist (bundle v1.1)",
            }
        ],
    },
    "short_fb_stop1.0": {
        "spec_key": "short_fb_stop1.0",
        "title": "Short Fresh Break",
        "side": "SHORT",
        "cadence": "1m",
        "status": "LIVE",
        "role": "CHAMPION",
        "parent_key": None,
        "version": "v1.0",
        "deployed_date": "2026-12-01",
        "retired_date": None,
        "retire_reason": None,
        "payoff_profile": "standard",
        "min_eval_trades": 30,
        "min_eval_weeks": 3,
        "min_eval_regimes": 2,
        "params_summary": {
            "model": "LogReg_Clf",
            "n_features": 35,
            "stop_atr": 1.0,
            "target_atr": 2.0,
            "exit_mode": "fixed",
            "horizon_bars": 15,
            "threshold_policy": "p75 alert (0.3674) / p85 A+ (0.3909) + 3m CUT? watch",
        },
        "offline_baseline": {
            "ev_r": 0.072,
            "win_pct": 35.0,
            "source": "OOF (Lockbox +0.094R)",
        },
        "final_live_snapshot": None,
        "history": [
            {
                "date": "2026-12-01",
                "action": "DEPLOYED",
                "from_status": None,
                "to_status": "LIVE",
                "note": "Primary 1m MTF bear fresh-break specialist (bundle v1.0)",
            }
        ],
    },
    "long_mr_stop1.5": {
        "spec_key": "long_mr_stop1.5",
        "title": "Long VWAP Mean-Rev",
        "side": "LONG",
        "cadence": "1m",
        "status": "CONDITIONAL",
        "role": "CHAMPION",
        "parent_key": None,
        "version": "v1.0",
        "deployed_date": "2026-12-01",
        "retired_date": None,
        "retire_reason": None,
        "payoff_profile": "standard",
        "min_eval_trades": 30,
        "min_eval_weeks": 3,
        "min_eval_regimes": 2,
        "params_summary": {
            "model": "Clf",
            "n_features": 111,
            "stop_atr": 1.5,
            "target_atr": 2.0,
            "exit_mode": "fixed",
            "horizon_bars": 15,
            "threshold_policy": "Enforced A+ >= p85 (0.4804) + hard bear_1m2m veto",
        },
        "offline_baseline": {
            "ev_r": 0.017,
            "win_pct": 36.7,
            "source": "Full-Yr OOF",
        },
        "final_live_snapshot": None,
        "history": [
            {
                "date": "2026-12-01",
                "action": "DEPLOYED",
                "from_status": None,
                "to_status": "CONDITIONAL",
                "note": "Enforced A+ only + bear_1m2m hard veto",
            }
        ],
    },
    "short_mr_stop1.5": {
        "spec_key": "short_mr_stop1.5",
        "title": "Short VWAP Mean-Rev",
        "side": "SHORT",
        "cadence": "1m",
        "status": "SHADOW",
        "role": "CHAMPION",
        "parent_key": None,
        "version": "v1.0",
        "deployed_date": "2026-12-01",
        "retired_date": None,
        "retire_reason": None,
        "payoff_profile": "standard",
        "min_eval_trades": 40,
        "min_eval_weeks": 3,
        "min_eval_regimes": 2,
        "params_summary": {
            "model": "Ridge_Reg",
            "n_features": 114,
            "stop_atr": 1.5,
            "target_atr": 2.0,
            "exit_mode": "fixed",
            "horizon_bars": 15,
            "threshold_policy": "p75 alert (0.0352) / p85 A+ (0.0847) + gate P(Trend Up) < 0.75",
        },
        "offline_baseline": {
            "ev_r": -0.047,
            "win_pct": 34.8,
            "source": "Full-Yr OOF",
        },
        "final_live_snapshot": None,
        "history": [
            {
                "date": "2026-12-01",
                "action": "DEPLOYED",
                "from_status": None,
                "to_status": "SHADOW",
                "note": "Paper-observe baseline; gate P(Trend Up) < 0.75",
            }
        ],
    },
    "long_5m_ema9_dip_1s": {
        "spec_key": "long_5m_ema9_dip_1s",
        "title": "Long 5m-EMA9 Dip (1s)",
        "side": "LONG",
        "cadence": "1s",
        "status": "SHADOW",
        "role": "STANDALONE",
        "parent_key": None,
        "version": "v1.2",
        "deployed_date": "2026-12-11",
        "retired_date": None,
        "retire_reason": None,
        "payoff_profile": "standard",
        "min_eval_trades": 30,
        "min_eval_weeks": 3,
        "min_eval_regimes": 2,
        "params_summary": {
            "model": "StdLogReg(C=0.02)",
            "n_features": 39,
            "stop_atr": 1.5,
            "target_atr": 2.5,
            "exit_mode": "fixed",
            "horizon_bars": 30,
            "threshold_policy": "Enforced A+ >= p85 (0.5981); dlt_5s >= +0.05",
        },
        "offline_baseline": {
            "ev_r": 0.023,
            "win_pct": 41.1,
            "source": "OOF A+ >=p85 (+2s)",
        },
        "final_live_snapshot": None,
        "history": [
            {
                "date": "2026-12-11",
                "action": "DEPLOYED",
                "from_status": None,
                "to_status": "SHADOW",
                "note": "Pillar 3 shadow specialist (bundle v1.2, 30m horizon, >=p85)",
            }
        ],
    },
    "long_pivot_retest_60m": {
        "spec_key": "long_pivot_retest_60m",
        "title": "Long Pivot Retest (60m)",
        "side": "LONG",
        "cadence": "1m",
        "status": "SHADOW",
        "role": "STANDALONE",
        "parent_key": None,
        "version": "v1.3",
        "deployed_date": "2026-12-18",
        "retired_date": None,
        "retire_reason": None,
        "payoff_profile": "right_skewed",
        "min_eval_trades": 40,
        "min_eval_weeks": 4,
        "min_eval_regimes": 2,
        "params_summary": {
            "model": "RobustRidge(alpha=500)",
            "n_features": 52,
            "stop_atr": 1.5,
            "target_atr": 0.0,
            "exit_mode": "trail_ema9_2m",
            "horizon_bars": 60,
            "threshold_policy": "Enforced A+ >= p85 (-0.0344); Trail 2m EMA9 (>=3m)",
        },
        "offline_baseline": {
            "ev_r": 0.190,
            "win_pct": 34.3,
            "source": "Full-Yr Purged OOF A+ >=p85 (Trail 2m EMA9)",
        },
        "final_live_snapshot": None,
        "history": [
            {
                "date": "2026-12-18",
                "action": "DEPLOYED",
                "from_status": None,
                "to_status": "SHADOW",
                "note": "Structural 25-bar swing-pivot retest + 2m EMA9 trail (bundle v1.3)",
            }
        ],
    },
}


def build_default_registry() -> dict[str, Any]:
    r"""Construct the initial seeded specialist registry."""
    return {
        "schema_version": 1,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "governance_policy": {
            "immutable_originals": True,
            "never_delete_retired": True,
            "max_active_shadow_slots": 4,
            "require_multi_regime_evidence": True,
            "default_min_weeks": 3,
            "default_min_regimes": 2,
            "quarterly_refit_days": 60,
        },
        "specialists": deepcopy(DEFAULT_SEED_SPECIALISTS),
    }


def save_registry(registry: dict[str, Any], path: Path = DEFAULT_REGISTRY_PATH) -> None:
    r"""Atomically persist the specialist registry JSON (Windows-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = deepcopy(registry)
    payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def load_registry(path: Path = DEFAULT_REGISTRY_PATH, create_if_missing: bool = True) -> dict[str, Any]:
    r"""Load the specialist registry, seeding & persisting on first use if missing."""
    path = Path(path)
    if not path.exists():
        reg = build_default_registry()
        if create_if_missing:
            save_registry(reg, path)
        return reg

    with path.open("r", encoding="utf-8") as f:
        reg = json.load(f)

    # Ensure every known default specialist exists without overwriting user edits/retirements
    specs = reg.setdefault("specialists", {})
    changed = False
    for k, default_entry in DEFAULT_SEED_SPECIALISTS.items():
        if k not in specs:
            specs[k] = deepcopy(default_entry)
            changed = True
    if changed and create_if_missing:
        save_registry(reg, path)
    return reg


def register_challenger(
    registry: dict[str, Any],
    *,
    spec_key: str,
    parent_key: str,
    title: str,
    version: str,
    params_summary: dict[str, Any],
    offline_baseline: dict[str, Any],
    note: str = "",
    payoff_profile: str | None = None,
    min_eval_trades: int | None = None,
    min_eval_weeks: int | None = None,
    min_eval_regimes: int | None = None,
    deployed_date: str | None = None,
) -> dict[str, Any]:
    r"""
    Register a new SHADOW challenger linked to an existing immutable parent specialist.
    Raises ValueError if `spec_key` already exists or `parent_key` is unknown.
    """
    specs = registry.setdefault("specialists", {})
    if spec_key in specs:
        raise ValueError(f"Specialist '{spec_key}' already exists in registry (never overwrite in place).")
    if parent_key not in specs:
        raise ValueError(f"Parent specialist '{parent_key}' not found in registry.")

    parent = specs[parent_key]
    if parent.get("status") != "RETIRED" and parent.get("role") == "STANDALONE":
        parent["role"] = "CHAMPION"

    day_str = deployed_date or date.today().isoformat()
    entry = {
        "spec_key": spec_key,
        "title": title,
        "side": parent["side"],
        "cadence": parent["cadence"],
        "status": "SHADOW",
        "role": "CHALLENGER",
        "parent_key": parent_key,
        "version": version,
        "deployed_date": day_str,
        "retired_date": None,
        "retire_reason": None,
        "payoff_profile": payoff_profile or parent.get("payoff_profile", "standard"),
        "min_eval_trades": int(min_eval_trades if min_eval_trades is not None else parent.get("min_eval_trades", 30)),
        "min_eval_weeks": int(min_eval_weeks if min_eval_weeks is not None else parent.get("min_eval_weeks", 3)),
        "min_eval_regimes": int(min_eval_regimes if min_eval_regimes is not None else parent.get("min_eval_regimes", 2)),
        "params_summary": deepcopy(params_summary),
        "offline_baseline": deepcopy(offline_baseline),
        "final_live_snapshot": None,
        "history": [
            {
                "date": day_str,
                "action": "DEPLOYED_CHALLENGER",
                "from_status": None,
                "to_status": "SHADOW",
                "note": note or f"SHADOW challenger of {parent_key}",
            }
        ],
    }
    specs[spec_key] = entry
    return entry


def transition_status(
    registry: dict[str, Any],
    spec_key: str,
    new_status: str,
    reason: str,
    *,
    live_snapshot: dict[str, Any] | None = None,
    date_str: str | None = None,
) -> dict[str, Any]:
    r"""
    Transition a specialist's lifecycle status (`SHADOW`, `CONDITIONAL`, `LIVE`, `RETIRED`).
    Retired specialists are permanently archived (never deleted).
    """
    status_u = str(new_status or "").strip().upper()
    if status_u not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Expected one of {VALID_STATUSES}.")
    specs = registry.get("specialists", {})
    if spec_key not in specs:
        raise ValueError(f"Specialist '{spec_key}' not found in registry.")
    reason_clean = str(reason or "").strip()
    if not reason_clean:
        raise ValueError("A non-empty reason is required for every governance transition.")

    entry = specs[spec_key]
    old_status = entry.get("status")
    day_str = date_str or date.today().isoformat()
    entry["status"] = status_u

    if status_u == "RETIRED":
        entry["role"] = "RETIRED"
        entry["retired_date"] = day_str
        entry["retire_reason"] = reason_clean
        if live_snapshot is not None:
            entry["final_live_snapshot"] = deepcopy(live_snapshot)
    elif status_u in ("LIVE", "CONDITIONAL") and entry.get("role") == "CHALLENGER":
        entry["role"] = "CHAMPION"

    entry.setdefault("history", []).append({
        "date": day_str,
        "action": "RETIRED" if status_u == "RETIRED" else "STATUS_CHANGE",
        "from_status": old_status,
        "to_status": status_u,
        "note": reason_clean,
    })
    return entry


def get_champion_challenger_pairs(registry: dict[str, Any]) -> list[tuple[str, str]]:
    r"""Return `(parent_key, challenger_key)` pairs for head-to-head live comparisons."""
    specs = registry.get("specialists", {})
    pairs: list[tuple[str, str]] = []
    for key, meta in specs.items():
        parent = meta.get("parent_key")
        if parent and parent in specs:
            pairs.append((parent, key))
    return pairs


def get_retired_keys(registry: dict[str, Any]) -> set[str]:
    r"""Return the set of permanently archived `RETIRED` specialist keys."""
    return {
        k for k, v in registry.get("specialists", {}).items()
        if str(v.get("status", "")).upper() == "RETIRED"
    }
