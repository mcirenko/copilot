r"""
Fixed-Dollar Risk & Exact CME Contract Sizer (Pillar 2)
=======================================================

Stateless, shared position sizer imported by both `copilot_server.py` (1m
specialists + topbar reference) and `live_1s_engine.py` (1s specialists) so
1m and 1s sizing math can never diverge.

Core Guarantees:
  * Exact CME multipliers: `NQ = $20.00 / pt` ($5.00/tick),
    `MNQ = $2.00 / pt` ($0.50/tick).
  * Always floors (`math.floor`), never rounds up -> `actual_risk_usd <= budget_usd`.
  * If even 1 contract exceeds the dollar risk budget, returns `qty = 0`,
    `over_risk = True` (never silently clamps to 1).
  * In `AUTO` mode, prefers `NQ` whenever `qty_nq >= 1` and
    `nq_actual_risk >= auto_mini_efficiency * mnq_actual_risk` (comparing against
    achievable capped MNQ risk so low-ATR capped cases pick `2 NQ CAP` rather
    than paying 20 micro commissions for the same dollar risk).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

NQ_POINT_VALUE = 20.0
MNQ_POINT_VALUE = 2.0
VALID_MODES = ("AUTO", "MNQ_ONLY", "NQ_ONLY")

DEFAULT_RISK_CONFIG: dict[str, Any] = {
    "risk_usd": 500.0,
    "instrument_mode": "AUTO",
    "include_slippage_pts": 0.50,
    "max_mnq": 20,
    "max_nq": 2,
    "auto_mini_efficiency": 0.80,
    "tier_multipliers": {
        "LIVE": 1.0,
        "CONDITIONAL": 1.0,
        "SHADOW": 1.0,
    },
}


def normalize_risk_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    r"""Merge partial config onto safe defaults and validate types/bounds."""
    cfg = copy.deepcopy(DEFAULT_RISK_CONFIG)
    if not isinstance(raw, dict):
        return cfg

    if "risk_usd" in raw and raw["risk_usd"] is not None:
        val = float(raw["risk_usd"])
        if not math.isfinite(val) or val <= 0:
            raise ValueError("risk_usd must be > 0")
        cfg["risk_usd"] = round(val, 2)

    if "instrument_mode" in raw and raw["instrument_mode"] is not None:
        mode = str(raw["instrument_mode"]).strip().upper()
        if mode not in VALID_MODES:
            raise ValueError(f"instrument_mode must be one of {VALID_MODES}")
        cfg["instrument_mode"] = mode

    if "include_slippage_pts" in raw and raw["include_slippage_pts"] is not None:
        slip = float(raw["include_slippage_pts"])
        if not math.isfinite(slip) or slip < 0:
            raise ValueError("include_slippage_pts must be >= 0")
        cfg["include_slippage_pts"] = round(slip, 4)

    if "max_mnq" in raw and raw["max_mnq"] is not None:
        mx = int(raw["max_mnq"])
        if mx < 1:
            raise ValueError("max_mnq must be >= 1")
        cfg["max_mnq"] = mx

    if "max_nq" in raw and raw["max_nq"] is not None:
        mx = int(raw["max_nq"])
        if mx < 1:
            raise ValueError("max_nq must be >= 1")
        cfg["max_nq"] = mx

    if "auto_mini_efficiency" in raw and raw["auto_mini_efficiency"] is not None:
        eff = float(raw["auto_mini_efficiency"])
        if not math.isfinite(eff) or eff <= 0 or eff > 1.0:
            raise ValueError("auto_mini_efficiency must be in (0, 1]")
        cfg["auto_mini_efficiency"] = round(eff, 4)

    if "tier_multipliers" in raw and isinstance(raw["tier_multipliers"], dict):
        tm = dict(cfg["tier_multipliers"])
        for k, v in raw["tier_multipliers"].items():
            mult = float(v)
            if not math.isfinite(mult) or mult <= 0:
                raise ValueError(f"tier_multipliers[{k}] must be > 0")
            tm[str(k).upper()] = round(mult, 4)
        cfg["tier_multipliers"] = tm

    return cfg


def load_risk_config(path: Path) -> dict[str, Any]:
    r"""Load risk config from JSON file, falling back cleanly to safe defaults."""
    if not path.exists():
        return copy.deepcopy(DEFAULT_RISK_CONFIG)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return normalize_risk_config(data)
    except Exception as exc:
        print(f"[RiskSizer WARN] Could not load {path.name} ({exc}); using defaults.")
        return copy.deepcopy(DEFAULT_RISK_CONFIG)


def save_risk_config(path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    r"""Validate and atomically persist risk config to `data/risk_config.json`."""
    clean = normalize_risk_config(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return clean


def compute_position_size(
    stop_pts: float,
    tier: str = "LIVE",
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    r"""
    Compute exact NQ / MNQ contract count for a given stop distance in points,
    specialist tier, and risk configuration. Never exceeds the dollar budget.
    """
    c = normalize_risk_config(cfg) if cfg is not None else copy.deepcopy(DEFAULT_RISK_CONFIG)
    tier_u = str(tier or "LIVE").upper()
    tier_mult = float(c["tier_multipliers"].get(tier_u, 1.0))
    budget = round(float(c["risk_usd"]) * tier_mult, 2)

    raw_stop = float(stop_pts) if (stop_pts is not None and math.isfinite(float(stop_pts))) else 0.25
    eff_stop_pts = max(abs(raw_stop), 0.25) + max(float(c["include_slippage_pts"]), 0.0)
    risk_per_mnq = eff_stop_pts * MNQ_POINT_VALUE
    risk_per_nq = eff_stop_pts * NQ_POINT_VALUE

    raw_mnq = int(math.floor(budget / risk_per_mnq))
    raw_nq = int(math.floor(budget / risk_per_nq))

    max_mnq = int(c["max_mnq"])
    max_nq = int(c["max_nq"])
    qty_mnq = min(raw_mnq, max_mnq)
    qty_nq = min(raw_nq, max_nq)

    mode = str(c["instrument_mode"]).upper()
    if mode == "MNQ_ONLY":
        instrument = "MNQ"
        qty = qty_mnq
        capped = raw_mnq > max_mnq
    elif mode == "NQ_ONLY":
        instrument = "NQ"
        qty = qty_nq
        capped = raw_nq > max_nq
    else:
        # AUTO: compare achievable (capped) NQ risk against achievable (capped) MNQ risk
        nq_ach_risk = qty_nq * risk_per_nq
        mnq_ach_risk = qty_mnq * risk_per_mnq
        if qty_nq >= 1 and nq_ach_risk >= float(c["auto_mini_efficiency"]) * mnq_ach_risk:
            instrument = "NQ"
            qty = qty_nq
            capped = raw_nq > max_nq
        else:
            instrument = "MNQ"
            qty = qty_mnq
            capped = raw_mnq > max_mnq

    if qty == 0:
        min_1_contract_risk = round(risk_per_nq if mode == "NQ_ONLY" else risk_per_mnq, 2)
        label = f"OVER RISK (1 {instrument} = ${min_1_contract_risk:.0f})"
        return {
            "instrument": instrument,
            "qty": 0,
            "budget_usd": budget,
            "actual_risk_usd": 0.0,
            "eff_stop_pts": round(eff_stop_pts, 2),
            "over_risk": True,
            "capped": False,
            "min_1_contract_risk": min_1_contract_risk,
            "label": label,
        }

    pt_val = NQ_POINT_VALUE if instrument == "NQ" else MNQ_POINT_VALUE
    actual_risk_usd = round(qty * pt_val * eff_stop_pts, 2)
    label = f"{qty} {instrument} (${actual_risk_usd:.0f})" + (" CAP" if capped else "")
    return {
        "instrument": instrument,
        "qty": qty,
        "budget_usd": budget,
        "actual_risk_usd": actual_risk_usd,
        "eff_stop_pts": round(eff_stop_pts, 2),
        "over_risk": False,
        "capped": capped,
        "label": label,
    }
