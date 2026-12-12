r"""
Feruza Pillar 3 — Promote Specialist #5 (`long_5m_ema9_dip_1s`) to Bundle v1.2 (SHADOW)
=======================================================================================

Reads `data/long_ema9_search_events.parquet` (`L4_1s_EMA9_5m_Dip`, 1.5 / 2.5 ATR, 30m),
calibrates purged expanding-window chronological OOF percentile thresholds (enforced
A+ only `>= p85`) across all 121 trading days, fits the final 39-feature LogisticRegression
pipeline (`CORE_LEVELS_39`: `SimpleImputer -> StandardScaler -> LogisticRegression(C=0.02)`),
backs up `copilot_live_bundle.joblib` v1.1, and writes `copilot_live_bundle.joblib` v1.2 with
`long_5m_ema9_dip_1s` deployed in `SHADOW` tier (`horizon_bars = 30`, `enforce_a_plus_only = True`).

Usage:
  python promote_specialist5_v12.py
"""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from validate_long_ema9_lockbox import CORE_LEVELS_39

warnings.filterwarnings("ignore", category=UserWarning)

DATA_DIR = Path("data")
EVENTS_PQ = DATA_DIR / "long_ema9_search_events.parquet"
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
BACKUP_PATH = DATA_DIR / "copilot_live_bundle_v1.1_backup.joblib"


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.02, max_iter=500, class_weight="balanced")),
    ])


def summarize_metrics(r_vals: np.ndarray, stop_atr: float = 1.5) -> dict[str, float]:
    r_vals = r_vals[np.isfinite(r_vals)]
    if len(r_vals) == 0:
        return {"n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan, "tot_r": 0.0, "tot_atr": 0.0}
    gw = r_vals[r_vals > 0].sum()
    gl = -r_vals[r_vals < 0].sum()
    return {
        "n": int(len(r_vals)),
        "win_pct": round(100.0 * (r_vals > 0).mean(), 1),
        "ev_r": round(float(r_vals.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "tot_r": round(float(r_vals.sum()), 2),
        "tot_atr": round(float((r_vals * stop_atr).sum()), 2),
    }


def main() -> None:
    if not EVENTS_PQ.exists():
        raise FileNotFoundError(f"Missing {EVENTS_PQ}. Run research_long_ema9_search.py first.")
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Missing {BUNDLE_PATH}.")

    if not BACKUP_PATH.exists():
        shutil.copy2(BUNDLE_PATH, BACKUP_PATH)
        print(f"[Backup] Saved v1.1 backup -> {BACKUP_PATH}")
    else:
        print(f"[Backup] Existing v1.1 backup preserved at {BACKUP_PATH}")

    df = pd.read_parquet(EVENTS_PQ)
    sub = df[df["trigger"] == "L4_1s_EMA9_5m_Dip"].dropna(subset=["1.5/2.5", "1.5/2.5_+2s"]).reset_index(drop=True)

    # Convert stored 0.75-pt (3-tick) Net R to exact 0.50-pt (2-tick) Net R for OOF reporting
    adj_2t = 0.25 / (1.5 * sub["atr_14"].clip(lower=0.25).to_numpy(dtype=np.float64))
    r0_2t = sub["1.5/2.5"].to_numpy(dtype=np.float64) + adj_2t
    r2_2t = sub["1.5/2.5_+2s"].to_numpy(dtype=np.float64) + adj_2t

    y = (r0_2t > 0.0).astype(int)
    X = sub[CORE_LEVELS_39].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Purged expanding-window chronological OOF across all 121 days (6 folds, 1-day embargo)
    udays = sorted(sub["tday"].unique())
    bounds = np.linspace(0, len(udays), 8, dtype=int)
    oof = np.full(len(sub), np.nan)

    for f in range(1, 7):
        tr_days = set(udays[:max(1, bounds[f] - 1)])
        va_days = set(udays[bounds[f]:bounds[f + 1]])
        tr_m = sub["tday"].isin(tr_days).to_numpy()
        va_m = sub["tday"].isin(va_days).to_numpy()
        if tr_m.sum() < 60 or va_m.sum() == 0 or len(np.unique(y[tr_m])) < 2:
            continue
        pipe = make_pipeline()
        pipe.fit(X.loc[tr_m], y[tr_m])
        oof[va_m] = pipe.predict_proba(X.loc[va_m])[:, 1]

    valid_oof = np.isfinite(oof)
    oof_valid = oof[valid_oof]

    pct_grid = np.linspace(0.0, 100.0, 101)
    oof_quantiles = np.nanquantile(oof_valid, pct_grid / 100.0)
    thr_a_plus = float(np.nanquantile(oof_valid, 0.85))
    thr_alert = thr_a_plus  # Enforced A+ only (>= p85) in SHADOW per deployment policy

    print(f"\n[OOF Calibration] {len(udays)} trading days | {len(sub):,} total events | {valid_oof.sum():,} OOF scored")
    rows = []
    for lbl, thr in [
        ("All OOF", -1.0),
        ("p75", float(np.nanquantile(oof_valid, 0.75))),
        ("p80", float(np.nanquantile(oof_valid, 0.80))),
        ("A+ ONLY (p85)", thr_a_plus),
    ]:
        m = valid_oof & (oof >= thr)
        st0 = summarize_metrics(r0_2t[m], 1.5)
        st2 = summarize_metrics(r2_2t[m], 1.5)
        rows.append({
            "Tier": lbl, "Thr": round(thr, 4), "N": st0["n"],
            "Win%_0s": st0["win_pct"], "EV_R_0s": st0["ev_r"],
            "Win%_2s": st2["win_pct"], "EV_R_2s": st2["ev_r"], "PF_2s": st2["pf"], "TotATR_2s": st2["tot_atr"],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # Fit final production model on 100% of validated events
    final_pipe = make_pipeline()
    final_pipe.fit(X, y)

    spec_payload = {
        "key": "long_5m_ema9_dip_1s",
        "title": "Long 5m-EMA9 Dip (1s)",
        "side": "LONG",
        "tier": "SHADOW",
        "cadence": "1s",
        "trigger_type": "ema9_5m_dip_long",
        "enforce_a_plus_only": True,
        "task": "clf",
        "model": final_pipe,
        "features": list(CORE_LEVELS_39),
        "oof_quantiles": oof_quantiles,
        "pct_grid": pct_grid,
        "thr_alert": thr_alert,
        "thr_a_plus": thr_a_plus,
        "stop_atr": 1.5,
        "target_atr": 2.5,
        "horizon_bars": 30,
        "cooldown_sec": 180,
        "note": "Paper-observe SHADOW | Enforced A+ only (>=p85) | 1s 5m-EMA9 dip (30m) | Live OOS gate: 30-50 trades",
    }

    bundle = joblib.load(BUNDLE_PATH)
    bundle["version"] = "v1.2"
    bundle["updated_utc"] = datetime.now(timezone.utc).isoformat()
    bundle.setdefault("specialists_1s", {})
    # Ensure existing short_ema9_pb_1s also carries an explicit trigger_type
    if "short_ema9_pb_1s" in bundle["specialists_1s"]:
        bundle["specialists_1s"]["short_ema9_pb_1s"].setdefault("trigger_type", "ema9_1m_pb_short")
    bundle["specialists_1s"]["long_5m_ema9_dip_1s"] = spec_payload

    joblib.dump(bundle, BUNDLE_PATH)
    print(f"\n[Saved] {BUNDLE_PATH} (version={bundle['version']})")
    print(f"        1m specialists: {list(bundle['specialists'].keys())}")
    print(f"        1s specialists: {list(bundle['specialists_1s'].keys())}")


if __name__ == "__main__":
    main()
