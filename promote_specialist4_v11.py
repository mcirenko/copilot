r"""
Feruza Phase 6 — Promote Specialist #4 (`short_ema9_pb_1s`) to Production Bundle v1.1
=====================================================================================

Reads `data/task2_1s_transition_ema9.csv`, calibrates chronological OOF percentile
thresholds (p80 ALERT / p85 A+), fits the final 34-feature LogisticRegression pipeline
on all validated 1s_Short_EMA9_Combined events (1.0 / 1.5 ATR, 06:00–16:00 ET), backs
up `copilot_live_bundle.joblib` v1.0, and writes `copilot_live_bundle.joblib` v1.1.

Usage:
  python promote_specialist4_v11.py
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

warnings.filterwarnings("ignore", category=UserWarning)

DATA_DIR = Path("data")
EVENTS_CSV = DATA_DIR / "task2_1s_transition_ema9.csv"
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
BACKUP_PATH = DATA_DIR / "copilot_live_bundle_v1.0_backup.joblib"

ML_COLS = [
    "dlt_5s", "dlt_15s", "dlt_60s", "lrg_15s", "atr_14",
    "is_transition_bear", "in_5m_sma54_chop", "res_confluence",
    "vwap_std", "vwap_z", "rsi_14", "bull_rsi_div_recent", "er_10",
    "is_open_buffer", "is_rth", "min_from_open", "atr_used_pct",
    "ema_spread_1m_atr", "ema_spread_2m_atr", "ema_spread_5m_atr", "ema_spread_5m_chg5",
    "dist_ema9_5m", "es_dist_ema9_5m", "es_ema_spread_5m", "ym_dist_ema9_5m", "ym_ema_spread_5m",
    "nq_minus_es_5", "idx_align_5m", "es_b_dlt_ratio_15s", "es_m_delta_ratio_5m",
    "ym_b_dlt_ratio_15s", "ym_m_delta_ratio_5m",
    "room_to_support_atr", "ema9_touch_cnt_15m",
]


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.03, max_iter=500, class_weight="balanced")),
    ])


def summarize_r(r_vals: np.ndarray) -> dict[str, float]:
    if len(r_vals) == 0:
        return {"n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan, "tot_r": 0.0}
    gw = r_vals[r_vals > 0].sum()
    gl = -r_vals[r_vals < 0].sum()
    return {
        "n": int(len(r_vals)),
        "win_pct": round(100.0 * (r_vals > 0).mean(), 1),
        "ev_r": round(float(r_vals.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "tot_r": round(float(r_vals.sum()), 2),
    }


def main() -> None:
    if not EVENTS_CSV.exists():
        raise FileNotFoundError(f"Missing {EVENTS_CSV}. Run research_task2_1s_transition_ema9.py first.")
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Missing {BUNDLE_PATH}.")

    # Preserve original v1.0 bundle once
    if not BACKUP_PATH.exists():
        shutil.copy2(BUNDLE_PATH, BACKUP_PATH)
        print(f"[Backup] Saved v1.0 backup -> {BACKUP_PATH}")
    else:
        print(f"[Backup] Existing v1.0 backup preserved at {BACKUP_PATH}")

    df = pd.read_csv(EVENTS_CSV)
    sub = df[df["trigger"] == "1s_Short_EMA9_Combined"].dropna(subset=["1.0/1.5"]).reset_index(drop=True)
    y = (sub["1.0/1.5"].to_numpy(dtype=np.float64) > 0.0).astype(int)
    r = sub["1.0/1.5"].to_numpy(dtype=np.float64)
    X = sub[ML_COLS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Purged expanding-window chronological OOF across all 120 days (6 folds, 1-day embargo)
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
    thr_alert = float(np.nanquantile(oof_valid, 0.80))
    thr_a_plus = float(np.nanquantile(oof_valid, 0.85))

    print(f"\n[OOF Calibration] {len(udays)} trading days | {len(sub):,} total events | {valid_oof.sum():,} OOF scored")
    rows = []
    for lbl, thr in [("All OOF", -1.0), ("ALERT (p80)", thr_alert), ("A+ (p85)", thr_a_plus)]:
        m = valid_oof & (oof >= thr)
        st = summarize_r(r[m])
        rows.append({"Tier": lbl, "Thr": round(thr, 4), **st})
    print(pd.DataFrame(rows).to_string(index=False))

    # Fit final production model on 100% of validated events
    final_pipe = make_pipeline()
    final_pipe.fit(X, y)

    spec_payload = {
        "key": "short_ema9_pb_1s",
        "title": "Short EMA9 Pullback (1s)",
        "side": "SHORT",
        "tier": "LIVE",
        "cadence": "1s",
        "task": "clf",
        "model": final_pipe,
        "features": list(ML_COLS),
        "oof_quantiles": oof_quantiles,
        "pct_grid": pct_grid,
        "thr_alert": thr_alert,
        "thr_a_plus": thr_a_plus,
        "stop_atr": 1.0,
        "target_atr": 1.5,
        "horizon_bars": 20,
        "cooldown_sec": 180,
        "note": "1s intrabar EMA9 rejection (BearStack + TransitionBear) | +0.074R Lockbox @ +2s",
    }

    bundle = joblib.load(BUNDLE_PATH)
    bundle["version"] = "v1.1"
    bundle["updated_utc"] = datetime.now(timezone.utc).isoformat()
    bundle.setdefault("specialists_1s", {})
    bundle["specialists_1s"]["short_ema9_pb_1s"] = spec_payload

    joblib.dump(bundle, BUNDLE_PATH)
    print(f"\n[Saved] {BUNDLE_PATH} (version={bundle['version']})")
    print(f"        1m specialists: {list(bundle['specialists'].keys())}")
    print(f"        1s specialists: {list(bundle['specialists_1s'].keys())}")


if __name__ == "__main__":
    main()