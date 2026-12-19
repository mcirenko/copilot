r"""
Feruza Specialist #6 — Promote `long_pivot_retest_60m` to Bundle v1.3 (SHADOW)
==============================================================================

Trains and packages `long_pivot_retest_60m` (Structural Long Swing-Pivot Break &
Retest-Hold, 1.5 ATR SL, Trail 2m EMA 9 close-break after min 3 bars, 60m horizon)
using the exact shared `pivot_retest_features.add_pivot_retest_features_and_triggers`
pipeline (`PIVOT_RETEST_FEATURES_52`) for `< 1e-6` live/offline feature parity.

Steps:
  1. Loads full 261-day 1m + 1s feature dataset and runs the exact live feature stack.
  2. Verifies Dev (230d) vs. Lockbox (31d) + Ex-Top1-Day metrics on continuous 24h pivots.
  3. Calibrates purged 6-fold expanding-window chronological OOF quantiles across all
     261 trading days (`thr_a_plus = p85`, `thr_alert = thr_a_plus`, enforced A+ only).
  4. Fits final production `SimpleImputer(median) -> RobustScaler -> Ridge(alpha=500.0)`
     pipeline on `y = clip(net_r, -1.5, 3.0)` across 100% of validated events.
  5. Backs up `copilot_live_bundle.joblib` v1.2 and writes v1.3 with zero changes
     to the 5 existing specialists.

Usage:
  python promote_specialist6_v13.py
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from intraday_levels import add_intraday_level_columns
from optimize_mean_reversion import add_mr_features_and_triggers
from pivot_retest_features import (
    PIVOT_RETEST_COOLDOWN_BARS,
    PIVOT_RETEST_FEATURES_52,
    add_pivot_retest_features_and_triggers,
)
from research_long_pivot_retest_stress import eval_trail_long, stats_with_extop1
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path("data")
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
BACKUP_PATH = DATA_DIR / "copilot_live_bundle_v1.2_backup.joblib"

STOP_ATR = 1.5
HORIZON_BARS = 60
MIN_BARS_BEFORE_TRAIL = 3
TRAIL_COL = "ema9_2m"
SLIPPAGE_PTS = 0.50
RIDGE_ALPHA = 500.0
CLIP_LO = -1.5
CLIP_HI = 3.0


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler()),
        ("reg", Ridge(alpha=RIDGE_ALPHA)),
    ])


def main() -> None:
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Missing {BUNDLE_PATH}.")

    if not BACKUP_PATH.exists():
        shutil.copy2(BUNDLE_PATH, BACKUP_PATH)
        print(f"[Backup] Saved v1.2 backup -> {BACKUP_PATH}")
    else:
        print(f"[Backup] Existing v1.2 backup preserved at {BACKUP_PATH}")

    bundle = joblib.load(BUNDLE_PATH)

    print("[1/4] Loading 261-day dataset & running exact live feature pipeline...")
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df, _ = add_mr_features_and_triggers(df)
    df = add_intraday_level_columns(df)
    df = add_pivot_retest_features_and_triggers(df, cooldown_bars=PIVOT_RETEST_COOLDOWN_BARS)

    # Score Regime v2 probabilities using the exact production regime model
    reg_cfg = bundle["regime"]
    reg_probs = reg_cfg["model"].predict_proba(
        df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan)
    )
    df["prob_chop"] = reg_probs[:, 0]
    df["prob_trend_up"] = reg_probs[:, 1]
    df["prob_trend_down"] = reg_probs[:, 2]

    # Active session trigger mask (06:00-15:45 ET, evaluated on full continuous df so
    # forward 60m exits near 15:45 never wrap across days)
    in_session = (df["mod"] >= 6 * 60) & (df["mod"] <= 15 * 60 + 45)
    trig_idxs = np.flatnonzero((in_session & df["long_pivot_retest"].astype(bool)).to_numpy())
    print(f"      Session triggers (06:00-15:45 ET, cooldown={PIVOT_RETEST_COOLDOWN_BARS}): {len(trig_idxs):,}")

    res = eval_trail_long(
        df,
        trig_idxs,
        stop_atr=STOP_ATR,
        horizon_bars=HORIZON_BARS,
        trail_col=TRAIL_COL,
        min_bars_before_trail=MIN_BARS_BEFORE_TRAIL,
        slippage_pts=SLIPPAGE_PTS,
        entry_mode="close",
    )
    missing_feats = [c for c in PIVOT_RETEST_FEATURES_52 if c not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing expected features: {missing_feats}")

    ev = pd.concat(
        [res.reset_index(drop=True), df.loc[res["idx"].to_numpy(), PIVOT_RETEST_FEATURES_52].reset_index(drop=True)],
        axis=1,
    )

    # Step 2: Dev (230d) vs. Lockbox (31d) verification on continuous 24h pivots
    udays_all = sorted(df["trading_day"].unique())
    lkb_days = set(udays_all[-31:])
    dev_days = set(udays_all[:-31])

    d_sub = ev[ev["trading_day"].isin(dev_days)].reset_index(drop=True)
    l_sub = ev[ev["trading_day"].isin(lkb_days)].reset_index(drop=True)
    X_d = d_sub[PIVOT_RETEST_FEATURES_52].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_l = l_sub[PIVOT_RETEST_FEATURES_52].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y_d = np.clip(d_sub["net_r"].to_numpy(float), CLIP_LO, CLIP_HI)

    ud_dev = sorted(d_sub["trading_day"].unique())
    b_dev = np.linspace(0, len(ud_dev), 8, dtype=int)
    oof_dev = np.full(len(d_sub), np.nan)
    for f in range(1, 7):
        tr_m = d_sub["trading_day"].isin(set(ud_dev[:max(1, b_dev[f] - 1)])).to_numpy()
        va_m = d_sub["trading_day"].isin(set(ud_dev[b_dev[f]:b_dev[f + 1]])).to_numpy()
        if tr_m.sum() < 120 or va_m.sum() == 0:
            continue
        p = make_pipeline()
        p.fit(X_d.loc[tr_m], y_d[tr_m])
        oof_dev[va_m] = p.predict(X_d.loc[va_m])

    v_dev = np.isfinite(oof_dev)
    p_dev = make_pipeline()
    p_dev.fit(X_d, y_d)
    preds_lkb = p_dev.predict(X_l)
    thr_dev_p85 = float(np.nanquantile(oof_dev[v_dev], 0.85))
    sd85 = stats_with_extop1(d_sub[v_dev & (oof_dev >= thr_dev_p85)])
    sl85 = stats_with_extop1(l_sub[preds_lkb >= thr_dev_p85])
    print("\n[2/4] Continuous-24h Dev vs. Lockbox Sanity Check (A+ >=p85):")
    print(
        f"      Dev  (230d): N={sd85['n']} WR={sd85['wr']}% EV={sd85['ev_r']:+.4f}R "
        f"(Ex1={sd85['ex1_ev']:+.4f}R) PF={sd85['pf']} TotATR={sd85['tot_atr']:+.1f}"
    )
    print(
        f"      Lkb  ( 31d): N={sl85['n']} WR={sl85['wr']}% EV={sl85['ev_r']:+.4f}R "
        f"(Ex1={sl85['ex1_ev']:+.4f}R) PF={sl85['pf']} TotATR={sl85['tot_atr']:+.1f} Top1={sl85['top1_pct']}%"
    )

    # Step 3: Full-dataset purged 6-fold expanding OOF calibration (261 days)
    X_all = ev[PIVOT_RETEST_FEATURES_52].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y_all = np.clip(ev["net_r"].to_numpy(float), CLIP_LO, CLIP_HI)

    ud_all = sorted(ev["trading_day"].unique())
    b_all = np.linspace(0, len(ud_all), 8, dtype=int)
    oof_all = np.full(len(ev), np.nan)
    for f in range(1, 7):
        tr_m = ev["trading_day"].isin(set(ud_all[:max(1, b_all[f] - 1)])).to_numpy()
        va_m = ev["trading_day"].isin(set(ud_all[b_all[f]:b_all[f + 1]])).to_numpy()
        if tr_m.sum() < 120 or va_m.sum() == 0:
            continue
        p = make_pipeline()
        p.fit(X_all.loc[tr_m], y_all[tr_m])
        oof_all[va_m] = p.predict(X_all.loc[va_m])

    v_all = np.isfinite(oof_all)
    oof_valid = oof_all[v_all]
    pct_grid = np.linspace(0.0, 100.0, 101)
    oof_quantiles = np.nanquantile(oof_valid, pct_grid / 100.0)
    thr_a_plus = float(np.nanquantile(oof_valid, 0.85))
    thr_alert = thr_a_plus  # Enforced A+ only (>= p85) in SHADOW

    print(f"\n[3/4] Full-Year Purged OOF Calibration ({len(ud_all)} days | {len(ev):,} events | {v_all.sum():,} OOF):")
    rows = []
    for lbl, thr in [
        ("All OOF", -999.0),
        ("p75", float(np.nanquantile(oof_valid, 0.75))),
        ("p80", float(np.nanquantile(oof_valid, 0.80))),
        ("A+ ONLY (p85)", thr_a_plus),
    ]:
        st = stats_with_extop1(ev[v_all & (oof_all >= thr)])
        rows.append({
            "Tier": lbl,
            "Thr": round(thr, 4) if thr > -900 else None,
            "N": st["n"],
            "Win%": st["wr"],
            "EV_R": st["ev_r"],
            "Ex1_EV": st["ex1_ev"],
            "PF": st["pf"],
            "TotATR": st["tot_atr"],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # Step 4: Fit final production pipeline on 100% of validated events & save bundle v1.3
    final_pipe = make_pipeline()
    final_pipe.fit(X_all, y_all)

    spec_payload = {
        "key": "long_pivot_retest_60m",
        "title": "Long Pivot Retest (60m)",
        "side": "LONG",
        "tier": "SHADOW",
        "enforce_a_plus_only": True,
        "task": "reg",
        "model": final_pipe,
        "features": list(PIVOT_RETEST_FEATURES_52),
        "oof_quantiles": oof_quantiles,
        "pct_grid": pct_grid,
        "thr_alert": thr_alert,
        "thr_a_plus": thr_a_plus,
        "stop_atr": STOP_ATR,
        "target_atr": 0.0,
        "exit_mode": "trail_ema9_2m",
        "trail_col": TRAIL_COL,
        "min_bars_before_trail": MIN_BARS_BEFORE_TRAIL,
        "horizon_bars": HORIZON_BARS,
        "cooldown_bars": PIVOT_RETEST_COOLDOWN_BARS,
        "note": "Paper-observe SHADOW | Enforced A+ only (>=p85) | 1.5 ATR SL, Trail 2m EMA9 (>=3m, 60m) | Live OOS gate: 30-50 trades",
    }

    bundle["version"] = "v1.3"
    bundle["updated_utc"] = datetime.now(timezone.utc).isoformat()
    bundle["specialists"]["long_pivot_retest_60m"] = spec_payload

    # Preserve existing required_features order and append any new features cleanly
    req_feats = list(bundle.get("required_features", []))
    for f in PIVOT_RETEST_FEATURES_52:
        if f not in req_feats:
            req_feats.append(f)
    bundle["required_features"] = req_feats

    joblib.dump(bundle, BUNDLE_PATH)
    print(f"\n[4/4] Saved {BUNDLE_PATH} (version={bundle['version']})")
    print(f"      1m specialists: {list(bundle['specialists'].keys())}")
    print(f"      1s specialists: {list(bundle['specialists_1s'].keys())}")
    print(f"      long_pivot_retest_60m thr_alert/thr_a_plus (p85) = {thr_a_plus:.4f} | features = {len(PIVOT_RETEST_FEATURES_52)}")


if __name__ == "__main__":
    main()
