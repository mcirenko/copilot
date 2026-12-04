r"""
Unified Live Copilot Bundle Builder (Phase 5A)
==============================================

Design Decisions & Lessons Learned Carried Forward:
* Verified Roster Only: Packages exclusively the models that cleared the
  untouched 66-day Lockbox net of 2-tick slippage:
    1. Regime Engine        : `regime_model_v2` (3-class Chop / Trend Up / Down)
    2. Trend Short          : `short_fb_stop1.0` (exact #1 Dev winner read from
                              `data\opt_leaderboard.csv`, +0.094R / PF 1.15 Lockbox)
    3. Mean-Reversion Long  : `long_mr_stop1.5` (`LogReg_L2_C1.0`, K=999,
                              +0.091R / PF 1.19 Lockbox; +0.105R when ATR < 30)
    4. Mean-Reversion Short : `short_mr_stop1.5` (`Ridge_NetR_A1000`, K=999,
                              +0.119R / PF 1.26 Lockbox)
  Long Fresh Breaks are intentionally excluded after failing the Lockbox.
* Leak-Free OOF Threshold Calibration: Instead of setting live alert thresholds
  from in-sample scores (which inflates cutoffs for tree models), runs 5-fold
  `GroupKFold` by `trading_day` across 100% of data and computes:
    - `thr_alert` (75th OOF percentile — matches the Top-25% Lockbox tier)
    - `thr_a_plus` (85th OOF percentile — High-Conviction A+ tier)
    - `oof_quantiles` (21-point lookup curve from p0..p100 so the live dashboard
      can convert any raw model score into a clean 0–100 Percentile Rank).
* Clean Feature Deduplication & Raw Docstrings: Uses `r " " "` docstrings to avoid
  Python 3.13 escape warnings, clean scikit-learn 1.8 syntax (`l1_ratio=0/1`),
  and preserves the exact feature list required by each specialist.
* Single-File Deployment Artifact: Writes everything (Regime Engine + 3 refit
  Specialists + thresholds + quantile curves + execution metadata) to
  `data\copilot_live_bundle.joblib` so the live server loads one file at startup.
"""

from datetime import datetime, timezone
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

# Reuse verified Phase 3 & Phase 4 pipelines
from train_regime_v2 import load_and_join_data, engineer_features
from train_trend_specialists import filter_trading_windows, HORIZON_BARS
from train_trend_specialists_v3 import add_v3_features, calc_profit_factor, COOLDOWN_BARS, SLIPPAGE_PTS
from validate_fresh_breaks import add_fresh_break_triggers
from optimize_fresh_breaks import compute_barrier_for_stop, select_features_train_only, score_model
from optimize_mean_reversion import add_mr_features_and_triggers, get_clean_model_candidates

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
REGIME_MODEL_PATH = DATA_DIR / "regime_model_v2.joblib"
FB_LEADERBOARD_PATH = DATA_DIR / "opt_leaderboard.csv"
LIVE_BUNDLE_OUT = DATA_DIR / "copilot_live_bundle.joblib"

TARGET_ATR = 2.0
ALERT_PCT = 75     # Standard alert cutoff (Top 25%, matching Lockbox validation)
A_PLUS_PCT = 85    # High-conviction A+ cutoff (Top 15%)


def lookup_fb_short_winner() -> tuple[str, int]:
    """
    Read the exact #1 Development winner for `short` + `stop_atr=1.0` from
    `data\opt_leaderboard.csv` so the live bundle matches the verified Lockbox winner.
    """
    if FB_LEADERBOARD_PATH.exists():
        lb = pd.read_csv(FB_LEADERBOARD_PATH)
        sub = lb[(lb["side"] == "short") & (lb["stop_atr"] == 1.0)].sort_values(
            "dev_top25_ev", ascending=False
        )
        if len(sub) > 0:
            best = sub.iloc[0]
            return str(best["model"]), int(best["top_k"])
    # Safe fallback if leaderboard CSV was moved
    return "Ridge_NetR_A250", 10


def calibrate_and_fit_specialist(
    sdf: pd.DataFrame,
    candidate_features: list[str],
    win_col: str,
    r_col: str,
    model_name: str,
    top_k: int,
    candidate_map: dict,
    stop_atr: float,
    meta_label: str,
) -> dict:
    """
    1. Run 5-fold day-grouped OOF cross-validation (with leak-free feature
       selection inside each fold) to calibrate live alert thresholds and
       percentile lookup curves without in-sample optimism.
    2. Select final features and refit the deployment model on 100% of triggers.
    """
    if model_name not in candidate_map:
        raise ValueError(f"Model '{model_name}' not found in clean candidate map.")

    task_type, factory = candidate_map[model_name]
    sdf = sdf.dropna(subset=[win_col, r_col]).reset_index(drop=True)

    # --- Step 1: 5-Fold Day-Grouped OOF Calibration ---
    gkf = GroupKFold(n_splits=5)
    oof_scores = np.full(len(sdf), np.nan, dtype=np.float64)
    groups = sdf["trading_day"].values

    for tr_idx, va_idx in gkf.split(sdf, sdf[win_col], groups):
        tr_sub = sdf.iloc[tr_idx]
        va_sub = sdf.iloc[va_idx]

        fold_feats = select_features_train_only(
            tr_sub[candidate_features], tr_sub[r_col].values, top_k=top_k
        )
        y_tr = tr_sub[win_col].astype(int).values if task_type == "clf" else tr_sub[r_col].values
        X_tr = tr_sub[fold_feats].replace([np.inf, -np.inf], np.nan)
        X_va = va_sub[fold_feats].replace([np.inf, -np.inf], np.nan)

        m = factory()
        m.fit(X_tr, y_tr)
        oof_scores[va_idx] = score_model(m, X_va, task_type)

    # Calibrate thresholds & 0..100 percentile curve strictly from OOF scores
    thr_alert = float(np.percentile(oof_scores, ALERT_PCT))
    thr_a_plus = float(np.percentile(oof_scores, A_PLUS_PCT))
    pct_grid = np.linspace(0, 100, 21)
    oof_quantiles = [float(np.percentile(oof_scores, p)) for p in pct_grid]

    # Compute full-year OOF performance diagnostics above thr_alert
    m_alert = oof_scores >= thr_alert
    oof_ev = float(sdf[r_col].values[m_alert].mean())
    oof_pf = float(calc_profit_factor(sdf[r_col].values[m_alert]))
    oof_wr = float(sdf[win_col].values[m_alert].mean())

    # --- Step 2: Final Deployment Fit on 100% of Historical Triggers ---
    final_feats = select_features_train_only(
        sdf[candidate_features], sdf[r_col].values, top_k=top_k
    )
    y_full = sdf[win_col].astype(int).values if task_type == "clf" else sdf[r_col].values
    X_full = sdf[final_feats].replace([np.inf, -np.inf], np.nan)

    final_model = factory()
    final_model.fit(X_full, y_full)

    print(
        f"  [{meta_label:16s}] {model_name:16s} | N={len(sdf):4d} | Feats={len(final_feats):2d} | "
        f"OOF Alert(>=p{ALERT_PCT}): WR={oof_wr*100:4.1f}%, EV={oof_ev:+.3f}R, PF={oof_pf:.2f} | "
        f"Thr={thr_alert:.4f} (A+={thr_a_plus:.4f})"
    )

    return {
        "name": meta_label,
        "model_type": model_name,
        "task": task_type,
        "model": final_model,
        "features": final_feats,
        "stop_atr": stop_atr,
        "target_atr": TARGET_ATR,
        "horizon_bars": HORIZON_BARS,
        "thr_alert": thr_alert,
        "thr_a_plus": thr_a_plus,
        "pct_grid": pct_grid.tolist(),
        "oof_quantiles": oof_quantiles,
        "oof_stats": {
            "n_total": int(len(sdf)),
            "n_alert": int(m_alert.sum()),
            "wr": round(oof_wr, 4),
            "net_ev": round(oof_ev, 4),
            "pf": round(oof_pf, 3),
        },
    }


def main():
    print("1. Loading 1-minute + 1-second microstructure dataset...")
    df = load_and_join_data()
    df, base_features = engineer_features(df)
    df, added_features = add_v3_features(df)
    df = add_fresh_break_triggers(df)
    df, mr_features = add_mr_features_and_triggers(df)

    # Deduplicated feature pools matching Phase 4 exact inputs
    fb_pool = list(dict.fromkeys(base_features + added_features + ["atr_14"]))
    mr_pool = list(dict.fromkeys(base_features + added_features + mr_features + ["atr_14"]))

    print("2. Computing conservative realized-R barrier labels (1.0 ATR and 1.5 ATR stops)...")
    b_stop10 = compute_barrier_for_stop(df, stop_atr=1.0, target_atr=TARGET_ATR)
    b_stop15 = compute_barrier_for_stop(df, stop_atr=1.5, target_atr=TARGET_ATR)

    # Filter to target live trading windows: 06:00-09:00 ET and 09:45-11:30 ET
    wdf_10 = filter_trading_windows(pd.concat([df, b_stop10], axis=1)).reset_index(drop=True)
    wdf_15 = filter_trading_windows(pd.concat([df, b_stop15], axis=1)).reset_index(drop=True)

    # Map clean sklearn 1.8 candidate factories by name
    candidate_map = {name: (task, fn) for name, task, fn in get_clean_model_candidates()}

    # Resolve exact verified Trend Short winner from Phase 4 leaderboard
    fb_short_model, fb_short_k = lookup_fb_short_winner()

    print("\n3. Calibrating OOF thresholds and refitting 3 verified Specialists on 100% of data...")
    specialists = {}

    # Specialist 1: Trend Short Fresh Break (1.0 ATR stop -> 2.0 ATR target)
    specialists["short_fb_stop1.0"] = calibrate_and_fit_specialist(
        sdf=wdf_10[wdf_10["short_fb"]],
        candidate_features=fb_pool,
        win_col="short_win",
        r_col="short_net_r",
        model_name=fb_short_model,
        top_k=fb_short_k,
        candidate_map=candidate_map,
        stop_atr=1.0,
        meta_label="short_fb_stop1.0",
    )

    # Specialist 2: Mean-Reversion Long VWAP Band (1.5 ATR stop -> 2.0 ATR target)
    specialists["long_mr_stop1.5"] = calibrate_and_fit_specialist(
        sdf=wdf_15[wdf_15["long_mr"]],
        candidate_features=mr_pool,
        win_col="long_win",
        r_col="long_net_r",
        model_name="LogReg_L2_C1.0",
        top_k=999,
        candidate_map=candidate_map,
        stop_atr=1.5,
        meta_label="long_mr_stop1.5",
    )

    # Specialist 3: Mean-Reversion Short VWAP Band (1.5 ATR stop -> 2.0 ATR target)
    specialists["short_mr_stop1.5"] = calibrate_and_fit_specialist(
        sdf=wdf_15[wdf_15["short_mr"]],
        candidate_features=mr_pool,
        win_col="short_win",
        r_col="short_net_r",
        model_name="Ridge_NetR_A1000",
        top_k=999,
        candidate_map=candidate_map,
        stop_atr=1.5,
        meta_label="short_mr_stop1.5",
    )

    # Load Regime Engine v2 so everything ships in one artifact
    regime_bundle = joblib.load(REGIME_MODEL_PATH)

    # Union of all unique features needed by Regime Engine + all 3 Specialists
    required_features = sorted(
        set(regime_bundle["features"])
        | set(specialists["short_fb_stop1.0"]["features"])
        | set(specialists["long_mr_stop1.5"]["features"])
        | set(specialists["short_mr_stop1.5"]["features"])
    )

    live_bundle = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "version": "copilot_v1.0",
        "regime": regime_bundle,
        "specialists": specialists,
        "required_features": required_features,
        "config": {
            "windows_et": [("06:00", "09:00"), ("09:45", "11:30")],
            "cooldown_bars": COOLDOWN_BARS,
            "slippage_pts": SLIPPAGE_PTS,
            "mini_atr_cutoff": 30.0,
        },
    }

    joblib.dump(live_bundle, LIVE_BUNDLE_OUT)
    size_kb = LIVE_BUNDLE_OUT.stat().st_size / 1024
    print(f"\nSaved unified live bundle to {LIVE_BUNDLE_OUT} ({size_kb:.1f} KB)")
    print(f"Total unique features required at inference: {len(required_features)}")


if __name__ == "__main__":
    main()