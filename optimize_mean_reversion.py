r"""
Mean-Reversion Specialist Optimizer — Globex VWAP Bands + Lockbox (Phase 4)
===========================================================================

Design Decisions & Lessons Learned Carried Forward:
* Untouched Lockbox Protocol: Splits chronologically into 75% Development
  (3-fold expanding walk-forward) and 25% Untouched Lockbox. Only the Top 3
  Development winners per (side, stop_atr) are unlocked on the Lockbox.
* Discrete, Debounced Triggers (No Continuous-State Noise):
  Instead of scoring every minute near a band, triggers only when price is
  stretched to/beyond Globex VWAP ±1σ and prints an exhaustion/rejection bar:
    - Long MR (Fade Flush): `vwap_z <= -1.0` (or low tags -1σ/-2σ/-3σ) AND
      bullish rejection (`close > open` and `close_pos_in_bar >= 0.55`).
    - Short MR (Fade Pop) : `vwap_z >= +1.0` (or high tags +1σ/+2σ/+3σ) AND
      bearish rejection (`close < open` and `close_pos_in_bar <= 0.45`).
  Debounced with a 3-bar cooldown per side so consecutive bars don't double-count.
* Mean-Reversion-Specific Microstructure Features:
  - `vwap_band_level`: Which band was tagged (`1`, `2`, or `3` std dev).
  - `dist_to_vwap_atr`: Room back to VWAP measured in ATR units (ensures
    there is actually enough space for a 2 ATR reversion).
  - `delta_div_long` / `delta_div_short`: 1-second order flow absorption /
    divergence (e.g., price at 5m low while final 15s/60s delta turns positive).
  - `wick_rejection_score`: Lower wick ratio (Longs) or upper wick ratio (Shorts).
* True Realized-R Accounting & Friction: Uses mark-to-market exit on 15-minute
  timeouts and subtracts 0.50pt (2 ticks) round-trip slippage in R-multiples.
* Leak-Free Feature Pruning & Multi-Family Search: Drops collinear features
  (`|corr| > 0.85`) and tests `Top-K = 10, 20, 35, All` strictly inside each
  training fold across L2/L1 Logistic Regression, Direct Net-R Ridge Regression,
  Ultra-Shallow LightGBM, and ExtraTrees.
* Clean Sklearn 1.8 Syntax & Defragmented DataFrames: Uses `l1_ratio=0/1`
  instead of deprecated `penalty=` and single-pass `pd.concat`.
* Volatility Regime Diagnostics: Prints Lockbox performance both overall and
  specifically for `ATR < 30` (your primary low-vol VWAP band environment).
* Persistence: Saves full Dev leaderboard to `data\mr_opt_leaderboard.csv` and
  Top-3 Lockbox-tested models per bucket to `data\best_mr_models.joblib`.
"""

from pathlib import Path
import time
import warnings
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# Reuse verified ETL, feature engineering, barrier math, and selection utilities
from train_regime_v2 import load_and_join_data, engineer_features
from train_trend_specialists import filter_trading_windows
from train_trend_specialists_v3 import (
    add_v3_features,
    debounce_mask_by_day,
    calc_profit_factor,
    COOLDOWN_BARS,
)
from optimize_fresh_breaks import (
    compute_barrier_for_stop,
    select_features_train_only,
    score_model,
    DEV_FRAC,
    N_DEV_BLOCKS,
    STOP_ATRS,
    TARGET_ATR,
    TOP_K_GRID,
    TOP_PCT_EVAL,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
LEADERBOARD_OUT = DATA_DIR / "mr_opt_leaderboard.csv"
BEST_MODEL_OUT = DATA_DIR / "best_mr_models.joblib"


from features.triggers import add_mr_features_and_triggers


def get_clean_model_candidates() -> list[tuple[str, str, callable]]:
    """
    Multi-family model candidates using clean scikit-learn 1.8 syntax (no deprecation warnings).
    """
    candidates = []

    # 1. L2 Logistic Regression (l1_ratio=0)
    for c_val in (0.01, 0.1, 1.0):
        candidates.append((
            f"LogReg_L2_C{c_val}",
            "clf",
            lambda c=c_val: Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
                ("clf", LogisticRegression(C=c, l1_ratio=0, max_iter=1000, random_state=42)),
            ]),
        ))

    # 2. L1 Sparse Logistic Regression (l1_ratio=1)
    for c_val in (0.05, 0.2):
        candidates.append((
            f"LogReg_L1_C{c_val}",
            "clf",
            lambda c=c_val: Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
                ("clf", LogisticRegression(C=c, l1_ratio=1, solver="liblinear", max_iter=1000, random_state=42)),
            ]),
        ))

    # 3. Direct Net-R Ridge Regression (proven strongest generalizer in Fresh Break tests)
    for alpha in (50.0, 250.0, 1000.0):
        candidates.append((
            f"Ridge_NetR_A{int(alpha)}",
            "reg",
            lambda a=alpha: Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
                ("reg", Ridge(alpha=a, random_state=42)),
            ]),
        ))

    # 4. Ultra-Shallow LightGBM (depth 2 & depth 3)
    candidates.append((
        "LGBM_Depth2",
        "clf",
        lambda: lgb.LGBMClassifier(
            objective="binary", n_estimators=150, learning_rate=0.02,
            max_depth=2, num_leaves=4, min_child_samples=50,
            colsample_bytree=0.6, subsample=0.8, reg_alpha=3.0, reg_lambda=15.0,
            random_state=42, n_jobs=-1, verbose=-1,
        ),
    ))
    candidates.append((
        "LGBM_Depth3",
        "clf",
        lambda: lgb.LGBMClassifier(
            objective="binary", n_estimators=200, learning_rate=0.02,
            max_depth=3, num_leaves=7, min_child_samples=40,
            colsample_bytree=0.6, subsample=0.8, reg_alpha=3.0, reg_lambda=15.0,
            random_state=42, n_jobs=-1, verbose=-1,
        ),
    ))

    # 5. ExtraTrees (randomized splits)
    candidates.append((
        "ExtraTrees_D4",
        "clf",
        lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=300, max_depth=4, min_samples_leaf=30,
                max_features="sqrt", random_state=42, n_jobs=-1,
            )),
        ]),
    ))

    return candidates


def main():
    t0 = time.time()

    # 1. Load 1-minute + 1-second microstructure data and engineer all features + MR triggers
    df = load_and_join_data()
    df, base_features = engineer_features(df)
    df, added_features = add_v3_features(df)
    df, mr_features = add_mr_features_and_triggers(df)

    all_features = base_features + added_features + mr_features + ["atr_14"]
    wdf_base = filter_trading_windows(df).reset_index(drop=True)

    # 2. Strict chronological split: 75% Development vs. 25% Untouched Lockbox
    all_days = sorted(wdf_base["trading_day"].unique())
    dev_cut = int(len(all_days) * DEV_FRAC)
    dev_days = all_days[:dev_cut]
    lockbox_days = set(all_days[dev_cut:])

    dev_blocks = np.array_split(dev_days, N_DEV_BLOCKS)
    dev_folds = []
    for k in range(1, N_DEV_BLOCKS):
        tr_d = set(np.concatenate(dev_blocks[:k]).tolist())
        va_d = set(dev_blocks[k].tolist())
        dev_folds.append((tr_d, va_d))

    print(f"\nSplit: Development={len(dev_days)} days ({dev_days[0]}..{dev_days[-1]}) | "
          f"Untouched Lockbox={len(lockbox_days)} days ({min(lockbox_days)}..{max(lockbox_days)})")

    candidates = get_clean_model_candidates()
    leaderboard_rows = []
    best_lockbox_bundle = {}

    # 3. Search across Stop Geometries x Sides x Top-K Feature Subsets x Model Families
    for stop_atr in STOP_ATRS:
        print(f"\n{'='*76}\nMean-Reversion Search: Stop={stop_atr} ATR | Target={TARGET_ATR} ATR (Reward={TARGET_ATR/stop_atr:.2f}R)\n{'='*76}")
        barriers = compute_barrier_for_stop(df, stop_atr=stop_atr, target_atr=TARGET_ATR)
        wdf = filter_trading_windows(pd.concat([df, barriers], axis=1)).dropna(subset=["long_win", "short_win"]).reset_index(drop=True)

        for side in ("long", "short"):
            sdf = wdf[wdf[f"{side}_mr"]].copy()
            dev_df = sdf[sdf["trading_day"].isin(set(dev_days))].copy()
            lock_df = sdf[sdf["trading_day"].isin(lockbox_days)].copy()

            win_col = f"{side}_win"
            r_col = f"{side}_net_r"

            dev_raw_ev = dev_df[r_col].mean()
            lock_raw_ev = lock_df[r_col].mean()
            print(f"\n[{side.upper()} VWAP MR | Stop={stop_atr} ATR] Dev N={len(dev_df)} (Raw EV={dev_raw_ev:+.3f}R) | "
                  f"Lockbox N={len(lock_df)} (Raw EV={lock_raw_ev:+.3f}R)")

            side_results = []

            for top_k in TOP_K_GRID:
                # Pre-compute leak-free feature subsets strictly inside each Dev fold
                fold_feats = []
                for tr_d, va_d in dev_folds:
                    tr_sub = dev_df[dev_df["trading_day"].isin(tr_d)]
                    feats = select_features_train_only(tr_sub[all_features], tr_sub[r_col].values, top_k=top_k)
                    fold_feats.append(feats)

                for model_name, task_type, factory in candidates:
                    oof_r, oof_w, oof_top_mask, fold_evs = [], [], [], []

                    for (tr_d, va_d), feats in zip(dev_folds, fold_feats):
                        tr_sub = dev_df[dev_df["trading_day"].isin(tr_d)]
                        va_sub = dev_df[dev_df["trading_day"].isin(va_d)]

                        y_tr = tr_sub[win_col].astype(int).values if task_type == "clf" else tr_sub[r_col].values
                        X_tr = tr_sub[feats].replace([np.inf, -np.inf], np.nan)
                        X_va = va_sub[feats].replace([np.inf, -np.inf], np.nan)

                        model = factory()
                        model.fit(X_tr, y_tr)
                        scores = score_model(model, X_va, task_type)

                        thr = np.percentile(scores, TOP_PCT_EVAL)
                        m_top = scores >= thr

                        r_va = va_sub[r_col].values
                        w_va = va_sub[win_col].values
                        oof_r.append(r_va)
                        oof_w.append(w_va)
                        oof_top_mask.append(m_top)
                        fold_evs.append(r_va[m_top].mean())

                    all_r = np.concatenate(oof_r)
                    all_w = np.concatenate(oof_w)
                    all_m = np.concatenate(oof_top_mask)

                    dev_top_ev = all_r[all_m].mean()
                    dev_top_pf = calc_profit_factor(all_r[all_m])
                    dev_top_wr = all_w[all_m].mean()
                    pos_folds = sum(1 for ev in fold_evs if ev > 0)

                    row = {
                        "side": side,
                        "stop_atr": stop_atr,
                        "model": model_name,
                        "task": task_type,
                        "top_k": top_k,
                        "dev_raw_ev": round(dev_raw_ev, 4),
                        "dev_top25_ev": round(dev_top_ev, 4),
                        "dev_top25_pf": round(dev_top_pf, 3),
                        "dev_top25_wr": round(dev_top_wr, 3),
                        "dev_pos_folds": f"{pos_folds}/3",
                        "factory": factory,
                    }
                    side_results.append(row)
                    leaderboard_rows.append({k: v for k, v in row.items() if k != "factory"})

            # Rank strictly by Development Top-25% Net EV and evaluate Top 3 on Untouched Lockbox
            side_results.sort(key=lambda r: r["dev_top25_ev"], reverse=True)
            top3 = side_results[:3]

            print(f"  Top 3 Development Winners -> Evaluated on UNTOUCHED LOCKBOX (N={len(lock_df)}):")
            bucket_models = []
            for rank, cfg in enumerate(top3, 1):
                sel_feats = select_features_train_only(dev_df[all_features], dev_df[r_col].values, top_k=cfg["top_k"])
                y_dev = dev_df[win_col].astype(int).values if cfg["task"] == "clf" else dev_df[r_col].values
                X_dev = dev_df[sel_feats].replace([np.inf, -np.inf], np.nan)
                X_lock = lock_df[sel_feats].replace([np.inf, -np.inf], np.nan)

                model = cfg["factory"]()
                model.fit(X_dev, y_dev)

                dev_scores = score_model(model, X_dev, cfg["task"])
                thr = np.percentile(dev_scores, TOP_PCT_EVAL)

                lock_scores = score_model(model, X_lock, cfg["task"])
                m_lock = lock_scores >= thr
                n_lock = int(m_lock.sum())

                if n_lock > 0:
                    lk_ev = lock_df[r_col].values[m_lock].mean()
                    lk_pf = calc_profit_factor(lock_df[r_col].values[m_lock])
                    lk_wr = lock_df[win_col].values[m_lock].mean()

                    # Low-volatility (ATR < 30) Lockbox sub-slice
                    m_low = m_lock & (lock_df["atr_14"].values < 30.0)
                    low_str = (
                        f" | ATR<30: n={int(m_low.sum()):2d}, EV={lock_df[r_col].values[m_low].mean():+.3f}R"
                        if m_low.sum() > 0 else ""
                    )
                else:
                    lk_ev, lk_pf, lk_wr, low_str = np.nan, np.nan, np.nan, ""

                print(
                    f"    #{rank} {cfg['model']:16s} (K={cfg['top_k']:3d}) | "
                    f"Dev EV={cfg['dev_top25_ev']:+.3f}R (PF {cfg['dev_top25_pf']:.2f}, {cfg['dev_pos_folds']}) -> "
                    f"LOCKBOX: n={n_lock:3d}, WR={lk_wr*100:4.1f}%, EV={lk_ev:+.3f}R, PF={lk_pf:.2f}{low_str}"
                )

                bucket_models.append({
                    "rank": rank,
                    "name": cfg["model"],
                    "model": model,
                    "features": sel_feats,
                    "task": cfg["task"],
                    "threshold": float(thr),
                    "stop_atr": stop_atr,
                    "target_atr": TARGET_ATR,
                    "dev_ev": cfg["dev_top25_ev"],
                    "lockbox_ev": float(lk_ev) if np.isfinite(lk_ev) else None,
                    "lockbox_pf": float(lk_pf) if np.isfinite(lk_pf) else None,
                })

            best_lockbox_bundle[f"{side}_mr_stop{stop_atr}"] = bucket_models

    pd.DataFrame(leaderboard_rows).to_csv(LEADERBOARD_OUT, index=False)
    joblib.dump(best_lockbox_bundle, BEST_MODEL_OUT)
    print(f"\nDone in {time.time() - t0:.1f}s.")
    print(f"Saved full MR Development leaderboard to {LEADERBOARD_OUT}")
    print(f"Saved Top-3 Lockbox-tested MR models per bucket to {BEST_MODEL_OUT}")


if __name__ == "__main__":
    main()