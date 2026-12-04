r"""
Fresh Break Systematic Model & Feature Optimizer — Nested Walk-Forward + Lockbox (Phase 4)
==========================================================================================

Design Decisions & Summary:
* Anti-Overfitting Protocol (Untouched Lockbox):
  - Splits all trading days chronologically: First 75% = Development Set (~195 days),
    Final 25% = Untouched Lockbox (~66 days).
  - All feature selection, hyperparameter search, and model-family comparisons run
    strictly via 3-fold expanding walk-forward *inside* the Development Set.
  - Only the Top 3 winners per (side, stop_atr) are evaluated on the Lockbox at the
    very end to test whether the discovered edge generalizes out-of-sample.
* Leak-Free Feature Selection (Inside Every Fold):
  - Step 1: Drops highly collinear features (`|corr| > 0.85`) using training-fold
    correlations only.
  - Step 2: Ranks remaining features by univariate correlation / LightGBM gain
    strictly on the training fold and evaluates `Top-K` subsets (`K = 10, 20, 35, All`).
* Multi-Family Model Search (No Assumptions):
  - Linear Classifiers: L2 Logistic Regression (`C = 0.01, 0.1, 1.0`) and L1 Sparse
    Logistic Regression (`C = 0.05, 0.2`) with median imputation + robust scaling.
  - Tree Classifiers: Ultra-shallow LightGBM (`depth=2` and `depth=3`) and
    ExtraTrees (`depth=4`, high leaf regularization).
  - Direct Net-R Regression: Ridge Regression (`alpha = 50, 250, 1000`) trained
    directly on realized Net-R instead of binary win/loss, aligning the loss
    function with Expected Value.
* Stop-Loss Geometry Search:
  - Evaluates both `1.0 ATR` and `1.5 ATR` stops against a `2.0 ATR` target
    (15-minute horizon, true mark-to-market timeouts, net of 2-tick slippage).
* Persistence:
  - Saves the full Development search leaderboard to `data\opt_leaderboard.csv`
    and the best Lockbox-validated model bundle to `data\best_fresh_break_models.joblib`.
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

# Reuse verified ETL, feature engineering, and trigger utilities
from train_regime_v2 import load_and_join_data, engineer_features
from train_trend_specialists import filter_trading_windows, HORIZON_BARS
from train_trend_specialists_v3 import add_v3_features, calc_profit_factor, SLIPPAGE_PTS
from validate_fresh_breaks import add_fresh_break_triggers

warnings.filterwarnings("ignore", category=UserWarning)

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
LEADERBOARD_OUT = DATA_DIR / "opt_leaderboard.csv"
BEST_MODEL_OUT = DATA_DIR / "best_fresh_break_models.joblib"

# Search space configuration
DEV_FRAC = 0.75                 # 75% Development (inner walk-forward), 25% Lockbox
N_DEV_BLOCKS = 4                # 4 chronological blocks in Dev -> 3 expanding folds
STOP_ATRS = (1.0, 1.5)          # Test tight 1.0 ATR vs. breathing-room 1.5 ATR stop
TARGET_ATR = 2.0                # Core scalp reward target
TOP_K_GRID = (10, 20, 35, 999)  # 999 = keep all post-correlation-pruned features
CORR_THRESHOLD = 0.85           # Drop redundant features above this |correlation|
TOP_PCT_EVAL = 75               # Evaluate Top-25% highest-ranked signals (75th percentile)


def compute_barrier_for_stop(df: pd.DataFrame, stop_atr: float, target_atr: float = TARGET_ATR) -> pd.DataFrame:
    """
    Compute binary win target and true realized Net-R (with 2-tick slippage and
    mark-to-market timeouts) for a given (stop_atr, target_atr) geometry.
    """
    n = len(df)
    out = {
        "long_win": np.full(n, np.nan, dtype=np.float32),
        "long_net_r": np.full(n, np.nan, dtype=np.float32),
        "short_win": np.full(n, np.nan, dtype=np.float32),
        "short_net_r": np.full(n, np.nan, dtype=np.float32),
    }

    reward_r = target_atr / stop_atr

    for _, grp in df.groupby("trading_day", sort=False):
        idx = grp.index.values
        c = grp["close"].values
        h = grp["high"].values
        l = grp["low"].values
        atr = grp["atr_14"].values
        m = len(idx)

        for i in range(m - HORIZON_BARS):
            entry = c[i]
            a = atr[i]
            if not np.isfinite(a) or a <= 0:
                continue

            stop_dist = stop_atr * a
            tgt_dist = target_atr * a
            friction_r = SLIPPAGE_PTS / stop_dist

            fh = h[i + 1 : i + 1 + HORIZON_BARS]
            fl = l[i + 1 : i + 1 + HORIZON_BARS]
            exit_mtm = c[i + HORIZON_BARS]

            # --- LONG ---
            s_hits = np.flatnonzero(fl <= entry - stop_dist)
            t_hits = np.flatnonzero(fh >= entry + tgt_dist)
            fs = int(s_hits[0]) if len(s_hits) > 0 else HORIZON_BARS + 1
            ft = int(t_hits[0]) if len(t_hits) > 0 else HORIZON_BARS + 1

            if ft < fs and ft < HORIZON_BARS:
                out["long_win"][idx[i]] = 1.0
                out["long_net_r"][idx[i]] = reward_r - friction_r
            elif fs <= ft and fs < HORIZON_BARS:
                out["long_win"][idx[i]] = 0.0
                out["long_net_r"][idx[i]] = -1.0 - friction_r
            else:
                out["long_win"][idx[i]] = 0.0
                out["long_net_r"][idx[i]] = ((exit_mtm - entry) / stop_dist) - friction_r

            # --- SHORT ---
            s_hits = np.flatnonzero(fh >= entry + stop_dist)
            t_hits = np.flatnonzero(fl <= entry - tgt_dist)
            fs = int(s_hits[0]) if len(s_hits) > 0 else HORIZON_BARS + 1
            ft = int(t_hits[0]) if len(t_hits) > 0 else HORIZON_BARS + 1

            if ft < fs and ft < HORIZON_BARS:
                out["short_win"][idx[i]] = 1.0
                out["short_net_r"][idx[i]] = reward_r - friction_r
            elif fs <= ft and fs < HORIZON_BARS:
                out["short_win"][idx[i]] = 0.0
                out["short_net_r"][idx[i]] = -1.0 - friction_r
            else:
                out["short_win"][idx[i]] = 0.0
                out["short_net_r"][idx[i]] = ((entry - exit_mtm) / stop_dist) - friction_r

    return pd.DataFrame(out, index=df.index)


def select_features_train_only(X_tr: pd.DataFrame, y_tr: np.ndarray, top_k: int) -> list[str]:
    """
    Leak-free feature selection executed strictly on the training fold:
      1. Drop columns with >30% NaN or zero variance.
      2. Rank features by absolute Spearman/Pearson correlation with target.
      3. Greedily keep highest-ranked features whose |corr| with already-kept
         features is below CORR_THRESHOLD, up to `top_k`.
    """
    # Replace inf with NaN and fill with training median
    X_clean = X_tr.replace([np.inf, -np.inf], np.nan)
    valid_cols = [c for c in X_clean.columns if X_clean[c].isna().mean() < 0.30 and X_clean[c].std() > 1e-9]
    X_fill = X_clean[valid_cols].fillna(X_clean[valid_cols].median())

    # Univariate signal ranking against training target
    y_series = pd.Series(y_tr, index=X_fill.index)
    scores = X_fill.apply(lambda col: abs(col.corr(y_series))).fillna(0.0).sort_values(ascending=False)
    ranked_cols = scores.index.tolist()

    if top_k >= len(ranked_cols):
        # Still apply correlation pruning to remove near-duplicate features
        limit = len(ranked_cols)
    else:
        limit = top_k

    corr_matrix = X_fill[ranked_cols].corr().abs()
    selected = []
    for col in ranked_cols:
        if len(selected) >= limit:
            break
        if not selected or (corr_matrix.loc[col, selected] < CORR_THRESHOLD).all():
            selected.append(col)
    return selected


def get_model_candidates() -> list[tuple[str, str, callable]]:
    """
    Return list of (model_name, task_type, factory_fn).
    task_type is 'clf' (binary win probability) or 'reg' (direct Net-R prediction).
    """
    candidates = []

    # 1. L2 Logistic Regression (linear boundary, strong regularization)
    for c_val in (0.01, 0.1, 1.0):
        candidates.append((
            f"LogReg_L2_C{c_val}",
            "clf",
            lambda c=c_val: Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
                ("clf", LogisticRegression(C=c, penalty="l2", max_iter=1000, random_state=42)),
            ]),
        ))

    # 2. L1 Sparse Logistic Regression (automatic feature zeroing)
    for c_val in (0.05, 0.2):
        candidates.append((
            f"LogReg_L1_C{c_val}",
            "clf",
            lambda c=c_val: Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", RobustScaler()),
                ("clf", LogisticRegression(C=c, penalty="l1", solver="liblinear", max_iter=1000, random_state=42)),
            ]),
        ))

    # 3. Direct Net-R Ridge Regression (optimizes expected R directly)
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

    # 4. Ultra-Shallow LightGBM (depth 2, max 4 leaves)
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

    # 5. Shallow LightGBM (depth 3, max 7 leaves)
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

    # 6. ExtraTrees (randomized splits, high variance reduction)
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


def score_model(model, X: pd.DataFrame, task_type: str) -> np.ndarray:
    """Return continuous ranking score (probability for clf, predicted Net-R for reg)."""
    X_clean = X.replace([np.inf, -np.inf], np.nan)
    if task_type == "clf":
        return model.predict_proba(X_clean)[:, 1]
    return model.predict(X_clean)


def main():
    t0 = time.time()

    # 1. Load 1-minute + 1-second microstructure data and engineer all v3 features
    df = load_and_join_data()
    df, base_features = engineer_features(df)
    df, added_features = add_v3_features(df)
    df = add_fresh_break_triggers(df)

    all_features = base_features + added_features + ["atr_14"]
    wdf_base = filter_trading_windows(df).reset_index(drop=True)

    # 2. Strict chronological split: 75% Development vs. 25% Untouched Lockbox
    all_days = sorted(wdf_base["trading_day"].unique())
    dev_cut = int(len(all_days) * DEV_FRAC)
    dev_days = all_days[:dev_cut]
    lockbox_days = set(all_days[dev_cut:])

    # Build 3 expanding inner walk-forward folds inside Development Set
    dev_blocks = np.array_split(dev_days, N_DEV_BLOCKS)
    dev_folds = []
    for k in range(1, N_DEV_BLOCKS):
        tr_d = set(np.concatenate(dev_blocks[:k]).tolist())
        va_d = set(dev_blocks[k].tolist())
        dev_folds.append((tr_d, va_d))

    print(f"\nSplit: Development={len(dev_days)} days ({dev_days[0]}..{dev_days[-1]}) | "
          f"Untouched Lockbox={len(lockbox_days)} days ({min(lockbox_days)}..{max(lockbox_days)})")

    candidates = get_model_candidates()
    leaderboard_rows = []
    best_lockbox_bundle = {}

    # 3. Search across Stop Geometries x Sides x Top-K Feature Subsets x Model Families
    for stop_atr in STOP_ATRS:
        print(f"\n{'='*72}\nTesting Stop Geometry: Stop={stop_atr} ATR | Target={TARGET_ATR} ATR (Reward={TARGET_ATR/stop_atr:.2f}R)\n{'='*72}")
        barriers = compute_barrier_for_stop(df, stop_atr=stop_atr, target_atr=TARGET_ATR)
        wdf = filter_trading_windows(pd.concat([df, barriers], axis=1)).dropna(subset=["long_win", "short_win"]).reset_index(drop=True)

        for side in ("long", "short"):
            sdf = wdf[wdf[f"{side}_fb"]].copy()
            dev_df = sdf[sdf["trading_day"].isin(set(dev_days))].copy()
            lock_df = sdf[sdf["trading_day"].isin(lockbox_days)].copy()

            win_col = f"{side}_win"
            r_col = f"{side}_net_r"

            # Raw (unfiltered) baselines on Dev and Lockbox
            dev_raw_ev = dev_df[r_col].mean()
            lock_raw_ev = lock_df[r_col].mean()
            print(f"\n[{side.upper()} | Stop={stop_atr} ATR] Dev N={len(dev_df)} (Raw EV={dev_raw_ev:+.3f}R) | "
                  f"Lockbox N={len(lock_df)} (Raw EV={lock_raw_ev:+.3f}R)")

            side_results = []

            for top_k in TOP_K_GRID:
                # Pre-compute leak-free feature subsets for each inner fold
                fold_feats = []
                for tr_d, va_d in dev_folds:
                    tr_sub = dev_df[dev_df["trading_day"].isin(tr_d)]
                    # Rank features against realized Net-R so selection aligns with EV
                    feats = select_features_train_only(tr_sub[all_features], tr_sub[r_col].values, top_k=top_k)
                    fold_feats.append(feats)

                for model_name, task_type, factory in candidates:
                    oof_r = []
                    oof_w = []
                    oof_top_mask = []
                    fold_evs = []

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

            # Rank configurations strictly by Development Top-25% Net EV
            side_results.sort(key=lambda r: r["dev_top25_ev"], reverse=True)
            top3 = side_results[:3]

            print(f"  Top 3 Development Winners -> Evaluated on UNTOUCHED LOCKBOX (N={len(lock_df)}):")
            for rank, cfg in enumerate(top3, 1):
                # Fit on 100% of Development Set using leak-free feature selection
                sel_feats = select_features_train_only(dev_df[all_features], dev_df[r_col].values, top_k=cfg["top_k"])
                y_dev = dev_df[win_col].astype(int).values if cfg["task"] == "clf" else dev_df[r_col].values
                X_dev = dev_df[sel_feats].replace([np.inf, -np.inf], np.nan)
                X_lock = lock_df[sel_feats].replace([np.inf, -np.inf], np.nan)

                model = cfg["factory"]()
                model.fit(X_dev, y_dev)

                # Threshold calibrated strictly on Development distribution
                dev_scores = score_model(model, X_dev, cfg["task"])
                thr = np.percentile(dev_scores, TOP_PCT_EVAL)

                lock_scores = score_model(model, X_lock, cfg["task"])
                m_lock = lock_scores >= thr
                n_lock = int(m_lock.sum())

                if n_lock > 0:
                    lk_ev = lock_df[r_col].values[m_lock].mean()
                    lk_pf = calc_profit_factor(lock_df[r_col].values[m_lock])
                    lk_wr = lock_df[win_col].values[m_lock].mean()
                else:
                    lk_ev, lk_pf, lk_wr = np.nan, np.nan, np.nan

                print(
                    f"    #{rank} {cfg['model']:16s} (K={cfg['top_k']:3d}) | "
                    f"Dev EV={cfg['dev_top25_ev']:+.3f}R (PF {cfg['dev_top25_pf']:.2f}, {cfg['dev_pos_folds']}) -> "
                    f"LOCKBOX: n={n_lock:3d}, WR={lk_wr*100:4.1f}%, EV={lk_ev:+.3f}R, PF={lk_pf:.2f}"
                )

                # Save #1 winner per (side, stop_atr)
                if rank == 1:
                    best_lockbox_bundle[f"{side}_stop{stop_atr}"] = {
                        "model": model,
                        "features": sel_feats,
                        "task": cfg["task"],
                        "threshold": float(thr),
                        "stop_atr": stop_atr,
                        "target_atr": TARGET_ATR,
                        "dev_ev": cfg["dev_top25_ev"],
                        "lockbox_ev": float(lk_ev) if np.isfinite(lk_ev) else None,
                        "lockbox_pf": float(lk_pf) if np.isfinite(lk_pf) else None,
                    }

    pd.DataFrame(leaderboard_rows).to_csv(LEADERBOARD_OUT, index=False)
    joblib.dump(best_lockbox_bundle, BEST_MODEL_OUT)
    print(f"\nDone in {time.time() - t0:.1f}s.")
    print(f"Saved full Development leaderboard to {LEADERBOARD_OUT}")
    print(f"Saved best Lockbox-tested models to {BEST_MODEL_OUT}")


if __name__ == "__main__":
    main()