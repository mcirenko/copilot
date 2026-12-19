"""
Regime Classifier v2 — 1-Minute Structure + 1-Second Microstructure (Phase 3)
=============================================================================

Design Decisions & Changes from v1_1:
* Fast DuckDB Rollup: Aggregates `NQ/ES/YM_1s_micro.parquet` into 1-minute
  microstructure summaries on the fly using DuckDB, keeping RAM low and run
  time under a few seconds.
* Exact Bar-End Alignment: Maps 1-second `sec_end_utc` (`:01` through `:00`)
  to 1-minute `bar_end_utc` via `date_trunc('minute', sec_end_utc - 1s) + 1m`
  so zero future ticks leak across minute boundaries.
* Intra-Minute Order Flow Features: Captures not just net 1-minute delta, but
  also *within-minute* consistency (`pos_delta_sec_ratio`), burstiness
  (`delta_1s_std`, `max_abs_delta_1s`), trade intensity (`ntr`), institutional
  prints (`large_ntr`), average print size (`avg_sz`), and spread expansion.
* Multi-Minute & Intermarket Flow: Computes 3m/5m/15m rolling delta ratios
  across NQ, ES, and YM, plus intermarket delta alignment (`idx_delta_align_5m`)
  and NQ-vs-ES/YM flow divergence.
* Apples-to-Apples Benchmark: Uses the exact same regularized LightGBM setup
  and 5-fold `GroupKFold` by `trading_day` as `v1_1`, evaluating both 3-class
  and Binary (`Chop` vs. `Trend`) out-of-sample.
* Model Persistence: Saves the final v2 3-class model to
  `data\regime_model_v2.joblib` for downstream use.
"""

from pathlib import Path
import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

from features.core import engineer_features, load_and_join_data, rollup_1s_to_1m

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
LABELS_PATH = DATA_DIR / "regime_labels.csv"
MODEL_OUT = DATA_DIR / "regime_model_v2.joblib"

LABEL_MAP = {"Chop": 0, "Trend Up": 1, "Trend Down": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def attach_labels(df: pd.DataFrame, labels_path: Path) -> pd.DataFrame:
    """Map hand-labeled Chop / Trend Up / Trend Down intervals onto 1-minute bars."""
    ldf = pd.read_csv(labels_path)
    df = df.copy()
    df["label_str"] = None
    bar_hm = df["bar_end_et"].dt.strftime("%H:%M")

    for _, row in ldf.iterrows():
        mask = (
            (df["trading_day"] == str(row["trading_day"]))
            & (bar_hm >= str(row["start_et"]))
            & (bar_hm <= str(row["end_et"]))
        )
        df.loc[mask, "label_str"] = row["label"]

    df["target"] = df["label_str"].map(LABEL_MAP)
    return df


def main():
    df = load_and_join_data()
    df, feature_cols = engineer_features(df)
    df = attach_labels(df, LABELS_PATH)

    labeled = df.dropna(subset=["target"]).copy().reset_index(drop=True)
    labeled["target"] = labeled["target"].astype(int)
    labeled["is_trend"] = (labeled["target"] > 0).astype(int)

    print(f"Labeled bars with 1s microstructure: {len(labeled):,} across {labeled['trading_day'].nunique()} days")
    print(f"Total features: {len(feature_cols)}")

    X = labeled[feature_cols]
    y_3 = labeled["target"].values
    y_bin = labeled["is_trend"].values
    groups = labeled["trading_day"].values
    gkf = GroupKFold(n_splits=min(5, labeled["trading_day"].nunique()))

    # Identical regularization to v1_1 for a fair apples-to-apples comparison
    base_params = dict(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=12,
        min_child_samples=60,
        colsample_bytree=0.7,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    # --- 1. 3-Class Out-of-Sample Evaluation ---
    oof_3 = np.zeros((len(labeled), 3))
    for tr_idx, va_idx in gkf.split(X, y_3, groups):
        m = lgb.LGBMClassifier(objective="multiclass", num_class=3, **base_params)
        m.fit(X.iloc[tr_idx], y_3[tr_idx])
        oof_3[va_idx] = m.predict_proba(X.iloc[va_idx])

    names_3 = [INV_LABEL_MAP[i] for i in range(3)]
    print("\n=== v2: 3-Class with 1s Microstructure (Raw OOF) ===")
    print(classification_report(y_3, oof_3.argmax(axis=1), target_names=names_3, digits=3))
    print(pd.DataFrame(confusion_matrix(y_3, oof_3.argmax(axis=1)), index=names_3, columns=names_3))

    # --- 2. Binary Chop vs. Trend Out-of-Sample Evaluation ---
    oof_bin = np.zeros((len(labeled), 2))
    for tr_idx, va_idx in gkf.split(X, y_bin, groups):
        m = lgb.LGBMClassifier(objective="binary", **base_params)
        m.fit(X.iloc[tr_idx], y_bin[tr_idx])
        oof_bin[va_idx] = m.predict_proba(X.iloc[va_idx])

    pred_bin = (oof_bin[:, 1] >= 0.5).astype(int)
    print("\n=== v2: Binary Chop vs. Trend with 1s Microstructure (Raw OOF) ===")
    print(classification_report(y_bin, pred_bin, target_names=["Chop", "Trend"], digits=3))
    print(pd.DataFrame(confusion_matrix(y_bin, pred_bin), index=["Chop", "Trend"], columns=["Chop", "Trend"]))

    # --- 3. Fit & Save Final 3-Class Model + Inspect Feature Importances ---
    final_3 = lgb.LGBMClassifier(objective="multiclass", num_class=3, **base_params)
    final_3.fit(X, y_3)

    imp = pd.Series(final_3.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n--- Top 20 Features (v2 3-Class) ---")
    print(imp.head(20).to_string())

    joblib.dump({"model": final_3, "features": feature_cols, "label_map": INV_LABEL_MAP}, MODEL_OUT)
    print(f"\nSaved v2 model to {MODEL_OUT}")


if __name__ == "__main__":
    main()