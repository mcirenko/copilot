# This script:
#
# Joins NQ, ES, and YM 1-minute Parquet files on bar_end_et.
#
# Engineers four feature groups:
# MTF EMA geometry,
# chop/trend structure (Kaufman Efficiency Ratio, bar overlap, volatility ratio, VWAP z-score),
# ES/YM intermarket confirmation,
# time-of-day.
#
# Maps your regime_labels.csv intervals onto the 1-minute bars (unlabeled bars are excluded from training).
#
# Evaluates out-of-sample using 5-fold GroupKFold by trading_day so no session leaks between train and test.
#
# Saves the final model to data\regime_model_v1.joblib and outputs data\uncertain_days.csv
# (the 15 unlabeled days where the model is least confident, ready for an optional Round 2 labeling pass).

from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
LABELS_PATH = DATA_DIR / "regime_labels.csv"
MODEL_OUT = DATA_DIR / "regime_model_v1.joblib"
UNCERTAIN_OUT = DATA_DIR / "uncertain_days.csv"

LABEL_MAP = {"Chop": 0, "Trend Up": 1, "Trend Down": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def load_and_join_data() -> pd.DataFrame:
    nq = pd.read_parquet(DATA_DIR / "NQ_1min_features.parquet")
    es = pd.read_parquet(DATA_DIR / "ES_1min_features.parquet")
    ym = pd.read_parquet(DATA_DIR / "YM_1min_features.parquet")

    keep_cols = ["bar_end_et", "close", "atr_14", "ema9_1m", "ema20_1m", "ema9_5m", "ema20_5m"]
    es = es[keep_cols].rename(columns={c: f"es_{c}" for c in keep_cols if c != "bar_end_et"})
    ym = ym[keep_cols].rename(columns={c: f"ym_{c}" for c in keep_cols if c != "bar_end_et"})

    df = nq.merge(es, on="bar_end_et", how="inner").merge(ym, on="bar_end_et", how="inner")
    return df.sort_values("bar_end_et").reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    atr = df["atr_14"].replace(0, np.nan)
    es_atr = df["es_atr_14"].replace(0, np.nan)
    ym_atr = df["ym_atr_14"].replace(0, np.nan)

    # 1. NQ MTF EMA geometry (ATR-normalized)
    for tf in ("1m", "2m", "5m"):
        df[f"dist_ema9_{tf}"] = (df["close"] - df[f"ema9_{tf}"]) / atr
        df[f"dist_ema20_{tf}"] = (df["close"] - df[f"ema20_{tf}"]) / atr
        df[f"ema_spread_{tf}"] = (df[f"ema9_{tf}"] - df[f"ema20_{tf}"]) / atr
        df[f"ema9_slope3_{tf}"] = (df[f"ema9_{tf}"] - df[f"ema9_{tf}"].shift(3)) / atr
        df[f"ema9_slope10_{tf}"] = (df[f"ema9_{tf}"] - df[f"ema9_{tf}"].shift(10)) / atr

    # Explicit MTF stack flags
    df["bull_stack"] = (
        (df["ema9_1m"] > df["ema20_1m"])
        & (df["ema9_2m"] > df["ema20_2m"])
        & (df["ema9_5m"] > df["ema20_5m"])
        & (df["close"] > df["ema9_5m"])
    ).astype(int)
    df["bear_stack"] = (
        (df["ema9_1m"] < df["ema20_1m"])
        & (df["ema9_2m"] < df["ema20_2m"])
        & (df["ema9_5m"] < df["ema20_5m"])
        & (df["close"] < df["ema9_5m"])
    ).astype(int)

    # 2. Chop vs. Trend structure (Efficiency Ratio, overlap, VWAP, vol)
    abs_diff = df["close"].diff().abs()
    for w in (5, 10, 15, 30):
        net_move = (df["close"] - df["close"].shift(w)).abs()
        path_len = abs_diff.rolling(w).sum().replace(0, np.nan)
        df[f"er_{w}"] = net_move / path_len
        df[f"ret_{w}_atr"] = (df["close"] - df["close"].shift(w)) / atr

    # Bar overlap with previous bar (high overlap = chop)
    overlap = (
        np.minimum(df["high"], df["high"].shift(1))
        - np.maximum(df["low"], df["low"].shift(1))
    ).clip(lower=0)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["overlap_ratio_5"] = (overlap / bar_range).rolling(5).mean()
    df["overlap_ratio_15"] = (overlap / bar_range).rolling(15).mean()

    # Volatility & VWAP context
    df["atr_rel_30"] = df["atr_14"] / df["atr_14"].rolling(30).median().replace(0, np.nan)
    df["vwap_z"] = (df["close"] - df["vwap"]) / df["vwap_std"].replace(0, np.nan)
    df["vwap_z_slope5"] = df["vwap_z"] - df["vwap_z"].shift(5)
    df["vol_rel_20"] = df["volume"] / df["volume"].rolling(20).median().replace(0, np.nan)

    # 3. Intermarket confirmation (ES & YM)
    df["es_dist_ema9_5m"] = (df["es_close"] - df["es_ema9_5m"]) / es_atr
    df["es_ema_spread_5m"] = (df["es_ema9_5m"] - df["es_ema20_5m"]) / es_atr
    df["ym_dist_ema9_5m"] = (df["ym_close"] - df["ym_ema9_5m"]) / ym_atr
    df["ym_ema_spread_5m"] = (df["ym_ema9_5m"] - df["ym_ema20_5m"]) / ym_atr

    # Index alignment score (-3 to +3 across NQ, ES, YM vs 5m EMA 9)
    df["idx_align_5m"] = (
        np.sign(df["close"] - df["ema9_5m"])
        + np.sign(df["es_close"] - df["es_ema9_5m"])
        + np.sign(df["ym_close"] - df["ym_ema9_5m"])
    )

    # Relative momentum divergence (NQ vs ES/YM in ATR units)
    for w in (5, 15):
        es_ret = (df["es_close"] - df["es_close"].shift(w)) / es_atr
        ym_ret = (df["ym_close"] - df["ym_close"].shift(w)) / ym_atr
        df[f"nq_minus_es_{w}"] = df[f"ret_{w}_atr"] - es_ret
        df[f"nq_minus_ym_{w}"] = df[f"ret_{w}_atr"] - ym_ret

    # 4. Time of day (minutes since midnight ET)
    df["minute_of_day"] = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute

    feature_cols = [
        "atr_14", "atr_rel_30", "vwap_z", "vwap_z_slope5", "vol_rel_20",
        "bull_stack", "bear_stack", "overlap_ratio_5", "overlap_ratio_15",
        "es_dist_ema9_5m", "es_ema_spread_5m", "ym_dist_ema9_5m", "ym_ema_spread_5m",
        "idx_align_5m", "nq_minus_es_5", "nq_minus_es_15", "nq_minus_ym_5", "nq_minus_ym_15",
        "minute_of_day",
    ]
    for tf in ("1m", "2m", "5m"):
        feature_cols += [
            f"dist_ema9_{tf}", f"dist_ema20_{tf}", f"ema_spread_{tf}",
            f"ema9_slope3_{tf}", f"ema9_slope10_{tf}",
        ]
    for w in (5, 10, 15, 30):
        feature_cols += [f"er_{w}", f"ret_{w}_atr"]

    return df, feature_cols


def attach_labels(df: pd.DataFrame, labels_path: Path) -> pd.DataFrame:
    ldf = pd.read_csv(labels_path)
    df = df.copy()
    df["label_str"] = None
    bar_hm = df["bar_end_et"].dt.strftime("%H:%M")

    # Apply intervals in order (later interval overwrites if overlapping)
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
    print("Loading and joining NQ, ES, YM 1-minute data...")
    df = load_and_join_data()
    df, feature_cols = engineer_features(df)
    df = attach_labels(df, LABELS_PATH)

    labeled = df.dropna(subset=["target"]).copy()
    labeled["target"] = labeled["target"].astype(int)

    n_days = labeled["trading_day"].nunique()
    print(f"Labeled bars: {len(labeled):,} across {n_days} trading days")
    print("Class counts:\n", labeled["label_str"].value_counts().to_string())

    X = labeled[feature_cols]
    y = labeled["target"].values
    groups = labeled["trading_day"].values

    params = dict(
        objective="multiclass",
        num_class=3,
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    gkf = GroupKFold(n_splits=min(5, n_days))
    oof_probs = np.zeros((len(labeled), 3))

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups), 1):
        model = lgb.LGBMClassifier(**params)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof_probs[va_idx] = model.predict_proba(X.iloc[va_idx])

    oof_preds = oof_probs.argmax(axis=1)
    target_names = [INV_LABEL_MAP[i] for i in range(3)]

    print("\n--- Out-of-Sample (Day-Grouped CV) Report ---")
    print(classification_report(y, oof_preds, target_names=target_names, digits=3))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(pd.DataFrame(confusion_matrix(y, oof_preds), index=target_names, columns=target_names))

    # Fit final model on all labeled days
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X, y)

    imp = pd.Series(final_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n--- Top 20 Features ---")
    print(imp.head(20).to_string())

    joblib.dump({"model": final_model, "features": feature_cols, "label_map": INV_LABEL_MAP}, MODEL_OUT)
    print(f"\nSaved model to {MODEL_OUT}")

    # Active-learning uncertainty scan on unlabeled days (07:00-15:30 ET)
    labeled_days = set(labeled["trading_day"].unique())
    unlabeled = df[
        (~df["trading_day"].isin(labeled_days))
        & (df["trading_day"] >= "2025-12-04")
        & (df["minute_of_day"] >= 7 * 60)
        & (df["minute_of_day"] <= 15 * 60 + 30)
    ].copy()

    probs = final_model.predict_proba(unlabeled[feature_cols])
    # Entropy measures how uncertain the model is
    entropy = -(probs * np.log(np.clip(probs, 1e-9, 1.0))).sum(axis=1)
    unlabeled["entropy"] = entropy

    day_uncertainty = (
        unlabeled.groupby("trading_day")["entropy"]
        .agg(["mean", "count"])
        .query("count >= 300")
        .sort_values("mean", ascending=False)
        .head(15)
        .reset_index()
    )
    day_uncertainty.to_csv(UNCERTAIN_OUT, index=False)
    print(f"\nSaved top 15 most uncertain unlabeled days to {UNCERTAIN_OUT}")
    print(day_uncertainty.to_string(index=False))


if __name__ == "__main__":
    main()