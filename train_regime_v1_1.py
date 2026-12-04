# Key changes from v1:
#
# Anti-memorization:
# Drops minute_of_day and raw atr_14 (replaced with is_rth and is_low_vol for ATR < 30, plus atr_rel_30)
#  so trees cannot memorize individual days.
#
# Stronger regularization: max_depth=4, num_leaves=12, min_child_samples=60, reg_alpha=1.0, reg_lambda=5.0.
#
# Session-safe smoothing: 5-bar rolling probability average is computed strictly within each trading_day
#  so end-of-day bars never bleed into the next morning.

from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
LABELS_PATH = DATA_DIR / "regime_labels.csv"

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
        df[f"abs_ema_spread_{tf}"] = df[f"ema_spread_{tf}"].abs()
        df[f"ema9_slope3_{tf}"] = (df[f"ema9_{tf}"] - df[f"ema9_{tf}"].shift(3)) / atr
        df[f"ema9_slope10_{tf}"] = (df[f"ema9_{tf}"] - df[f"ema9_{tf}"].shift(10)) / atr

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
    df["any_stack"] = (df["bull_stack"] | df["bear_stack"]).astype(int)

    # 2. Chop vs. Trend structure
    abs_diff = df["close"].diff().abs()
    for w in (5, 10, 15, 30):
        net_move = (df["close"] - df["close"].shift(w)).abs()
        path_len = abs_diff.rolling(w).sum().replace(0, np.nan)
        df[f"er_{w}"] = net_move / path_len
        df[f"ret_{w}_atr"] = (df["close"] - df["close"].shift(w)) / atr
        df[f"abs_ret_{w}_atr"] = df[f"ret_{w}_atr"].abs()

    overlap = (
        np.minimum(df["high"], df["high"].shift(1))
        - np.maximum(df["low"], df["low"].shift(1))
    ).clip(lower=0)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["overlap_ratio_5"] = (overlap / bar_range).rolling(5).mean()
    df["overlap_ratio_15"] = (overlap / bar_range).rolling(15).mean()

    df["atr_rel_30"] = df["atr_14"] / df["atr_14"].rolling(30).median().replace(0, np.nan)
    df["is_low_vol"] = (df["atr_14"] < 30.0).astype(int)
    df["vwap_z"] = (df["close"] - df["vwap"]) / df["vwap_std"].replace(0, np.nan)
    df["abs_vwap_z"] = df["vwap_z"].abs()
    df["vwap_z_slope5"] = df["vwap_z"] - df["vwap_z"].shift(5)
    df["vol_rel_20"] = df["volume"] / df["volume"].rolling(20).median().replace(0, np.nan)

    # 3. Intermarket confirmation (ES & YM)
    df["es_dist_ema9_5m"] = (df["es_close"] - df["es_ema9_5m"]) / es_atr
    df["es_ema_spread_5m"] = (df["es_ema9_5m"] - df["es_ema20_5m"]) / es_atr
    df["abs_es_ema_spread_5m"] = df["es_ema_spread_5m"].abs()
    df["ym_dist_ema9_5m"] = (df["ym_close"] - df["ym_ema9_5m"]) / ym_atr
    df["ym_ema_spread_5m"] = (df["ym_ema9_5m"] - df["ym_ema20_5m"]) / ym_atr
    df["abs_ym_ema_spread_5m"] = df["ym_ema_spread_5m"].abs()

    df["idx_align_5m"] = (
        np.sign(df["close"] - df["ema9_5m"])
        + np.sign(df["es_close"] - df["es_ema9_5m"])
        + np.sign(df["ym_close"] - df["ym_ema9_5m"])
    )
    df["abs_idx_align_5m"] = df["idx_align_5m"].abs()

    for w in (5, 15):
        es_ret = (df["es_close"] - df["es_close"].shift(w)) / es_atr
        ym_ret = (df["ym_close"] - df["ym_close"].shift(w)) / ym_atr
        df[f"nq_minus_es_{w}"] = df[f"ret_{w}_atr"] - es_ret
        df[f"nq_minus_ym_{w}"] = df[f"ret_{w}_atr"] - ym_ret

    # 4. Coarse session flag instead of exact minute_of_day
    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df["is_rth"] = ((mod >= 9 * 60 + 30) & (mod <= 16 * 60)).astype(int)

    feature_cols = [
        "is_low_vol", "atr_rel_30", "is_rth", "vwap_z", "abs_vwap_z", "vwap_z_slope5", "vol_rel_20",
        "bull_stack", "bear_stack", "any_stack", "overlap_ratio_5", "overlap_ratio_15",
        "es_dist_ema9_5m", "es_ema_spread_5m", "abs_es_ema_spread_5m",
        "ym_dist_ema9_5m", "ym_ema_spread_5m", "abs_ym_ema_spread_5m",
        "idx_align_5m", "abs_idx_align_5m",
        "nq_minus_es_5", "nq_minus_es_15", "nq_minus_ym_5", "nq_minus_ym_15",
    ]
    for tf in ("1m", "2m", "5m"):
        feature_cols += [
            f"dist_ema9_{tf}", f"dist_ema20_{tf}", f"ema_spread_{tf}", f"abs_ema_spread_{tf}",
            f"ema9_slope3_{tf}", f"ema9_slope10_{tf}",
        ]
    for w in (5, 10, 15, 30):
        feature_cols += [f"er_{w}", f"ret_{w}_atr", f"abs_ret_{w}_atr"]

    return df, feature_cols


def attach_labels(df: pd.DataFrame, labels_path: Path) -> pd.DataFrame:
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


def smooth_probs_by_day(probs: np.ndarray, days: pd.Series, window: int = 5) -> np.ndarray:
    pdf = pd.DataFrame(probs, index=days.index)
    smoothed = pdf.groupby(days, sort=False).transform(lambda s: s.rolling(window, min_periods=1).mean())
    return smoothed.values


def main():
    df = load_and_join_data()
    df, feature_cols = engineer_features(df)
    df = attach_labels(df, LABELS_PATH)

    labeled = df.dropna(subset=["target"]).copy().reset_index(drop=True)
    labeled["target"] = labeled["target"].astype(int)
    labeled["is_trend"] = (labeled["target"] > 0).astype(int)

    X = labeled[feature_cols]
    y_3 = labeled["target"].values
    y_bin = labeled["is_trend"].values
    groups = labeled["trading_day"].values
    gkf = GroupKFold(n_splits=min(5, labeled["trading_day"].nunique()))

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

    # --- TEST A: Regularized 3-Class ---
    oof_3 = np.zeros((len(labeled), 3))
    for tr_idx, va_idx in gkf.split(X, y_3, groups):
        m = lgb.LGBMClassifier(objective="multiclass", num_class=3, **base_params)
        m.fit(X.iloc[tr_idx], y_3[tr_idx])
        oof_3[va_idx] = m.predict_proba(X.iloc[va_idx])

    oof_3_sm = smooth_probs_by_day(oof_3, labeled["trading_day"], window=5)
    names_3 = [INV_LABEL_MAP[i] for i in range(3)]

    print("=== TEST A: Regularized 3-Class (Raw OOF) ===")
    print(classification_report(y_3, oof_3.argmax(axis=1), target_names=names_3, digits=3))
    print("=== TEST A: Regularized 3-Class (5-Bar Smoothed OOF) ===")
    print(classification_report(y_3, oof_3_sm.argmax(axis=1), target_names=names_3, digits=3))
    print(pd.DataFrame(confusion_matrix(y_3, oof_3_sm.argmax(axis=1)), index=names_3, columns=names_3))

    # --- TEST B: 2-Stage (Binary Chop vs. Trend + EMA Direction) ---
    oof_bin = np.zeros((len(labeled), 2))
    for tr_idx, va_idx in gkf.split(X, y_bin, groups):
        m = lgb.LGBMClassifier(objective="binary", **base_params)
        m.fit(X.iloc[tr_idx], y_bin[tr_idx])
        oof_bin[va_idx] = m.predict_proba(X.iloc[va_idx])

    oof_bin_sm = smooth_probs_by_day(oof_bin, labeled["trading_day"], window=5)
    pred_bin_sm = (oof_bin_sm[:, 1] >= 0.5).astype(int)

    print("\n=== TEST B1: Binary Chop vs. Trend (5-Bar Smoothed OOF) ===")
    print(classification_report(y_bin, pred_bin_sm, target_names=["Chop", "Trend"], digits=3))
    print(pd.DataFrame(confusion_matrix(y_bin, pred_bin_sm), index=["Chop", "Trend"], columns=["Chop", "Trend"]))

    # Derive 3-class prediction from Binary Trend + 5m EMA Spread sign
    dir_up = (labeled["ema_spread_5m"] >= 0).values
    pred_2stage = np.where(pred_bin_sm == 0, 0, np.where(dir_up, 1, 2))

    print("\n=== TEST B2: 2-Stage (Binary Trend + 5m EMA Direction) ===")
    print(classification_report(y_3, pred_2stage, target_names=names_3, digits=3))
    print(pd.DataFrame(confusion_matrix(y_3, pred_2stage), index=names_3, columns=names_3))

    # Feature importances on final binary model
    final_bin = lgb.LGBMClassifier(objective="binary", **base_params)
    final_bin.fit(X, y_bin)
    imp = pd.Series(final_bin.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n--- Top 15 Features (Binary Chop vs. Trend) ---")
    print(imp.head(15).to_string())


if __name__ == "__main__":
    main()