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

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
LABELS_PATH = DATA_DIR / "regime_labels.csv"
MODEL_OUT = DATA_DIR / "regime_model_v2.joblib"

LABEL_MAP = {"Chop": 0, "Trend Up": 1, "Trend Down": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def rollup_1s_to_1m(symbol: str, prefix: str) -> pd.DataFrame:
    """Aggregate 1-second microstructure Parquet into 1-minute bar-end features via DuckDB."""
    parquet_path = DATA_DIR / f"{symbol}_1s_micro.parquet"
    con = duckdb.connect(database=":memory:")

    # Shift sec_end_utc back 1 second before truncating to minute, then add 1 minute
    # so seconds :01 through :00 map cleanly to the exact 1-minute bar_end_utc.
    query = f"""
        SELECT
            (date_trunc('minute', sec_end_utc - INTERVAL 1 SECOND) + INTERVAL 1 MINUTE) AS bar_end_utc,
            sum(v)                                                AS {prefix}vol_1m,
            sum(delta)                                            AS {prefix}delta_1m,
            sum(delta) * 1.0 / nullif(sum(v), 0)                  AS {prefix}delta_ratio_1m,
            sum(ntr)                                              AS {prefix}ntr_1m,
            sum(v) * 1.0 / nullif(sum(ntr), 0)                    AS {prefix}avg_sz_1m,
            sum(large_ntr)                                        AS {prefix}large_ntr_1m,
            avg(spread_mean)                                      AS {prefix}spread_mean_1m,
            max(spread_max)                                       AS {prefix}spread_max_1m,
            count(*)                                              AS {prefix}active_secs_1m,
            coalesce(stddev_pop(delta), 0.0)                      AS {prefix}delta_1s_std,
            max(abs(delta))                                       AS {prefix}max_abs_delta_1s,
            sum(CASE WHEN delta > 0 THEN 1 ELSE 0 END) * 1.0 / count(*) AS {prefix}pos_delta_sec_ratio
        FROM read_parquet('{parquet_path.as_posix()}')
        GROUP BY 1
        ORDER BY 1
    """
    df = con.execute(query).df()
    con.close()

    # Convert to America/New_York to match bar_end_et in the 1-minute Parquet files
    df["bar_end_et"] = pd.to_datetime(df["bar_end_utc"], utc=True).dt.tz_convert("America/New_York")
    return df.drop(columns=["bar_end_utc"])


def load_and_join_data() -> pd.DataFrame:
    """Join 1-minute structural Parquet files with 1-second microstructure rollups."""
    print("Loading 1-minute structural Parquet files (NQ, ES, YM)...")
    nq = pd.read_parquet(DATA_DIR / "NQ_1min_features.parquet")
    es = pd.read_parquet(DATA_DIR / "ES_1min_features.parquet")
    ym = pd.read_parquet(DATA_DIR / "YM_1min_features.parquet")

    keep_cols = ["bar_end_et", "close", "atr_14", "ema9_1m", "ema20_1m", "ema9_5m", "ema20_5m"]
    es = es[keep_cols].rename(columns={c: f"es_{c}" for c in keep_cols if c != "bar_end_et"})
    ym = ym[keep_cols].rename(columns={c: f"ym_{c}" for c in keep_cols if c != "bar_end_et"})

    df = nq.merge(es, on="bar_end_et", how="inner").merge(ym, on="bar_end_et", how="inner")

    print("Rolling up 1-second microstructure Parquet files via DuckDB...")
    nq_micro = rollup_1s_to_1m("NQ", "nq_m_")
    es_micro = rollup_1s_to_1m("ES", "es_m_")
    ym_micro = rollup_1s_to_1m("YM", "ym_m_")

    # Left-join microstructure onto the 1-minute grid (inner on NQ micro to ensure tick coverage)
    df = (
        df.merge(nq_micro, on="bar_end_et", how="inner")
        .merge(es_micro, on="bar_end_et", how="left")
        .merge(ym_micro, on="bar_end_et", how="left")
    )
    return df.sort_values("bar_end_et").reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build structural (v1_1) + 1-second microstructure (v2) feature set."""
    df = df.copy()
    atr = df["atr_14"].replace(0, np.nan)
    es_atr = df["es_atr_14"].replace(0, np.nan)
    ym_atr = df["ym_atr_14"].replace(0, np.nan)

    # --- 1. NQ MTF EMA geometry (ATR-normalized) ---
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

    # --- 2. Chop vs. Trend structure ---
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

    # --- 3. Intermarket price confirmation (ES & YM) ---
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

    # --- 4. Coarse session flag ---
    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df["is_rth"] = ((mod >= 9 * 60 + 30) & (mod <= 16 * 60)).astype(int)

    # --- 5. NEW: 1-Second Microstructure & Order Flow Features ---
    micro_cols = []
    for pfx in ("nq_m_", "es_m_", "ym_m_"):
        # Rolling multi-minute delta ratio: sum(delta) / sum(vol)
        for w in (3, 5, 15):
            r_dlt = df[f"{pfx}delta_1m"].rolling(w).sum()
            r_vol = df[f"{pfx}vol_1m"].rolling(w).sum().replace(0, np.nan)
            df[f"{pfx}delta_ratio_{w}m"] = r_dlt / r_vol
            df[f"{pfx}abs_delta_ratio_{w}m"] = df[f"{pfx}delta_ratio_{w}m"].abs()
            micro_cols += [f"{pfx}delta_ratio_{w}m", f"{pfx}abs_delta_ratio_{w}m"]

        # Relative trade intensity, print size, and spread vs rolling 20-minute baseline
        df[f"{pfx}ntr_rel_20"] = df[f"{pfx}ntr_1m"] / df[f"{pfx}ntr_1m"].rolling(20).median().replace(0, np.nan)
        df[f"{pfx}avg_sz_rel_20"] = df[f"{pfx}avg_sz_1m"] / df[f"{pfx}avg_sz_1m"].rolling(20).median().replace(0, np.nan)
        df[f"{pfx}spread_rel_20"] = df[f"{pfx}spread_mean_1m"] / df[f"{pfx}spread_mean_1m"].rolling(20).median().replace(0, np.nan)
        df[f"{pfx}large_ntr_rel_20"] = df[f"{pfx}large_ntr_1m"] / (df[f"{pfx}large_ntr_1m"].rolling(20).median() + 1.0)

        # Intra-minute consistency: distance from 0.50 (0.50 = balanced chop, near 0 or 1 = one-sided)
        df[f"{pfx}sec_flow_bias"] = (df[f"{pfx}pos_delta_sec_ratio"] - 0.5).abs()

        micro_cols += [
            f"{pfx}delta_ratio_1m", f"{pfx}ntr_rel_20", f"{pfx}avg_sz_rel_20",
            f"{pfx}spread_rel_20", f"{pfx}large_ntr_rel_20", f"{pfx}sec_flow_bias",
        ]

    # NQ-specific order flow acceleration and burstiness
    df["nq_m_delta_accel"] = df["nq_m_delta_ratio_3m"] - df["nq_m_delta_ratio_15m"]
    df["nq_m_burst_rel_20"] = df["nq_m_max_abs_delta_1s"] / (df["nq_m_max_abs_delta_1s"].rolling(20).median() + 1.0)

    # Intermarket order flow alignment (-3 to +3) and divergence
    df["idx_delta_align_5m"] = (
        np.sign(df["nq_m_delta_ratio_5m"].fillna(0))
        + np.sign(df["es_m_delta_ratio_5m"].fillna(0))
        + np.sign(df["ym_m_delta_ratio_5m"].fillna(0))
    )
    df["abs_idx_delta_align_5m"] = df["idx_delta_align_5m"].abs()
    df["nq_minus_es_delta_5m"] = df["nq_m_delta_ratio_5m"] - df["es_m_delta_ratio_5m"]
    df["nq_minus_ym_delta_5m"] = df["nq_m_delta_ratio_5m"] - df["ym_m_delta_ratio_5m"]

    micro_cols += [
        "nq_m_delta_accel", "nq_m_burst_rel_20",
        "idx_delta_align_5m", "abs_idx_delta_align_5m",
        "nq_minus_es_delta_5m", "nq_minus_ym_delta_5m",
    ]

    # Assemble full feature list (v1_1 structural + v2 microstructure)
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

    feature_cols += micro_cols
    return df, feature_cols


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