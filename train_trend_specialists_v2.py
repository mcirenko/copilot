"""
Trend / Momentum Specialist Agents v2 — Event-Driven + Sub-Minute Order Flow (Phase 4)
======================================================================================

Design Decisions & Changes from v1:
* Event-Driven Setup Filtering: Instead of training on all 74,000+ bars (most of
  which are mid-range noise), isolates candidate MTF trend setups first:
    - Longs : `bull_stack == 1` (1m/2m/5m EMA 9 > EMA 20 and close > 1m/2m/5m EMA 9)
    - Shorts: `bear_stack == 1` (1m/2m/5m EMA 9 < EMA 20 and close < 1m/2m/5m EMA 9)
* Raw Setup Baseline vs. ML Lift: Prints the out-of-sample win rate and Expected
  Value (EV in R-multiples) of the raw MTF confluence *before* ML filtering,
  then measures the exact lift in the Top 30% and Top 20% ML-scored setups.
* Sub-Minute (5s / 15s / 30s) Order Flow Bursts: Uses DuckDB to extract the final
  5s, 15s, and 30s of NQ, ES, and YM order flow (`delta_ratio`, trade velocity
  `ntr`, large prints, and inside spread) right at the 1-minute bar close, plus
  intra-minute flow acceleration (`last 15s delta_ratio - full 60s delta_ratio`).
* Setup Timing Features: Adds `bars_in_stack` (how many consecutive minutes the
  MTF stack has been active) and `fresh_5m_break` (whether price just crossed
  5m EMA 9 within the last 3 bars) so the model can distinguish fresh breakouts
  from exhausted late entries.
* Tighter Regularization for Filtered Samples: Uses shallower trees (`max_depth=3`,
  `num_leaves=8`, `min_child_samples=50`) to prevent overfitting on the smaller,
  higher-signal setup dataset.
* Persistence: Saves all 6 event-driven specialist models to
  `data\trend_specialists_v2.joblib`.
"""

from pathlib import Path
import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Reuse the 1-minute + 1-second loader, feature pipeline, and barrier labeler
from train_regime_v2 import load_and_join_data, engineer_features
from train_trend_specialists import (
    add_barrier_labels,
    filter_trading_windows,
    STOP_ATR,
    TARGETS_ATR,
    HORIZON_BARS,
    TRAIN_FRAC,
)

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
REGIME_MODEL_PATH = DATA_DIR / "regime_model_v2.joblib"
SPECIALIST_OUT = DATA_DIR / "trend_specialists_v2.joblib"


def extract_subminute_bursts(symbol: str, prefix: str) -> pd.DataFrame:
    """
    Extract final 5s, 15s, and 30s order flow bursts for each 1-minute bar
    directly from `<SYMBOL>_1s_micro.parquet` using DuckDB.

    Bar-end alignment:
    For a 1-minute bar ending at :00, `sec_end_utc` runs from :01 to :00.
    `secs_from_end = epoch(bar_end_utc) - epoch(sec_end_utc)` is:
      - 0..4   -> final 5 seconds  (< 5)
      - 0..14  -> final 15 seconds (< 15)
      - 0..29  -> final 30 seconds (< 30)
    """
    parquet_path = DATA_DIR / f"{symbol}_1s_micro.parquet"
    con = duckdb.connect(database=":memory:")

    query = f"""
        WITH base AS (
            SELECT
                (date_trunc('minute', sec_end_utc - INTERVAL 1 SECOND) + INTERVAL 1 MINUTE) AS bar_end_utc,
                extract('epoch' FROM (
                    (date_trunc('minute', sec_end_utc - INTERVAL 1 SECOND) + INTERVAL 1 MINUTE) - sec_end_utc
                )) AS secs_from_end,
                v,
                delta,
                ntr,
                large_ntr,
                spread_mean
            FROM read_parquet('{parquet_path.as_posix()}')
        )
        SELECT
            bar_end_utc,

            -- Final 5-second burst (immediate trigger momentum)
            sum(CASE WHEN secs_from_end < 5 THEN delta ELSE 0 END) * 1.0
                / nullif(sum(CASE WHEN secs_from_end < 5 THEN v ELSE 0 END), 0) AS {prefix}dlt_ratio_5s,
            sum(CASE WHEN secs_from_end < 5 THEN ntr ELSE 0 END)                AS {prefix}ntr_5s,

            -- Final 15-second burst (short-term aggression & tape speed)
            sum(CASE WHEN secs_from_end < 15 THEN delta ELSE 0 END) * 1.0
                / nullif(sum(CASE WHEN secs_from_end < 15 THEN v ELSE 0 END), 0) AS {prefix}dlt_ratio_15s,
            sum(CASE WHEN secs_from_end < 15 THEN ntr ELSE 0 END)                AS {prefix}ntr_15s,
            sum(CASE WHEN secs_from_end < 15 THEN large_ntr ELSE 0 END)          AS {prefix}large_ntr_15s,
            avg(CASE WHEN secs_from_end < 15 THEN spread_mean ELSE NULL END)     AS {prefix}spread_15s,

            -- Final 30-second burst (second half of the 1-minute candle)
            sum(CASE WHEN secs_from_end < 30 THEN delta ELSE 0 END) * 1.0
                / nullif(sum(CASE WHEN secs_from_end < 30 THEN v ELSE 0 END), 0) AS {prefix}dlt_ratio_30s,
            sum(CASE WHEN secs_from_end < 30 THEN ntr ELSE 0 END)                AS {prefix}ntr_30s
        FROM base
        GROUP BY 1
        ORDER BY 1
    """
    df = con.execute(query).df()
    con.close()

    df["bar_end_et"] = pd.to_datetime(df["bar_end_utc"], utc=True).dt.tz_convert("America/New_York")
    return df.drop(columns=["bar_end_utc"])


def add_event_and_burst_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Merge 5s/15s/30s sub-minute order flow bursts and compute setup-timing
    features (how fresh the MTF EMA stack is and intra-minute flow acceleration).
    """
    print("Extracting 5s/15s/30s sub-minute order flow bursts via DuckDB...")
    for sym, pfx in [("NQ", "nq_b_"), ("ES", "es_b_"), ("YM", "ym_b_")]:
        burst_df = extract_subminute_bursts(sym, pfx)
        df = df.merge(burst_df, on="bar_end_et", how="left")

    new_cols = []

    # 1. Sub-minute order flow ratios, relative tape speed, and intra-minute acceleration
    for pfx, m_pfx in [("nq_b_", "nq_m_"), ("es_b_", "es_m_"), ("ym_b_", "ym_m_")]:
        # Intra-minute acceleration: is delta stronger in the final 15s than the full 60s?
        df[f"{pfx}dlt_accel_15s_vs_60s"] = df[f"{pfx}dlt_ratio_15s"] - df[f"{m_pfx}delta_ratio_1m"]
        # Tape speed burst: fraction of the minute's trades occurring in the final 15s (>0.25 = accelerating)
        df[f"{pfx}ntr_share_15s"] = df[f"{pfx}ntr_15s"] / df[f"{m_pfx}ntr_1m"].replace(0, np.nan)

        new_cols += [
            f"{pfx}dlt_ratio_5s", f"{pfx}dlt_ratio_15s", f"{pfx}dlt_ratio_30s",
            f"{pfx}ntr_share_15s", f"{pfx}large_ntr_15s", f"{pfx}spread_15s",
            f"{pfx}dlt_accel_15s_vs_60s",
        ]

    # Intermarket 15-second burst alignment (-3 to +3) and divergence
    df["idx_burst_align_15s"] = (
        np.sign(df["nq_b_dlt_ratio_15s"].fillna(0))
        + np.sign(df["es_b_dlt_ratio_15s"].fillna(0))
        + np.sign(df["ym_b_dlt_ratio_15s"].fillna(0))
    )
    df["nq_minus_es_burst_15s"] = df["nq_b_dlt_ratio_15s"] - df["es_b_dlt_ratio_15s"]
    df["nq_minus_ym_burst_15s"] = df["nq_b_dlt_ratio_15s"] - df["ym_b_dlt_ratio_15s"]
    new_cols += ["idx_burst_align_15s", "nq_minus_es_burst_15s", "nq_minus_ym_burst_15s"]

    # 2. Setup freshness: consecutive bars spent in bull_stack / bear_stack
    for col, out_col in [("bull_stack", "bars_in_bull_stack"), ("bear_stack", "bars_in_bear_stack")]:
        # Reset counter to 0 whenever stack is inactive
        s = df[col]
        df[out_col] = s.groupby((s != s.shift()).cumsum()).cumsum()
        new_cols.append(out_col)

    # Fresh 5m EMA 9 cross within the last 3 bars (distinguishes early break vs. late chase)
    above_5m = (df["close"] > df["ema9_5m"]).astype(int)
    df["fresh_bull_5m_break"] = ((above_5m == 1) & (above_5m.shift(3) == 0)).astype(int)
    df["fresh_bear_5m_break"] = ((above_5m == 0) & (above_5m.shift(3) == 1)).astype(int)
    new_cols += ["fresh_bull_5m_break", "fresh_bear_5m_break"]

    return df, new_cols


def evaluate_filtered_buckets(y_true: np.ndarray, probs: np.ndarray, k_atr: int) -> dict:
    """Compute ROC-AUC, raw setup WR/EV, and Top-30% / Top-20% ML-filtered WR/EV."""
    auc = roc_auc_score(y_true, probs)
    base_wr = y_true.mean()
    base_ev = base_wr * k_atr - (1.0 - base_wr) * STOP_ATR

    res = {"auc": auc, "base_wr": base_wr, "base_ev": base_ev, "n_total": len(y_true)}
    for pct, tag in [(70, "top30"), (80, "top20")]:
        thr = np.percentile(probs, pct)
        mask = probs >= thr
        wr = y_true[mask].mean()
        ev = wr * k_atr - (1.0 - wr) * STOP_ATR
        res[f"{tag}_thr"] = thr
        res[f"{tag}_wr"] = wr
        res[f"{tag}_ev"] = ev
        res[f"{tag}_n"] = int(mask.sum())
    return res


def main():
    # 1. Load 1-minute + 1-second microstructure dataset
    df = load_and_join_data()
    df, base_features = engineer_features(df)
    df, burst_features = add_event_and_burst_features(df)

    # 2. Inject Regime Classifier v2 probabilities
    print(f"Scoring regime probabilities using {REGIME_MODEL_PATH.name}...")
    reg_bundle = joblib.load(REGIME_MODEL_PATH)
    reg_probs = reg_bundle["model"].predict_proba(df[reg_bundle["features"]])
    df["prob_chop"] = reg_probs[:, 0]
    df["prob_trend_up"] = reg_probs[:, 1]
    df["prob_trend_down"] = reg_probs[:, 2]

    specialist_features = base_features + burst_features + [
        "atr_14", "prob_chop", "prob_trend_up", "prob_trend_down"
    ]

    # 3. Compute conservative forward ATR barrier labels
    print(f"Computing 1/2/3 ATR barrier labels (stop={STOP_ATR} ATR, horizon={HORIZON_BARS}m)...")
    df = add_barrier_labels(df)

    # 4. Filter to target trading windows (06:00-09:00 and 09:45-11:30 ET)
    wdf = filter_trading_windows(df).dropna(subset=["long_1atr", "short_1atr"]).reset_index(drop=True)

    # Define candidate MTF confluence masks (strictly aligned across 1m, 2m, and 5m EMAs)
    wdf["long_setup"] = (
        (wdf["bull_stack"] == 1)
        & (wdf["close"] > wdf["ema9_1m"])
        & (wdf["close"] > wdf["ema9_2m"])
    )
    wdf["short_setup"] = (
        (wdf["bear_stack"] == 1)
        & (wdf["close"] < wdf["ema9_1m"])
        & (wdf["close"] < wdf["ema9_2m"])
    )

    # 5. Strict chronological split by trading_day (75% train / 25% out-of-sample test)
    days = sorted(wdf["trading_day"].unique())
    split_idx = int(len(days) * TRAIN_FRAC)
    train_days = set(days[:split_idx])
    test_days = set(days[split_idx:])

    print(f"\nChronological Split: Train={len(train_days)} days ({min(train_days)} -> {max(train_days)}) | "
          f"Test={len(test_days)} days ({min(test_days)} -> {max(test_days)})")

    # Tighter regularization for event-filtered sample sizes
    params = dict(
        objective="binary",
        n_estimators=250,
        learning_rate=0.02,
        max_depth=3,
        num_leaves=8,
        min_child_samples=50,
        colsample_bytree=0.65,
        subsample=0.8,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    models = {}
    summary_rows = []
    top_features_2atr = {}

    for side in ("long", "short"):
        setup_col = f"{side}_setup"
        sdf = wdf[wdf[setup_col]].copy()
        tr_df = sdf[sdf["trading_day"].isin(train_days)]
        te_df = sdf[sdf["trading_day"].isin(test_days)]

        print(f"\n[{side.upper()} MTF Confluence Setups] Train={len(tr_df):,} bars | Test={len(te_df):,} bars")

        X_tr = tr_df[specialist_features]
        X_te = te_df[specialist_features]

        for k in TARGETS_ATR:
            col = f"{side}_{k}atr"
            y_tr = tr_df[col].astype(int).values
            y_te = te_df[col].astype(int).values

            model = lgb.LGBMClassifier(**params)
            model.fit(X_tr, y_tr)
            probs_te = model.predict_proba(X_te)[:, 1]

            m = evaluate_filtered_buckets(y_te, probs_te, k_atr=k)
            summary_rows.append({
                "specialist": col,
                "Test_N": m["n_total"],
                "AUC": round(m["auc"], 3),
                "Raw_WR": f"{m['base_wr']*100:.1f}%",
                "Raw_EV": f"{m['base_ev']:+.3f}",
                "Top30_WR": f"{m['top30_wr']*100:.1f}%",
                "Top30_EV": f"{m['top30_ev']:+.3f}",
                "Top20_WR": f"{m['top20_wr']*100:.1f}%",
                "Top20_EV": f"{m['top20_ev']:+.3f}",
            })

            if k == 2:
                imp = pd.Series(model.feature_importances_, index=specialist_features).sort_values(ascending=False)
                top_features_2atr[col] = imp.head(10)

            # Refit on 100% of setup bars for deployment bundle
            final_model = lgb.LGBMClassifier(**params)
            final_model.fit(sdf[specialist_features], sdf[col].astype(int).values)
            models[col] = final_model

    print("\n=== v2 Event-Driven Specialist Performance (Chronological Holdout) ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\n--- Top 10 Features (short_2atr) ---")
    print(top_features_2atr["short_2atr"].to_string())

    joblib.dump(
        {
            "models": models,
            "features": specialist_features,
            "stop_atr": STOP_ATR,
            "targets_atr": TARGETS_ATR,
            "horizon_bars": HORIZON_BARS,
        },
        SPECIALIST_OUT,
    )
    print(f"\nSaved 6 v2 Event-Driven Specialist models to {SPECIALIST_OUT}")


if __name__ == "__main__":
    main()