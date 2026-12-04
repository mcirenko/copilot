"""
Fresh Break Specialist Validation — Expanding Walk-Forward (Phase 4)
====================================================================

Design Decisions & Summary:
* Pure Fresh-Break Isolation: Drops Pullback Rejections completely and trains
  exclusively on discrete, debounced Fresh Break triggers:
    - Long Fresh Break : `bull_stack == 1` with `bars_in_bull_stack <= 2` or
      `fresh_bull_5m_break == 1`, and `close` above 1m/2m EMA 9.
    - Short Fresh Break: `bear_stack == 1` with `bars_in_bear_stack <= 2` or
      `fresh_bear_5m_break == 1`, and `close` below 1m/2m EMA 9.
* Expanding-Window Walk-Forward (4 Chronological Folds): Divides all trading
  days into 5 sequential chronological blocks (~52 days each). Trains on
  Blocks 1..k and tests strictly out-of-sample on Block k+1 for k = 1..4.
  This tests ~80% of the full year across different volatility regimes instead
  of relying on a single 66-day holdout.
* Raw Rule vs. ML Lift Comparison: Reports both the raw Fresh Break Net EV /
  Profit Factor (before ML) and the Top-30% / Top-20% ML-filtered Net EV / PF
  (net of 2-tick slippage and with true mark-to-market timeout accounting).
* Regime Consistency Check: Prints a fold-by-fold table for `short_2atr` and
  `long_2atr` so you can see immediately whether the edge holds up across all
  four quarters or only worked in one lucky stretch.
* Persistence: Refits all 6 Fresh-Break-only specialists on 100% of available
  Fresh Break triggers and saves them to `data\fresh_break_specialists_v1.joblib`.
"""

from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Reuse verified ETL, feature engineering, barrier labeling, and utilities
from train_regime_v2 import load_and_join_data, engineer_features
from train_trend_specialists import (
    filter_trading_windows,
    STOP_ATR,
    TARGETS_ATR,
    HORIZON_BARS,
)
from train_trend_specialists_v3 import (
    add_v3_features,
    add_true_barrier_labels,
    debounce_mask_by_day,
    calc_profit_factor,
    COOLDOWN_BARS,
    SLIPPAGE_PTS,
)

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
MODEL_OUT = DATA_DIR / "fresh_break_specialists_v1.joblib"
N_BLOCKS = 5  # 5 chronological blocks -> 4 expanding walk-forward test folds


def add_fresh_break_triggers(df: pd.DataFrame) -> pd.DataFrame:
    """Identify and debounce pure Fresh Break triggers (no pullback rejections)."""
    long_fresh = (
        (df["bull_stack"] == 1)
        & ((df["bars_in_bull_stack"] <= 2) | (df["fresh_bull_5m_break"] == 1))
        & (df["close"] > df["ema9_1m"])
        & (df["close"] > df["ema9_2m"])
    )
    short_fresh = (
        (df["bear_stack"] == 1)
        & ((df["bars_in_bear_stack"] <= 2) | (df["fresh_bear_5m_break"] == 1))
        & (df["close"] < df["ema9_1m"])
        & (df["close"] < df["ema9_2m"])
    )

    trig_df = pd.DataFrame(
        {
            "long_fb": debounce_mask_by_day(long_fresh, df["trading_day"], COOLDOWN_BARS),
            "short_fb": debounce_mask_by_day(short_fresh, df["trading_day"], COOLDOWN_BARS),
        },
        index=df.index,
    )
    return pd.concat([df, trig_df], axis=1)


def make_expanding_folds(days: list[str], n_blocks: int = N_BLOCKS) -> list[tuple[set[str], set[str], str]]:
    """Split sorted trading days into expanding-window (train_days, test_days, label) folds."""
    blocks = np.array_split(days, n_blocks)
    folds = []
    for k in range(1, n_blocks):
        train_days = set(np.concatenate(blocks[:k]).tolist())
        test_list = blocks[k].tolist()
        test_days = set(test_list)
        label = f"F{k} ({test_list[0]}..{test_list[-1]})"
        folds.append((train_days, test_days, label))
    return folds


def main():
    # 1. Load 1-minute + 1-second microstructure data and engineer all v3 features
    df = load_and_join_data()
    df, base_features = engineer_features(df)
    df, added_features = add_v3_features(df)
    df = add_fresh_break_triggers(df)

    # 2. Compute true realized-R barrier labels (with 2-tick slippage)
    print(f"Computing true realized-R barrier labels (stop={STOP_ATR} ATR, horizon={HORIZON_BARS}m, slippage={SLIPPAGE_PTS}pt)...")
    df = add_true_barrier_labels(df)

    # 3. Filter to target trading windows (06:00-09:00 and 09:45-11:30 ET)
    wdf = filter_trading_windows(df).dropna(subset=["long_1atr_win", "short_1atr_win"]).reset_index(drop=True)
    specialist_features = base_features + added_features + ["atr_14"]

    # 4. Build 4 expanding chronological walk-forward folds
    all_days = sorted(wdf["trading_day"].unique())
    folds = make_expanding_folds(all_days, N_BLOCKS)
    print(f"\nWalk-Forward Setup: {len(all_days)} trading days -> {len(folds)} expanding OOF folds")

    # Strongly regularized shallow trees to prevent overfitting on smaller Fresh-Break counts
    params = dict(
        objective="binary",
        n_estimators=200,
        learning_rate=0.02,
        max_depth=3,
        num_leaves=6,
        min_child_samples=35,
        colsample_bytree=0.6,
        subsample=0.8,
        reg_alpha=3.0,
        reg_lambda=15.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    models = {}
    pooled_summary = []
    fold_details_2atr = []
    short_2atr_imp = pd.Series(0.0, index=specialist_features)

    for side in ("long", "short"):
        sdf = wdf[wdf[f"{side}_fb"]].copy()
        print(f"\n[{side.upper()} Fresh Breaks] Total triggers across year: {len(sdf):,} ({len(sdf)/len(all_days):.1f}/day)")

        for k in TARGETS_ATR:
            win_col = f"{side}_{k}atr_win"
            r_col = f"{side}_{k}atr_net_r"
            name = f"{side}_{k}atr"

            oof_y = []
            oof_r = []
            oof_p = []
            oof_top30_mask = []
            oof_top20_mask = []

            for train_days, test_days, fold_label in folds:
                tr_df = sdf[sdf["trading_day"].isin(train_days)]
                te_df = sdf[sdf["trading_day"].isin(test_days)]
                if len(tr_df) < 50 or len(te_df) < 20:
                    continue

                y_tr = tr_df[win_col].astype(int).values
                y_te = te_df[win_col].astype(int).values
                r_te = te_df[r_col].values

                model = lgb.LGBMClassifier(**params)
                model.fit(tr_df[specialist_features], y_tr)
                p_te = model.predict_proba(te_df[specialist_features])[:, 1]

                # Per-fold top-30% and top-20% ranking masks
                m30 = p_te >= np.percentile(p_te, 70)
                m20 = p_te >= np.percentile(p_te, 80)

                oof_y.append(y_te)
                oof_r.append(r_te)
                oof_p.append(p_te)
                oof_top30_mask.append(m30)
                oof_top20_mask.append(m20)

                if k == 2:
                    fold_details_2atr.append({
                        "specialist": name,
                        "fold": fold_label,
                        "N": len(y_te),
                        "AUC": round(roc_auc_score(y_te, p_te), 3),
                        "Raw_EV": f"{r_te.mean():+.3f}R",
                        "Top30_EV": f"{r_te[m30].mean():+.3f}R",
                        "Top20_EV": f"{r_te[m20].mean():+.3f}R",
                        "Top20_PF": round(calc_profit_factor(r_te[m20]), 2),
                    })
                    if side == "short":
                        short_2atr_imp += pd.Series(model.feature_importances_, index=specialist_features)

            # Pool all 4 out-of-sample folds for overall annual metrics
            all_y = np.concatenate(oof_y)
            all_r = np.concatenate(oof_r)
            all_p = np.concatenate(oof_p)
            all_m30 = np.concatenate(oof_top30_mask)
            all_m20 = np.concatenate(oof_top20_mask)

            pooled_summary.append({
                "specialist": name,
                "OOF_N": len(all_y),
                "AUC": round(roc_auc_score(all_y, all_p), 3),
                "Raw_WR": f"{all_y.mean()*100:.1f}%",
                "Raw_NetEV": f"{all_r.mean():+.3f}R",
                "Raw_PF": round(calc_profit_factor(all_r), 2),
                "Top30_NetEV": f"{all_r[all_m30].mean():+.3f}R",
                "Top20_WR": f"{all_y[all_m20].mean()*100:.1f}%",
                "Top20_NetEV": f"{all_r[all_m20].mean():+.3f}R",
                "Top20_PF": round(calc_profit_factor(all_r[all_m20]), 2),
            })

            # Fit final deployment model on 100% of Fresh Break triggers
            final_model = lgb.LGBMClassifier(**params)
            final_model.fit(sdf[specialist_features], sdf[win_col].astype(int).values)
            models[name] = final_model

    print("\n=== Pooled Walk-Forward Results (All 4 OOF Folds, Net of 2-Tick Slippage) ===")
    print(pd.DataFrame(pooled_summary).to_string(index=False))

    print("\n=== Fold-by-Fold Consistency Check (2-ATR Specialists) ===")
    print(pd.DataFrame(fold_details_2atr).to_string(index=False))

    print("\n--- Top 10 Features for short_2atr (Summed Across 4 Folds) ---")
    print(short_2atr_imp.sort_values(ascending=False).head(10).to_string())

    joblib.dump(
        {
            "models": models,
            "features": specialist_features,
            "stop_atr": STOP_ATR,
            "targets_atr": TARGETS_ATR,
            "horizon_bars": HORIZON_BARS,
            "cooldown_bars": COOLDOWN_BARS,
            "slippage_pts": SLIPPAGE_PTS,
        },
        MODEL_OUT,
    )
    print(f"\nSaved Fresh-Break Specialist models to {MODEL_OUT}")


if __name__ == "__main__":
    main()