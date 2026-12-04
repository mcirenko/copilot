"""
Trend / Momentum Specialist Agents — Multi-Target ATR Excursion (Phase 4)
=========================================================================

Design Decisions & Summary:
* Six Dedicated Specialist Models: Trains separate binary LightGBM classifiers
  for each side and target (`long_1atr`, `long_2atr`, `long_3atr`,
  `short_1atr`, `short_2atr`, `short_3atr`), all against a fixed 1.0 ATR stop.
* Target Trading Windows: Filters training and evaluation strictly to
  `06:00–09:00 ET` (Pre-Market) and `09:45–11:30 ET` (RTH Morning).
* ATR as Context (Not a Hard Filter): Retains all volatility regimes (both
  `ATR < 30` and `ATR >= 30`) so you can trade minis or micros seamlessly,
  while reporting out-of-sample performance split by volatility bucket.
* Regime Context Injection: Loads `regime_model_v2.joblib` and appends live
  `prob_chop`, `prob_trend_up`, and `prob_trend_down` probabilities as input
  features for the specialists.
* Conservative Barrier Labeling (Zero Optimism): Scans forward up to 15 minutes
  within the same `trading_day` using 1-minute `high`/`low`. If both the stop
  and target are touched inside the same 1-minute bar, it conservatively scores
  the bar as a stop-out (`0`).
* Strict Chronological Holdout: Splits by `trading_day` (first 75% train,
  most recent 25% out-of-sample test) so there is zero future leakage.
* Trading-First Evaluation: Reports ROC-AUC, Base Win Rate, and Out-of-Sample
  Expected Value (in R-multiples) for the Top 20% and Top 10% highest-confidence
  signals—where break-even is 50.0% (1R), 33.3% (2R), and 25.0% (3R).
* Persistence: Saves all 6 models and the shared feature list into a single
  bundle at `data\trend_specialists_v1.joblib`.
"""

from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Reuse the exact data loader and feature pipeline from Regime v2
from train_regime_v2 import load_and_join_data, engineer_features

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
REGIME_MODEL_PATH = DATA_DIR / "regime_model_v2.joblib"
SPECIALIST_OUT = DATA_DIR / "trend_specialists_v1.joblib"

# Labeling & split configuration
STOP_ATR = 1.0
TARGETS_ATR = (1, 2, 3)
HORIZON_BARS = 15  # Max holding window in 1-minute bars
TRAIN_FRAC = 0.75  # Chronological 75% train / 25% out-of-sample test


def add_barrier_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute binary triple-barrier labels (1 = target hit first, 0 = stop hit or timeout)
    for Long and Short across 1, 2, and 3 ATR targets vs. a 1.0 ATR stop.
    Computed strictly within each trading_day so barriers never cross session breaks.
    """
    df = df.copy()
    n = len(df)
    targets = {
        f"{side}_{k}atr": np.full(n, np.nan, dtype=np.float32)
        for side in ("long", "short")
        for k in TARGETS_ATR
    }

    # Process day-by-day using fast NumPy arrays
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

            # Future 1-minute highs and lows over the next HORIZON_BARS
            fh = h[i + 1 : i + 1 + HORIZON_BARS]
            fl = l[i + 1 : i + 1 + HORIZON_BARS]

            # --- LONG BARRIERS (stop below, target above) ---
            long_stop_px = entry - STOP_ATR * a
            stop_hits = np.flatnonzero(fl <= long_stop_px)
            first_stop = stop_hits[0] if len(stop_hits) > 0 else HORIZON_BARS + 1

            for k in TARGETS_ATR:
                tgt_px = entry + k * a
                tgt_hits = np.flatnonzero(fh >= tgt_px)
                first_tgt = tgt_hits[0] if len(tgt_hits) > 0 else HORIZON_BARS + 1
                # Strict '<' ensures same-bar stop+target touch counts conservatively as a loss (0)
                targets[f"long_{k}atr"][idx[i]] = 1.0 if (first_tgt < first_stop and first_tgt <= HORIZON_BARS) else 0.0

            # --- SHORT BARRIERS (stop above, target below) ---
            short_stop_px = entry + STOP_ATR * a
            stop_hits = np.flatnonzero(fh >= short_stop_px)
            first_stop = stop_hits[0] if len(stop_hits) > 0 else HORIZON_BARS + 1

            for k in TARGETS_ATR:
                tgt_px = entry - k * a
                tgt_hits = np.flatnonzero(fl <= tgt_px)
                first_tgt = tgt_hits[0] if len(tgt_hits) > 0 else HORIZON_BARS + 1
                targets[f"short_{k}atr"][idx[i]] = 1.0 if (first_tgt < first_stop and first_tgt <= HORIZON_BARS) else 0.0

    for col, arr in targets.items():
        df[col] = arr
    return df


def filter_trading_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only bars inside 06:00-09:00 ET and 09:45-11:30 ET."""
    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    in_pre = (mod >= 6 * 60) & (mod <= 9 * 60)
    in_rth = (mod >= 9 * 60 + 45) & (mod <= 11 * 60 + 30)
    out = df[in_pre | in_rth].copy()
    out["session_window"] = np.where(in_pre[in_pre | in_rth], "06:00-09:00", "09:45-11:30")
    return out


def evaluate_buckets(y_true: np.ndarray, probs: np.ndarray, k_atr: int) -> dict:
    """Compute ROC-AUC, base win rate, and Top-20% / Top-10% win rate & Expected Value (R)."""
    auc = roc_auc_score(y_true, probs)
    base_wr = y_true.mean()

    res = {"auc": auc, "base_wr": base_wr}
    for pct, tag in [(80, "top20"), (90, "top10")]:
        thr = np.percentile(probs, pct)
        mask = probs >= thr
        wr = y_true[mask].mean()
        # EV in R-multiples: win pays +k_atr, loss costs -1.0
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

    # 2. Inject Regime Classifier v2 probabilities as context features
    print(f"Scoring regime probabilities using {REGIME_MODEL_PATH.name}...")
    reg_bundle = joblib.load(REGIME_MODEL_PATH)
    reg_probs = reg_bundle["model"].predict_proba(df[reg_bundle["features"]])
    df["prob_chop"] = reg_probs[:, 0]
    df["prob_trend_up"] = reg_probs[:, 1]
    df["prob_trend_down"] = reg_probs[:, 2]

    # Add raw atr_14 (as volatility context for minis/micros) + regime probs
    specialist_features = base_features + [
        "atr_14", "prob_chop", "prob_trend_up", "prob_trend_down"
    ]

    # 3. Compute conservative forward ATR barrier labels across all days
    print(f"Computing 1/2/3 ATR barrier labels (stop={STOP_ATR} ATR, horizon={HORIZON_BARS}m)...")
    df = add_barrier_labels(df)

    # 4. Filter to target trading windows (06:00-09:00 and 09:45-11:30 ET)
    wdf = filter_trading_windows(df).dropna(subset=["long_1atr", "short_1atr"]).reset_index(drop=True)

    # 5. Strict chronological train / test split by trading_day
    days = sorted(wdf["trading_day"].unique())
    split_idx = int(len(days) * TRAIN_FRAC)
    train_days = set(days[:split_idx])
    test_days = set(days[split_idx:])

    train_df = wdf[wdf["trading_day"].isin(train_days)].copy()
    test_df = wdf[wdf["trading_day"].isin(test_days)].copy()

    print(f"\nWindow bars: {len(wdf):,} across {len(days)} trading days")
    print(f"Train: {len(train_df):,} bars ({min(train_days)} -> {max(train_days)}, {len(train_days)} days)")
    print(f"Test : {len(test_df):,} bars ({min(test_days)} -> {max(test_days)}, {len(test_days)} days)")

    X_tr = train_df[specialist_features]
    X_te = test_df[specialist_features]

    # Regularized LightGBM hyperparameters for noisy financial excursion targets
    params = dict(
        objective="binary",
        n_estimators=300,
        learning_rate=0.025,
        max_depth=4,
        num_leaves=15,
        min_child_samples=100,
        colsample_bytree=0.7,
        subsample=0.8,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    models = {}
    summary_rows = []

    print("\n=== Out-of-Sample Specialist Performance (Chronological Holdout) ===")
    for side in ("long", "short"):
        for k in TARGETS_ATR:
            col = f"{side}_{k}atr"
            y_tr = train_df[col].astype(int).values
            y_te = test_df[col].astype(int).values

            model = lgb.LGBMClassifier(**params)
            model.fit(X_tr, y_tr)
            probs_te = model.predict_proba(X_te)[:, 1]

            m = evaluate_buckets(y_te, probs_te, k_atr=k)
            summary_rows.append({
                "specialist": col,
                "AUC": round(m["auc"], 3),
                "Base_WR": f"{m['base_wr']*100:.1f}%",
                "Top20_WR": f"{m['top20_wr']*100:.1f}%",
                "Top20_EV(R)": f"{m['top20_ev']:+.3f}",
                "Top10_WR": f"{m['top10_wr']*100:.1f}%",
                "Top10_EV(R)": f"{m['top10_ev']:+.3f}",
                "Top10_Thr": round(m["top10_thr"], 3),
            })

            # Refit on 100% of available data for live deployment
            final_model = lgb.LGBMClassifier(**params)
            final_model.fit(wdf[specialist_features], wdf[col].astype(int).values)
            models[col] = final_model

            # Breakdown by volatility (ATR < 30 vs >= 30) on Top 10% OOF signals
            test_df[f"p_{col}"] = probs_te

    print(pd.DataFrame(summary_rows).to_string(index=False))

    # Print Volatility & Session breakdown for the 2-ATR specialists (your core scalp target)
    print("\n=== 2-ATR Specialists: Top-10% OOF Breakdown by Volatility & Window ===")
    for side in ("long", "short"):
        col = f"{side}_2atr"
        thr = np.percentile(test_df[f"p_{col}"], 90)
        sub = test_df[test_df[f"p_{col}"] >= thr]
        for label, mask in [
            ("ATR < 30 ", sub["atr_14"] < 30),
            ("ATR >= 30", sub["atr_14"] >= 30),
            ("06:00-09:00", sub["session_window"] == "06:00-09:00"),
            ("09:45-11:30", sub["session_window"] == "09:45-11:30"),
        ]:
            s = sub[mask]
            if len(s) == 0:
                continue
            wr = s[col].mean()
            ev = wr * 2.0 - (1.0 - wr) * 1.0
            print(f"  {col:10s} | {label:11s} | n={len(s):4d} | WR={wr*100:5.1f}% | EV={ev:+.3f}R")

    # Save all 6 specialist models in a single bundle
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
    print(f"\nSaved 6 Trend/Momentum specialist models to {SPECIALIST_OUT}")


if __name__ == "__main__":
    main()