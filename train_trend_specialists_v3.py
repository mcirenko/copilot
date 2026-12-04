"""
Trend / Momentum Specialist Agents v3 — Discrete Triggers & True Realized-R (Phase 4)
=====================================================================================

Design Decisions & Changes from v2:
* True Discrete Entry Triggers (Replacing Continuous State):
  Instead of scoring every minute while `bull_stack`/`bear_stack` is active
  (~65 bars/day of late chases), isolates two specific, tradable entry moments:
    - Trigger A (Fresh Break): First 1–2 bars where the MTF EMA 9/20 stack
      completes (`bars_in_stack <= 2`) or price freshly crosses 5m EMA 9.
    - Trigger B (Pullback Rejection): Already inside an active MTF stack
      (`bars_in_stack > 2`), price pulls back to tag `ema9_1m` or `ema9_2m`
      and closes back in the trend direction (`close > open` for Longs,
      `close < open` for Shorts).
* Trigger Debouncing (3-Bar Cooldown): Prevents back-to-back bars of the same
  breakout from firing duplicate signals and inflating sample counts.
* True Realized-R Accounting (Fixing Timeout Distortion):
  - Binary target (`1` = target hit strictly before stop within 15m, `0` = else)
    is still used to train the probability classifier.
  - Expected Value (EV) and Profit Factor (PF) are now computed from *actual*
    realized R: `+k` if target hits first, `-1.0` if stop hits first (or same
    bar, conservatively), and actual mark-to-market `(exit_close - entry) / atr`
    on a 15-minute timeout—instead of falsely penalizing timeouts as `-1.0R`.
* Honest Friction Modeling: Subtracts 0.50 NQ points (2 ticks round-trip
  slippage/commission) converted into R-multiples (`0.50 / (STOP_ATR * atr)`)
  for every trade so Net EV reflects live execution reality.
* Trigger Candle Micro-Structure: Adds `body_ratio`, `upper_wick_ratio`,
  `lower_wick_ratio`, `bar_range_atr`, and trigger-type flags (`is_fresh_break`,
  `is_pullback_reject`) so the model can separate clean rejections from
  exhausted climactic candles.
* Zero DataFrame Fragmentation: Builds all new feature columns in a dictionary
  and joins once via `pd.concat(..., axis=1)` to eliminate pandas warnings.
* Stronger Small-Sample Regularization: Tightens LightGBM (`max_depth=3`,
  `num_leaves=7`, `min_child_samples=40`, `reg_alpha=3.0`, `reg_lambda=15.0`)
  to prevent overfitting on the cleaner, smaller discrete-trigger dataset.
* Persistence: Saves all 6 specialist models, feature list, and metadata to
  `data\trend_specialists_v3.joblib`.
"""

from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Reuse the base 1m/1s loader, structural features, window filter, and DuckDB burst extractor
from train_regime_v2 import load_and_join_data, engineer_features
from train_trend_specialists import (
    filter_trading_windows,
    STOP_ATR,
    TARGETS_ATR,
    HORIZON_BARS,
    TRAIN_FRAC,
)
from train_trend_specialists_v2 import extract_subminute_bursts

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
REGIME_MODEL_PATH = DATA_DIR / "regime_model_v2.joblib"
SPECIALIST_OUT = DATA_DIR / "trend_specialists_v3.joblib"

# Execution realism & trigger spacing parameters
COOLDOWN_BARS = 3      # Minimum 1-minute bars between discrete triggers on the same side
SLIPPAGE_PTS = 0.50    # 2 ticks round-trip friction on NQ (0.25 pt/tick)


def add_v3_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Merge 5s/15s/30s sub-minute order flow bursts and compute setup-timing +
    trigger-candle geometry features in a single defragmented pd.concat pass.
    """
    print("Extracting 5s/15s/30s sub-minute order flow bursts via DuckDB...")
    for sym, pfx in [("NQ", "nq_b_"), ("ES", "es_b_"), ("YM", "ym_b_")]:
        burst_df = extract_subminute_bursts(sym, pfx)
        df = df.merge(burst_df, on="bar_end_et", how="left")

    new_data = {}

    # 1. Sub-minute order flow acceleration & tape-speed burst share
    for pfx, m_pfx in [("nq_b_", "nq_m_"), ("es_b_", "es_m_"), ("ym_b_", "ym_m_")]:
        # Positive = order flow is accelerating in the final 15s vs full 60s
        new_data[f"{pfx}dlt_accel_15s_vs_60s"] = df[f"{pfx}dlt_ratio_15s"] - df[f"{m_pfx}delta_ratio_1m"]
        # >0.25 means tape speed is concentrated in the final 15 seconds of the bar
        new_data[f"{pfx}ntr_share_15s"] = df[f"{pfx}ntr_15s"] / df[f"{m_pfx}ntr_1m"].replace(0, np.nan)

    # Intermarket 15-second burst alignment (-3 to +3) and flow divergence
    new_data["idx_burst_align_15s"] = (
        np.sign(df["nq_b_dlt_ratio_15s"].fillna(0))
        + np.sign(df["es_b_dlt_ratio_15s"].fillna(0))
        + np.sign(df["ym_b_dlt_ratio_15s"].fillna(0))
    )
    new_data["nq_minus_es_burst_15s"] = df["nq_b_dlt_ratio_15s"] - df["es_b_dlt_ratio_15s"]
    new_data["nq_minus_ym_burst_15s"] = df["nq_b_dlt_ratio_15s"] - df["ym_b_dlt_ratio_15s"]

    # 2. Setup freshness: consecutive bars spent in bull_stack / bear_stack
    for col, out_col in [("bull_stack", "bars_in_bull_stack"), ("bear_stack", "bars_in_bear_stack")]:
        s = df[col]
        new_data[out_col] = s.groupby((s != s.shift()).cumsum()).cumsum()

    # Fresh 5m EMA 9 cross within the last 3 bars
    above_5m = (df["close"] > df["ema9_5m"]).astype(int)
    new_data["fresh_bull_5m_break"] = ((above_5m == 1) & (above_5m.shift(3) == 0)).astype(int)
    new_data["fresh_bear_5m_break"] = ((above_5m == 0) & (above_5m.shift(3) == 1)).astype(int)

    # 3. Trigger candle geometry (critical for separating clean rejections from climaxes)
    bar_rng = (df["high"] - df["low"]).replace(0, np.nan)
    atr = df["atr_14"].replace(0, np.nan)
    body = (df["close"] - df["open"]).abs()
    upper_wick = df["high"] - np.maximum(df["open"], df["close"])
    lower_wick = np.minimum(df["open"], df["close"]) - df["low"]

    new_data["bar_range_atr"] = bar_rng / atr
    new_data["body_ratio"] = body / bar_rng
    new_data["upper_wick_ratio"] = upper_wick / bar_rng
    new_data["lower_wick_ratio"] = lower_wick / bar_rng
    # Close location inside the bar: 1.0 = closed at high, 0.0 = closed at low
    new_data["close_pos_in_bar"] = (df["close"] - df["low"]) / bar_rng

    # 4. Regime Classifier v2 probabilities injected cleanly in the same concat
    print(f"Scoring regime probabilities using {REGIME_MODEL_PATH.name}...")
    reg_bundle = joblib.load(REGIME_MODEL_PATH)
    reg_probs = reg_bundle["model"].predict_proba(df[reg_bundle["features"]])
    new_data["prob_chop"] = reg_probs[:, 0]
    new_data["prob_trend_up"] = reg_probs[:, 1]
    new_data["prob_trend_down"] = reg_probs[:, 2]

    # Single defragmented concat
    df = pd.concat([df, pd.DataFrame(new_data, index=df.index)], axis=1)

    # Collect all newly added burst + timing + candle + regime feature names
    added_cols = []
    for pfx in ("nq_b_", "es_b_", "ym_b_"):
        added_cols += [
            f"{pfx}dlt_ratio_5s", f"{pfx}dlt_ratio_15s", f"{pfx}dlt_ratio_30s",
            f"{pfx}large_ntr_15s", f"{pfx}spread_15s",
        ]
    added_cols += list(new_data.keys())
    return df, added_cols


def debounce_mask_by_day(mask: pd.Series, days: pd.Series, cooldown: int) -> np.ndarray:
    """Enforce a minimum `cooldown` bar gap between consecutive True signals per trading_day."""
    out = np.zeros(len(mask), dtype=bool)
    mask_arr = mask.values
    day_arr = days.values

    last_day = None
    last_idx = -cooldown - 1
    for i in range(len(mask_arr)):
        if day_arr[i] != last_day:
            last_day = day_arr[i]
            last_idx = -cooldown - 1
        if mask_arr[i] and (i - last_idx) > cooldown:
            out[i] = True
            last_idx = i
    return out


def add_discrete_triggers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build discrete, debounced Long and Short entry triggers:
      - Trigger A (Fresh Break): First 1-2 bars of MTF stack or fresh 5m EMA 9 cross.
      - Trigger B (Pullback Rejection): Active MTF stack, wick tags 1m/2m EMA 9,
        and candle closes back in trend direction.
    """
    # --- LONG TRIGGERS ---
    long_fresh = (
        (df["bull_stack"] == 1)
        & ((df["bars_in_bull_stack"] <= 2) | (df["fresh_bull_5m_break"] == 1))
        & (df["close"] > df["ema9_1m"])
        & (df["close"] > df["ema9_2m"])
    )
    long_pullback = (
        (df["bull_stack"] == 1)
        & (df["bars_in_bull_stack"] > 2)
        & ((df["low"] <= df["ema9_1m"]) | (df["low"] <= df["ema9_2m"]))
        & (df["close"] > df["ema9_1m"])
        & (df["close"] > df["open"])
    )
    long_raw = long_fresh | long_pullback

    # --- SHORT TRIGGERS ---
    short_fresh = (
        (df["bear_stack"] == 1)
        & ((df["bars_in_bear_stack"] <= 2) | (df["fresh_bear_5m_break"] == 1))
        & (df["close"] < df["ema9_1m"])
        & (df["close"] < df["ema9_2m"])
    )
    short_pullback = (
        (df["bear_stack"] == 1)
        & (df["bars_in_bear_stack"] > 2)
        & ((df["high"] >= df["ema9_1m"]) | (df["high"] >= df["ema9_2m"]))
        & (df["close"] < df["ema9_1m"])
        & (df["close"] < df["open"])
    )
    short_raw = short_fresh | short_pullback

    trig_data = {
        "long_trigger": debounce_mask_by_day(long_raw, df["trading_day"], COOLDOWN_BARS),
        "short_trigger": debounce_mask_by_day(short_raw, df["trading_day"], COOLDOWN_BARS),
        "is_fresh_break": (long_fresh | short_fresh).astype(int),
        "is_pullback_reject": (long_pullback | short_pullback).astype(int),
    }
    return pd.concat([df, pd.DataFrame(trig_data, index=df.index)], axis=1)


def add_true_barrier_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute both:
      1. Binary target (`{side}_{k}atr_win`): 1 if +k ATR hit strictly before -1 ATR
         stop within HORIZON_BARS, else 0.
      2. True Realized Net R (`{side}_{k}atr_net_r`):
           +k.0 - friction_r   if target hit first
           -1.0 - friction_r   if stop hit first (or same bar, conservatively)
           mtm_r - friction_r  if neither hit within HORIZON_BARS (actual close at +15m)
    """
    n = len(df)
    win_arrays = {
        f"{side}_{k}atr_win": np.full(n, np.nan, dtype=np.float32)
        for side in ("long", "short")
        for k in TARGETS_ATR
    }
    net_r_arrays = {
        f"{side}_{k}atr_net_r": np.full(n, np.nan, dtype=np.float32)
        for side in ("long", "short")
        for k in TARGETS_ATR
    }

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

            stop_dist = STOP_ATR * a
            friction_r = SLIPPAGE_PTS / stop_dist
            fh = h[i + 1 : i + 1 + HORIZON_BARS]
            fl = l[i + 1 : i + 1 + HORIZON_BARS]
            exit_mtm = c[i + HORIZON_BARS]

            # --- LONG ---
            long_stop_px = entry - stop_dist
            s_hits = np.flatnonzero(fl <= long_stop_px)
            first_stop = int(s_hits[0]) if len(s_hits) > 0 else HORIZON_BARS + 1
            long_mtm_r = (exit_mtm - entry) / stop_dist

            for k in TARGETS_ATR:
                t_hits = np.flatnonzero(fh >= entry + k * a)
                first_tgt = int(t_hits[0]) if len(t_hits) > 0 else HORIZON_BARS + 1

                if first_tgt < first_stop and first_tgt < HORIZON_BARS:
                    win_arrays[f"long_{k}atr_win"][idx[i]] = 1.0
                    net_r_arrays[f"long_{k}atr_net_r"][idx[i]] = float(k) - friction_r
                elif first_stop <= first_tgt and first_stop < HORIZON_BARS:
                    win_arrays[f"long_{k}atr_win"][idx[i]] = 0.0
                    net_r_arrays[f"long_{k}atr_net_r"][idx[i]] = -STOP_ATR - friction_r
                else:
                    # Timeout: exit at market at +HORIZON_BARS
                    win_arrays[f"long_{k}atr_win"][idx[i]] = 0.0
                    net_r_arrays[f"long_{k}atr_net_r"][idx[i]] = long_mtm_r - friction_r

            # --- SHORT ---
            short_stop_px = entry + stop_dist
            s_hits = np.flatnonzero(fh >= short_stop_px)
            first_stop = int(s_hits[0]) if len(s_hits) > 0 else HORIZON_BARS + 1
            short_mtm_r = (entry - exit_mtm) / stop_dist

            for k in TARGETS_ATR:
                t_hits = np.flatnonzero(fl <= entry - k * a)
                first_tgt = int(t_hits[0]) if len(t_hits) > 0 else HORIZON_BARS + 1

                if first_tgt < first_stop and first_tgt < HORIZON_BARS:
                    win_arrays[f"short_{k}atr_win"][idx[i]] = 1.0
                    net_r_arrays[f"short_{k}atr_net_r"][idx[i]] = float(k) - friction_r
                elif first_stop <= first_tgt and first_stop < HORIZON_BARS:
                    win_arrays[f"short_{k}atr_win"][idx[i]] = 0.0
                    net_r_arrays[f"short_{k}atr_net_r"][idx[i]] = -STOP_ATR - friction_r
                else:
                    win_arrays[f"short_{k}atr_win"][idx[i]] = 0.0
                    net_r_arrays[f"short_{k}atr_net_r"][idx[i]] = short_mtm_r - friction_r

    label_df = pd.DataFrame({**win_arrays, **net_r_arrays}, index=df.index)
    return pd.concat([df, label_df], axis=1)


def calc_profit_factor(net_r: np.ndarray) -> float:
    """Gross winning R divided by absolute gross losing R."""
    gains = net_r[net_r > 0].sum()
    losses = np.abs(net_r[net_r < 0].sum())
    return float(gains / losses) if losses > 0 else np.inf


def evaluate_specialist(y_win: np.ndarray, net_r: np.ndarray, probs: np.ndarray) -> dict:
    """Evaluate ROC-AUC, raw baseline, and Top-30% / Top-20% ML-filtered Net EV & PF."""
    res = {
        "n_total": len(y_win),
        "auc": roc_auc_score(y_win, probs),
        "raw_wr": y_win.mean(),
        "raw_ev": net_r.mean(),
        "raw_pf": calc_profit_factor(net_r),
    }
    for pct, tag in [(70, "top30"), (80, "top20")]:
        thr = np.percentile(probs, pct)
        m = probs >= thr
        res[f"{tag}_n"] = int(m.sum())
        res[f"{tag}_wr"] = y_win[m].mean()
        res[f"{tag}_ev"] = net_r[m].mean()
        res[f"{tag}_pf"] = calc_profit_factor(net_r[m])
        res[f"{tag}_thr"] = float(thr)
    return res


def main():
    # 1. Load 1-minute + 1-second microstructure dataset
    df = load_and_join_data()
    df, base_features = engineer_features(df)
    df, added_features = add_v3_features(df)

    # 2. Build discrete, debounced entry triggers
    df = add_discrete_triggers(df)

    # 3. Compute true realized-R barrier labels (with 2-tick slippage)
    print(f"Computing true realized-R barrier labels (stop={STOP_ATR} ATR, horizon={HORIZON_BARS}m, slippage={SLIPPAGE_PTS}pt)...")
    df = add_true_barrier_labels(df)

    # 4. Filter to target trading windows (06:00-09:00 and 09:45-11:30 ET)
    wdf = filter_trading_windows(df).dropna(subset=["long_1atr_win", "short_1atr_win"]).reset_index(drop=True)

    specialist_features = base_features + added_features + [
        "atr_14", "is_fresh_break", "is_pullback_reject"
    ]

    # 5. Strict chronological split by trading_day (75% train / 25% out-of-sample test)
    days = sorted(wdf["trading_day"].unique())
    split_idx = int(len(days) * TRAIN_FRAC)
    train_days = set(days[:split_idx])
    test_days = set(days[split_idx:])

    print(f"\nChronological Split: Train={len(train_days)} days ({min(train_days)} -> {max(train_days)}) | "
          f"Test={len(test_days)} days ({min(test_days)} -> {max(test_days)})")

    # Tightly regularized LightGBM for discrete trigger counts
    params = dict(
        objective="binary",
        n_estimators=220,
        learning_rate=0.02,
        max_depth=3,
        num_leaves=7,
        min_child_samples=40,
        colsample_bytree=0.6,
        subsample=0.8,
        reg_alpha=3.0,
        reg_lambda=15.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    models = {}
    summary_rows = []
    trigger_breakdowns = []

    for side in ("long", "short"):
        trig_col = f"{side}_trigger"
        sdf = wdf[wdf[trig_col]].copy()
        tr_df = sdf[sdf["trading_day"].isin(train_days)]
        te_df = sdf[sdf["trading_day"].isin(test_days)].copy()

        avg_per_day = len(te_df) / max(len(test_days), 1)
        print(f"\n[{side.upper()} Discrete Triggers] Train={len(tr_df):,} | Test={len(te_df):,} ({avg_per_day:.1f}/day)")

        X_tr = tr_df[specialist_features]
        X_te = te_df[specialist_features]

        for k in TARGETS_ATR:
            win_col = f"{side}_{k}atr_win"
            r_col = f"{side}_{k}atr_net_r"
            name = f"{side}_{k}atr"

            y_tr = tr_df[win_col].astype(int).values
            y_te = te_df[win_col].astype(int).values
            r_te = te_df[r_col].values

            model = lgb.LGBMClassifier(**params)
            model.fit(X_tr, y_tr)
            probs_te = model.predict_proba(X_te)[:, 1]

            m = evaluate_specialist(y_te, r_te, probs_te)
            summary_rows.append({
                "specialist": name,
                "Test_N": m["n_total"],
                "AUC": round(m["auc"], 3),
                "Raw_WR": f"{m['raw_wr']*100:.1f}%",
                "Raw_NetEV": f"{m['raw_ev']:+.3f}R",
                "Top30_NetEV": f"{m['top30_ev']:+.3f}R",
                "Top20_WR": f"{m['top20_wr']*100:.1f}%",
                "Top20_NetEV": f"{m['top20_ev']:+.3f}R",
                "Top20_PF": round(m["top20_pf"], 2),
            })

            # Save trigger-type breakdown for 2-ATR specialists
            if k == 2:
                thr20 = m["top20_thr"]
                top_mask = probs_te >= thr20
                for t_label, t_col in [("Fresh Break", "is_fresh_break"), ("Pullback Rej", "is_pullback_reject")]:
                    sub_m = top_mask & (te_df[t_col].values == 1)
                    if sub_m.sum() > 0:
                        trigger_breakdowns.append({
                            "specialist": name,
                            "trigger_type": t_label,
                            "Top20_N": int(sub_m.sum()),
                            "WR": f"{y_te[sub_m].mean()*100:.1f}%",
                            "Net_EV": f"{r_te[sub_m].mean():+.3f}R",
                            "PF": round(calc_profit_factor(r_te[sub_m]), 2),
                        })

            # Refit on 100% of discrete triggers for deployment bundle
            final_model = lgb.LGBMClassifier(**params)
            final_model.fit(sdf[specialist_features], sdf[win_col].astype(int).values)
            models[name] = final_model

    print("\n=== v3 Discrete-Trigger Specialist Performance (Net of 2-Tick Slippage) ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    if trigger_breakdowns:
        print("\n=== 2-ATR Top-20% Breakdown by Trigger Type (Fresh Break vs. Pullback) ===")
        print(pd.DataFrame(trigger_breakdowns).to_string(index=False))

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
        SPECIALIST_OUT,
    )
    print(f"\nSaved 6 v3 Discrete-Trigger Specialist models to {SPECIALIST_OUT}")


if __name__ == "__main__":
    main()