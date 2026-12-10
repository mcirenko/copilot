r"""
Feruza Phase 6 — #1 Live MR Veto Check, #3 Daily ATR ML Specialist & Scalp Discovery
====================================================================================

Strict Zero-Lookahead & Lockbox Discipline:
  * Chronological split by Globex trading day (YYYY-MM-DD): 75% Dev / 25% Untouched Lockbox.
  * All scalers, feature screens, models, and p70/p80/p85 thresholds are fit ONLY on Dev.
  * Lockbox is scored exactly once at the end.

Usage:
  python research_1_and_3_ml.py
  python research_1_and_3_ml.py --merged-parquet path\to\merged_137_features.parquet
"""

import argparse
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from research_voice_hypotheses import build_features, load_nq_1m

warnings.filterwarnings("ignore", category=UserWarning)

FRICTION_PTS = 0.75
COOLDOWN_BARS = 5


def label_events(
    df: pd.DataFrame,
    mask: pd.Series,
    side: int,
    stop_atr: float,
    target_atr: float,
    horizon: int = 15,
    cooldown: int = COOLDOWN_BARS,
) -> pd.DataFrame:
    r"""Extract cooled-down trigger events with net-of-friction triple-barrier R."""
    idx = np.flatnonzero(mask.values)
    if len(idx) == 0:
        return pd.DataFrame()

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr_14"].values
    n_total = len(df)

    rows = []
    last_i = -999999
    for i in idx:
        if i - last_i < cooldown or i + horizon >= n_total:
            continue
        risk = stop_atr * atr[i]
        reward = target_atr * atr[i]
        if not np.isfinite(risk) or risk <= 0.25:
            continue
        last_i = i

        entry = c[i]
        sl_px = entry - risk if side == 1 else entry + risk
        tp_px = entry + reward if side == 1 else entry - reward

        pnl_pts = None
        for k in range(i + 1, i + horizon + 1):
            hit_sl = (l[k] <= sl_px) if side == 1 else (h[k] >= sl_px)
            hit_tp = (h[k] >= tp_px) if side == 1 else (l[k] <= tp_px)
            if hit_sl:
                pnl_pts = -risk
                break
            if hit_tp:
                pnl_pts = reward
                break

        if pnl_pts is None:
            pnl_pts = (c[i + horizon] - entry) * side

        net_r = (pnl_pts - FRICTION_PTS) / risk
        rows.append((i, side, net_r, int(net_r > 0)))

    if not rows:
        return pd.DataFrame()

    ev = pd.DataFrame(rows, columns=["bar_pos", "side", "net_r", "y"])
    ev["ts"] = df.index[ev["bar_pos"].values]
    ev["tday"] = df["tday"].iloc[ev["bar_pos"].values].dt.strftime("%Y-%m-%d").to_numpy()
    return ev


def summarize_r(r_vals: np.ndarray) -> dict[str, float]:
    if len(r_vals) == 0:
        return {"n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan}
    gw = r_vals[r_vals > 0].sum()
    gl = -r_vals[r_vals < 0].sum()
    return {
        "n": int(len(r_vals)),
        "win_pct": round(100.0 * (r_vals > 0).mean(), 1),
        "ev_r": round(float(r_vals.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
    }


def walk_forward_ml(
    ev: pd.DataFrame,
    X_all: pd.DataFrame,
    dev_days: set[str],
    lkb_days: set[str],
    label: str,
    n_splits: int = 5,
    C: float = 0.05,
) -> None:
    r"""Purged expanding-window walk-forward LogReg on Dev, scored once on Lockbox."""
    if ev.empty or len(ev) < 100:
        print(f"[{label}] Too few events ({len(ev)}). Skipping.")
        return

    ev_dev = ev[ev["tday"].isin(dev_days)].reset_index(drop=True)
    ev_lkb = ev[ev["tday"].isin(lkb_days)].reset_index(drop=True)

    feat_cols = list(X_all.columns)
    X_dev = X_all.iloc[ev_dev["bar_pos"].values].reset_index(drop=True)
    y_dev = ev_dev["y"].values
    r_dev = ev_dev["net_r"].values

    X_lkb = X_all.iloc[ev_lkb["bar_pos"].values].reset_index(drop=True)
    r_lkb = ev_lkb["net_r"].values

    # Expanding-window chronological OOF on Dev (1-day embargo)
    dev_unique_days = sorted(ev_dev["tday"].unique())
    fold_bounds = np.linspace(0, len(dev_unique_days), n_splits + 2, dtype=int)
    oof_probs = np.full(len(ev_dev), np.nan)

    def _make_pipe():
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=C, max_iter=500, class_weight="balanced")),
        ])

    for f in range(1, n_splits + 1):
        tr_end = max(1, fold_bounds[f] - 1)  # 1-day embargo
        va_start = fold_bounds[f]
        va_end = fold_bounds[f + 1]
        tr_days = set(dev_unique_days[:tr_end])
        va_days = set(dev_unique_days[va_start:va_end])

        tr_m = ev_dev["tday"].isin(tr_days).values
        va_m = ev_dev["tday"].isin(va_days).values
        if tr_m.sum() < 40 or va_m.sum() == 0 or len(np.unique(y_dev[tr_m])) < 2:
            continue
        pipe = _make_pipe()
        pipe.fit(X_dev.loc[tr_m], y_dev[tr_m])
        oof_probs[va_m] = pipe.predict_proba(X_dev.loc[va_m])[:, 1]

    valid_oof = np.isfinite(oof_probs)
    if valid_oof.sum() < 50:
        print(f"[{label}] Insufficient OOF predictions ({valid_oof.sum()}).")
        return

    # Refit on all Dev, score untouched Lockbox once
    final_pipe = _make_pipe()
    final_pipe.fit(X_dev, y_dev)
    lkb_probs = final_pipe.predict_proba(X_lkb)[:, 1] if len(ev_lkb) > 0 else np.array([])

    print(f"\n=== {label} ===")
    rows = []
    for tag, q in [("All (Baseline)", 0.0), ("Top 30% (p70)", 0.70), ("Top 20% (p80)", 0.80), ("Top 15% (p85)", 0.85)]:
        thr = -1.0 if q == 0.0 else float(np.nanquantile(oof_probs[valid_oof], q))
        d_m = valid_oof & (oof_probs >= thr)
        l_m = (lkb_probs >= thr) if len(lkb_probs) else np.array([], dtype=bool)
        ds = summarize_r(r_dev[d_m])
        ls = summarize_r(r_lkb[l_m]) if len(lkb_probs) else summarize_r(np.array([]))
        rows.append({
            "Tier": tag, "Thr": round(thr, 3),
            "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_PF": ds["pf"],
            "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # Top standardized feature weights
    coefs = final_pipe.named_steps["clf"].coef_[0]
    order = np.argsort(np.abs(coefs))[::-1][:10]
    top_str = ", ".join(f"{feat_cols[k]} ({coefs[k]:+.3f})" for k in order)
    print(f"Top Drivers: {top_str}")


def run_task_1_live_mr_veto(
    df_raw: pd.DataFrame,
    df_feat: pd.DataFrame,
    dev_days: set[str],
    lkb_days: set[str],
    source_name: str,
) -> None:
    r"""#1: Test bear_stack == 0 veto directly on copilot_live_bundle.joblib's long_mr_stop1.5."""
    print("\n" + "=" * 80)
    print("TASK #1: Testing bear_stack == 0 Veto on Existing long_mr_stop1.5 Specialist")
    print("=" * 80)

    bundle_path = Path("data/copilot_live_bundle.joblib")
    if not bundle_path.exists():
        print("[Task #1] data/copilot_live_bundle.joblib not found — skipping live bundle test.")
        return

    bundle = joblib.load(bundle_path)
    spec_dict = bundle.get("specialists") or bundle.get("models") or bundle
    mr_key = next((k for k in spec_dict.keys() if "long_mr" in str(k).lower()), None)
    if mr_key is None:
        print(f"[Task #1] Could not locate 'long_mr' key. Top-level keys: {list(bundle.keys())}")
        return

    spec = spec_dict[mr_key]
    req_feats = spec.get("features") if isinstance(spec, dict) else None
    req_feats = req_feats or bundle.get("required_features")
    model = spec.get("model") or spec.get("pipeline") or spec.get("estimator") if isinstance(spec, dict) else spec
    thr = spec.get("threshold") or spec.get("p85_threshold") or 0.5 if isinstance(spec, dict) else 0.5

    if model is None or not req_feats:
        print(f"[Task #1] Specialist '{mr_key}' structure: {list(spec.keys()) if isinstance(spec, dict) else type(spec)}")
        return

    # Align features from raw parquet + computed features in one concat (no fragmentation)
    extra_needed = [c for c in req_feats if c not in df_feat.columns and c in df_raw.columns]
    merged = pd.concat([df_feat, df_raw[extra_needed].reindex(df_feat.index)], axis=1) if extra_needed else df_feat.copy()

    missing = [c for c in req_feats if c not in merged.columns]
    if len(missing) > 10:
        print(f"[Task #1] Skipping live bundle score: {len(missing)}/{len(req_feats)} features missing from {source_name}.")
        print("          (ES/YM alignment & 1s micro rollups live in separate files; pass --merged-parquet if available.)")
        return

    if missing:
        nan_df = pd.DataFrame(np.nan, index=merged.index, columns=missing)
        merged = pd.concat([merged, nan_df], axis=1)

    merged["tday_str"] = merged["tday"].dt.strftime("%Y-%m-%d")

    base_mask = (merged["in_active_hrs"] == 1) & (merged["vwap_z"] <= -1.25)
    idx_base = np.flatnonzero(base_mask.values)
    X_sub = merged[req_feats].iloc[idx_base]

    try:
        probs = model.predict_proba(X_sub)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_sub)
    except Exception as exc:
        print(f"[Task #1] Model scoring error ({exc}); check feature alignment.")
        return

    prob_series = pd.Series(np.nan, index=merged.index)
    prob_series.iloc[idx_base] = probs

    dev_mask = merged["tday_str"].isin(dev_days)
    lkb_mask = merged["tday_str"].isin(lkb_days)
    dev_scores = prob_series[dev_mask].dropna()
    use_thr = thr if (dev_scores >= thr).sum() >= 30 else float(dev_scores.quantile(0.85))

    fired = prob_series >= use_thr
    rows = []
    for name, m in [
        (f"{mr_key} (ALL fired >= {use_thr:.3f})", fired),
        (f"{mr_key} + VETO bear_stack==1", fired & (merged["bear_stack"] == 0)),
        (f"{mr_key} + BLOCKED (bear_stack==1 only)", fired & (merged["bear_stack"] == 1)),
    ]:
        ev_d = label_events(merged, m & dev_mask, side=1, stop_atr=1.5, target_atr=2.0, horizon=20)
        ev_l = label_events(merged, m & lkb_mask, side=1, stop_atr=1.5, target_atr=2.0, horizon=20)
        ds = summarize_r(ev_d["net_r"].values if not ev_d.empty else np.array([]))
        ls = summarize_r(ev_l["net_r"].values if not ev_l.empty else np.array([]))
        rows.append({
            "Rule": name,
            "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_PF": ds["pf"],
            "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"],
        })
    print(pd.DataFrame(rows).to_string(index=False))


def run_computational_scalp_discovery(
    df_all: pd.DataFrame,
    dev_days: set[str],
    lkb_days: set[str],
) -> None:
    r"""Discover highest-EV scalp conditions computationally on Dev, validate once on Lockbox."""
    print("\n" + "=" * 80)
    print("COMPUTATIONAL SCALP DISCOVERY (0.75 ATR Stop / 0.75 ATR Target, 15m Horizon)")
    print("=" * 80)

    is_dev = df_all["tday_str"].isin(dev_days) & (df_all["in_active_hrs"] == 1)
    is_lkb = df_all["tday_str"].isin(lkb_days) & (df_all["in_active_hrs"] == 1)

    exclude_sub = (
        "open", "high", "low", "close", "tday", "tweek", "sess_",
        "datr_80_", "datr_100_", "eth_", "vwap_up", "vwap_dn",
        "ema9_", "ema20_", "ema40_", "sma54_",
    )
    num_cols = [
        c for c in df_all.columns
        if pd.api.types.is_numeric_dtype(df_all[c])
        and c not in ("vwap", "volume", "in_active_hrs")
        and not any(c.startswith(p) for p in exclude_sub)
    ]

    base_dev_ev_long = label_events(df_all, is_dev, side=1, stop_atr=0.75, target_atr=0.75, horizon=15, cooldown=5)
    base_dev_ev_short = label_events(df_all, is_dev, side=-1, stop_atr=0.75, target_atr=0.75, horizon=15, cooldown=5)

    for side_name, side, ev_dev_base in [
        ("LONG SCALP (0.75/0.75)", 1, base_dev_ev_long),
        ("SHORT SCALP (0.75/0.75)", -1, base_dev_ev_short),
    ]:
        print(f"\n--- Top Computational Single-Feature Edges: {side_name} ---")
        X_ev = df_all[num_cols].iloc[ev_dev_base["bar_pos"].values]
        r_ev = ev_dev_base["net_r"].values

        found = []
        for col in num_cols:
            vals = pd.to_numeric(X_ev[col], errors="coerce").to_numpy(dtype=np.float64)
            valid = np.isfinite(vals)
            if valid.sum() < 500:
                continue
            q10, q90 = np.quantile(vals[valid], [0.10, 0.90])
            if q10 >= q90:
                continue
            for op, thr in [("<=", q10), (">=", q90)]:
                m = valid & ((vals <= thr) if op == "<=" else (vals >= thr))
                if m.sum() < 150 or m.sum() > 0.35 * len(vals):
                    continue
                ev_r = float(r_ev[m].mean())
                if ev_r > 0.015:
                    found.append((col, op, float(thr), int(m.sum()), round(ev_r, 4)))

        found.sort(key=lambda x: x[4], reverse=True)
        if not found:
            print("No single-feature tail cleared +0.015 R on Dev.")
            continue

        rows = []
        for col, op, thr, _, _ in found[:8]:
            col_f = pd.to_numeric(df_all[col], errors="coerce").astype(np.float64)
            cond = (col_f <= thr) if op == "<=" else (col_f >= thr)
            d_ev = label_events(df_all, is_dev & cond, side=side, stop_atr=0.75, target_atr=0.75, horizon=15)
            l_ev = label_events(df_all, is_lkb & cond, side=side, stop_atr=0.75, target_atr=0.75, horizon=15)
            ds = summarize_r(d_ev["net_r"].values if not d_ev.empty else np.array([]))
            ls = summarize_r(l_ev["net_r"].values if not l_ev.empty else np.array([]))
            rows.append({
                "Discovered Rule": f"{col} {op} {thr:.3f}",
                "Dev_N": ds["n"], "Dev_Win%": ds["win_pct"], "Dev_EV_R": ds["ev_r"], "Dev_PF": ds["pf"],
                "Lkb_N": ls["n"], "Lkb_Win%": ls["win_pct"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"],
            })
        print(pd.DataFrame(rows).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Feruza Phase 6 ML & Scalp Discovery")
    parser.add_argument("--data", type=Path, default=Path("data/NQ_1min_features.parquet"), help="Base 1m NQ parquet.")
    parser.add_argument("--merged-parquet", type=Path, default=None, help="Optional merged 137-feature parquet for Task #1.")
    args = parser.parse_args()

    pq_path = args.merged_parquet or args.data
    df_raw = pd.read_parquet(pq_path)
    df_1m = load_nq_1m(pq_path)
    df_feat = build_features(df_1m)

    # Normalize df_raw index to match df_feat
    if isinstance(df_raw.index, pd.DatetimeIndex):
        ts = df_raw.index
    else:
        ts_col = next((c for c in ("bar_end_et", "min_end_et", "timestamp", "datetime", "ts_et") if c in df_raw.columns), None)
        ts = pd.DatetimeIndex(pd.to_datetime(df_raw[ts_col])) if ts_col is not None else None

    if ts is not None:
        ts = ts.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts.tz is None else ts.tz_convert("America/New_York")
        df_raw = df_raw.copy()
        df_raw.index = ts
        df_raw = df_raw[~df_raw.index.isna() & ~df_raw.index.duplicated(keep="last")].sort_index()

    extra_cols = [c for c in df_raw.columns if c not in df_feat.columns and pd.api.types.is_numeric_dtype(df_raw[c])]
    df_all = pd.concat([df_feat, df_raw[extra_cols].reindex(df_feat.index)], axis=1)
    df_all["tday_str"] = df_all["tday"].dt.strftime("%Y-%m-%d")

    days = sorted(df_all["tday_str"].dropna().unique())
    split_idx = int(len(days) * 0.75)
    dev_days, lkb_days = set(days[:split_idx]), set(days[split_idx:])
    print(f"[Split] Dev: {len(dev_days)} days ({days[0]}..{days[split_idx-1]}) | "
          f"Lockbox: {len(lkb_days)} days ({days[split_idx]}..{days[-1]})")

    # --- TASK #1: Live MR Veto ---
    run_task_1_live_mr_veto(df_raw, df_feat, dev_days, lkb_days, pq_path.name)

    # --- TASK #3: Train Specialist #4 (Daily ATR 80% / 100% Reversals) ---
    print("\n" + "=" * 80)
    print("TASK #3: Walk-Forward ML Specialist #4 (Daily ATR 80% & 100% Reversals)")
    print("=" * 80)

    is_active = df_all["in_active_hrs"] == 1
    ml_feats = [
        c for c in df_all.columns
        if pd.api.types.is_numeric_dtype(df_all[c])
        and c not in ("open", "high", "low", "close", "volume", "vwap", "tday", "tweek", "in_active_hrs")
        and not any(c.startswith(p) for p in ("sess_", "datr_80_", "datr_100_", "eth_", "vwap_up", "vwap_dn", "ema9_", "ema20_", "ema40_", "sma54_"))
    ]
    X_ml = df_all[ml_feats].apply(pd.to_numeric, errors="coerce").astype(np.float64).replace([np.inf, -np.inf], np.nan)

    m_datr_long = is_active & (
        ((df_all["low"] <= df_all["datr_100_lo"] + 0.15 * df_all["atr_14"]) & (df_all["close"] > df_all["datr_100_lo"])) |
        ((df_all["low"] <= df_all["datr_80_lo"] + 0.15 * df_all["atr_14"]) & (df_all["close"] > df_all["datr_80_lo"]))
    )
    m_datr_short = is_active & (
        ((df_all["high"] >= df_all["datr_100_hi"] - 0.15 * df_all["atr_14"]) & (df_all["close"] < df_all["datr_100_hi"])) |
        ((df_all["high"] >= df_all["datr_80_hi"] - 0.15 * df_all["atr_14"]) & (df_all["close"] < df_all["datr_80_hi"]))
    )

    ev_dl = label_events(df_all, m_datr_long, side=1, stop_atr=1.0, target_atr=1.5, horizon=20)
    ev_ds = label_events(df_all, m_datr_short, side=-1, stop_atr=1.0, target_atr=1.5, horizon=20)
    walk_forward_ml(ev_dl, X_ml, dev_days, lkb_days, "Specialist #4A: Long Daily ATR 80/100 Lo (1.0/1.5 ATR)")
    walk_forward_ml(ev_ds, X_ml, dev_days, lkb_days, "Specialist #4B: Short Daily ATR 80/100 Hi (1.0/1.5 ATR)")

    # --- COMPUTATIONAL SCALP DISCOVERY ---
    run_computational_scalp_discovery(df_all, dev_days, lkb_days)


if __name__ == "__main__":
    main()