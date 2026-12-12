r"""
Feruza Offline Hypothesis Tester v3 (Dev vs. Lockbox — Anti-Overfit Check)
==========================================================================
Uses your exact `build_full_3index_matrix()` from `research_task1_live_mr_veto.py`
and `data/task2_1s_transition_ema9.csv` (outcome col: '1.0/1.5').

Usage:
  python test_feedback_hypotheses.py
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from research_task1_live_mr_veto import build_full_3index_matrix

DATA_DIR = Path("data")
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
REGIME_PATH = DATA_DIR / "regime_model_v2.joblib"
EVENTS_1S_PATH = DATA_DIR / "task2_1s_transition_ema9.csv"


def summarize(df: pd.DataFrame, r_col: str, label: str) -> str:
    n = len(df)
    if n == 0:
        return f"  {label:<46} | n=   0 | WR=  n/a | EV=    n/a | TotR=    n/a"
    r = df[r_col].astype(float)
    return (
        f"  {label:<46} | n={n:4d} | WR={(r > 0).mean()*100:5.1f}% | "
        f"EV={r.mean():+7.4f}R | TotR={r.sum():+7.2f}R"
    )


def split_dev_lockbox(df: pd.DataFrame, day_col: str, lockbox_days: int = 30):
    days = sorted(df[day_col].dropna().astype(str).unique())
    cut = max(1, int(len(days) * 0.75)) if len(days) <= lockbox_days else len(days) - lockbox_days
    dev_days, lb_days = set(days[:cut]), set(days[cut:])
    return (
        df[df[day_col].astype(str).isin(dev_days)],
        df[df[day_col].astype(str).isin(lb_days)],
        len(dev_days),
        len(lb_days),
    )


def compute_tb_net_r(
    df: pd.DataFrame,
    side: str,
    stop_atr: float = 1.5,
    tgt_atr: float = 2.0,
    horizon: int = 20,
    cost_pts: float = 0.5,
) -> np.ndarray:
    r"""Triple-barrier Net R (conservative SL tie-break, bounded to same trading day)."""
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atr = df["atr_14"].to_numpy(dtype=float)
    tdays = df["trading_day"].astype(str).to_numpy()
    n = len(df)
    out = np.full(n, np.nan, dtype=float)
    is_long = side.upper() == "LONG"

    for i in range(n - 1):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        ent = close[i]
        risk = stop_atr * a
        sl = ent - risk if is_long else ent + risk
        tp = ent + tgt_atr * a if is_long else ent - tgt_atr * a
        end = min(n - 1, i + horizon)
        exit_px = close[i]
        last_valid = i

        for j in range(i + 1, end + 1):
            if tdays[j] != tdays[i]:
                break
            last_valid = j
            if is_long:
                if low[j] <= sl:
                    exit_px = sl
                    break
                if high[j] >= tp:
                    exit_px = tp
                    break
            else:
                if high[j] >= sl:
                    exit_px = sl
                    break
                if low[j] <= tp:
                    exit_px = tp
                    break
        else:
            exit_px = close[last_valid]

        if last_valid == i:
            continue
        if exit_px == close[i] and last_valid > i:
            exit_px = close[last_valid]

        pnl_pts = (exit_px - ent) if is_long else (ent - exit_px)
        out[i] = (pnl_pts - cost_pts) / risk
    return out


def predict_model(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def get_spec_model_and_feats(spec: dict):
    model = spec.get("model") or spec.get("clf") or spec.get("booster")
    feats = spec.get("features") or spec.get("feature_cols") or spec.get("cols")
    if feats is None and model is not None and hasattr(model, "feature_name_"):
        feats = list(model.feature_name_)
    elif feats is None and model is not None and hasattr(model, "feature_name"):
        feats = list(model.feature_name())
    return model, feats


def get_thresholds(spec: dict) -> tuple[float, float]:
    thr75 = spec.get("thr_alert", spec.get("thr_p75"))
    thr85 = spec.get("thr_a_plus", spec.get("thr_p85"))
    if (thr75 is None or thr85 is None) and "oof_scores" in spec:
        arr = np.asarray(spec["oof_scores"], dtype=float)
        arr = arr[np.isfinite(arr)]
        if thr75 is None:
            thr75 = float(np.percentile(arr, 75))
        if thr85 is None:
            thr85 = float(np.percentile(arr, 85))
    return float(thr75), float(thr85)


def ensure_regime_probs(df: pd.DataFrame) -> pd.DataFrame:
    if "prob_trend_up" in df.columns:
        return df
    if not REGIME_PATH.exists():
        return df
    reg_obj = joblib.load(REGIME_PATH)
    reg_m = reg_obj["model"] if isinstance(reg_obj, dict) and "model" in reg_obj else reg_obj
    reg_f = reg_obj.get("features") if isinstance(reg_obj, dict) else None
    if reg_f is None and hasattr(reg_m, "feature_name_"):
        reg_f = list(reg_m.feature_name_)
    if reg_f and set(reg_f).issubset(df.columns):
        probs = reg_m.predict_proba(df[reg_f])
        if probs.shape[1] == 3:
            df["prob_chop"] = probs[:, 0]
            df["prob_trend_up"] = probs[:, 1]
            df["prob_trend_down"] = probs[:, 2]
    return df


def to_naive_et_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    dt = pd.to_datetime(idx)
    if dt.tz is not None:
        dt = dt.tz_convert("America/New_York").tz_localize(None)
    return dt.floor("min")


def run_part1_1m(bundle: dict, df_1m: pd.DataFrame) -> None:
    print("\n" + "=" * 96)
    print("PART 1: 1-MINUTE MEAN-REVERSION SPECIALISTS (1.5 ATR SL / 2.0 ATR TP / 20m)")
    print("=" * 96)

    df = ensure_regime_probs(df_1m.copy())
    if "trading_day" not in df.columns:
        df["trading_day"] = to_naive_et_index(df.index).strftime("%Y-%m-%d")

    naive_et = to_naive_et_index(df.index)
    hhmm = naive_et.hour * 100 + naive_et.minute
    in_win = (hhmm >= 600) & (hhmm < 1600)

    specs = bundle.get("specialists", {})
    for key, side in (("short_mr_stop1.5", "SHORT"), ("long_mr_stop1.5", "LONG")):
        if key not in specs:
            print(f"[SKIP] {key} not in bundle['specialists']")
            continue
        spec = specs[key]
        model, feats = get_spec_model_and_feats(spec)
        if model is None or not feats:
            print(f"[SKIP] {key}: could not extract model/features.")
            continue

        missing = [c for c in feats if c not in df.columns]
        if missing:
            print(f"[INFO] {key}: {len(missing)}/{len(feats)} features missing (e.g. {missing[:5]}) — filling NaN.")

        trig = (df["vwap_z"] >= 0.75) if side == "SHORT" else (df["vwap_z"] <= -0.75)
        trig = trig & in_win

        net_r = compute_tb_net_r(df, side=side, stop_atr=1.5, tgt_atr=2.0, horizon=20)
        sub = df[trig].copy()
        sub["net_r"] = net_r[trig.to_numpy()]
        sub = sub[sub["net_r"].notna()].copy()

        sub["score"] = predict_model(model, sub.reindex(columns=feats))
        thr75, thr85 = get_thresholds(spec)
        dev, lb, n_dev, n_lb = split_dev_lockbox(sub, "trading_day")

        print(f"\n--- {key} (Dev: {n_dev}d | Lockbox: {n_lb}d | p75={thr75:.4f}, p85={thr85:.4f}) ---")
        if key == "short_mr_stop1.5":
            for name, part in (("DEV", dev), ("LOCKBOX", lb)):
                print(f"\n  [{name}]")
                b75 = part[part["score"] >= thr75]
                b85 = part[part["score"] >= thr85]
                print(summarize(b75, "net_r", "Baseline >= p75"))
                print(summarize(b85, "net_r", "Baseline >= p85 (A+)"))
                if "prob_trend_up" in part.columns:
                    for cap in (0.80, 0.75, 0.70, 0.65):
                        print(summarize(b75[b75["prob_trend_up"] < cap], "net_r", f">= p75 & prob_trend_up < {cap:.2f}"))
                    for cap in (0.75, 0.70):
                        print(summarize(b85[b85["prob_trend_up"] < cap], "net_r", f">= p85 & prob_trend_up < {cap:.2f}"))
        else:
            for name, part in (("DEV", dev), ("LOCKBOX", lb)):
                print(f"\n  [{name}]")
                b75 = part[part["score"] >= thr75]
                b85 = part[part["score"] >= thr85]
                print(summarize(b75, "net_r", "All >= p75"))
                print(summarize(b85, "net_r", "A+ Only (>= p85)"))
                if {"ema_spread_1m", "ema_spread_2m"}.issubset(part.columns):
                    nb = b75[~((b75["ema_spread_1m"] < 0) & (b75["ema_spread_2m"] < 0))]
                    print(summarize(nb, "net_r", ">= p75 w/ bear_1m2m veto"))
                    print(summarize(nb[nb["score"] >= thr85], "net_r", ">= p85 w/ bear_1m2m veto"))

def find_1s_spec(obj):
    if isinstance(obj, dict):
        if "short_ema9_pb_1s" in obj and isinstance(obj["short_ema9_pb_1s"], dict):
            return obj["short_ema9_pb_1s"]
        for k, v in obj.items():
            if "1s" in str(k).lower() and isinstance(v, dict) and any(
                m in v for m in ("model", "clf", "booster", "thr_alert", "thr_p75")
            ):
                return v
            found = find_1s_spec(v)
            if found is not None:
                return found
    return None


def run_part2_1s(bundle: dict, df_1m: pd.DataFrame) -> None:
    print("\n" + "=" * 96)
    print("PART 2: 1-SECOND SPECIALIST (short_ema9_pb_1s — task2_1s_transition_ema9.csv, '1.0/1.5')")
    print("=" * 96)

    ev = pd.read_csv(EVENTS_1S_PATH)
    r_col = "1.0/1.5"
    ev["bear_stack"] = (ev["is_transition_bear"] == 0).astype(float)

    # Reconstruct exact 1-minute ET bar timestamp from tday + 09:30 + min_from_open
    base_open = pd.to_datetime(ev["tday"].astype(str) + " 09:30:00")
    ev["_bar_min"] = (base_open + pd.to_timedelta(ev["min_from_open"].astype(float), unit="m")).dt.floor("min")

    # Join strictly prior closed 1m bar's ema9_slope3_1m & ema9_slope3_2m (zero lookahead)
    slope_cols = [c for c in ("ema9_slope3_1m", "ema9_slope3_2m") if c in df_1m.columns]
    if slope_cols:
        s1m = df_1m[slope_cols].shift(1).copy()
        s1m["_bar_min"] = to_naive_et_index(s1m.index)
        s1m = s1m.drop_duplicates(subset=["_bar_min"]).set_index("_bar_min")
        ev = ev.merge(s1m, left_on="_bar_min", right_index=True, how="left")
        print(f"Joined prior-bar 1m slopes ({slope_cols}) -> matched {ev[slope_cols[0]].notna().sum()}/{len(ev)} rows.")

    spec_1s = find_1s_spec(bundle)
    if spec_1s is None:
        print(f"[SKIP] Could not find 1s specialist in bundle. Top-level keys: {list(bundle.keys())}")
        if "specialists" in bundle:
            print(f"       bundle['specialists'] keys: {list(bundle['specialists'].keys())}")
        return
    model, feats = get_spec_model_and_feats(spec_1s)
    thr75, thr85 = get_thresholds(spec_1s)
    ev["score"] = predict_model(model, ev.reindex(columns=feats))

    ev_al = ev[(ev["score"] >= thr75) & ev[r_col].notna()].copy()
    dev, lb, n_dev, n_lb = split_dev_lockbox(ev_al, day_col="tday")
    print(f"Alerts >= p75 ({thr75:.4f}): {len(ev_al)} | A+ >= p85 ({thr85:.4f}) | Dev: {n_dev}d | Lockbox: {n_lb}d")

    for name, part in (("DEV", dev), ("LOCKBOX", lb)):
        print(f"\n  [{name}]")
        print(summarize(part, r_col, "Baseline (all >= p75 alerts)"))
        print(summarize(part[part["score"] >= thr85], r_col, "A+ Only (>= p85)"))

        if {"ema9_slope3_1m", "ema9_slope3_2m"}.issubset(part.columns):
            m_both = (part["ema9_slope3_1m"] > 0) & (part["ema9_slope3_2m"] > 0)
            m_1m = part["ema9_slope3_1m"] > 0
            print(summarize(part[~m_both], r_col, "Veto: slope3_1m > 0 & slope3_2m > 0"))
            print(summarize(part[m_both], r_col, "  (Removed: both 1m & 2m slopes > 0)"))
            print(summarize(part[~m_1m], r_col, "Veto: slope3_1m > 0"))

        m_es = (part["bear_stack"] == 1) & (part["vwap_z"] < -0.50) & (part["es_m_delta_ratio_5m"] > 0.05)
        print(summarize(part[~m_es], r_col, "Veto: bear_stack & vwap_z<-.5 & es_dlt>.05"))
        print(summarize(part[m_es], r_col, "  (Removed: mature bear + ES pos delta)"))


def main() -> None:
    print("Building 3-index 1m feature matrix via research_task1_live_mr_veto...")
    df_1m = build_full_3index_matrix(DATA_DIR)
    bundle = joblib.load(BUNDLE_PATH)
    """run_part1_1m(bundle, df_1m)"""
    run_part2_1s(bundle, df_1m)


if __name__ == "__main__":
    main()