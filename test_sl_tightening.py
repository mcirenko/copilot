r"""
Feruza Stop-Loss Tightening & Early Invalidation Study (Dev vs. Lockbox)
========================================================================
Part 1: 1s specialist (short_ema9_pb_1s) — compares precomputed 0.75 vs 1.0 ATR
        stops in task2_1s_transition_ema9.csv in BOTH R and ATR terms.
Part 2: 1m specialists (short_fb_stop1.0, long_mr_stop1.5, short_mr_stop1.5) —
        measures Winner MAE noise floor, sweeps fixed SL distances, and tests
        early time-stop invalidation (cut if underwater after 3m / 5m / 8m).

Usage:
  python test_sl_tightening.py
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from research_task1_live_mr_veto import build_full_3index_matrix

DATA_DIR = Path("data")
BUNDLE_PATH = DATA_DIR / "copilot_live_bundle.joblib"
EVENTS_1S_PATH = DATA_DIR / "task2_1s_transition_ema9.csv"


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


def get_model_feats_thr(spec: dict):
    model = spec.get("model") or spec.get("clf") or spec.get("booster")
    feats = spec.get("features") or spec.get("feature_cols") or spec.get("cols")
    if feats is None and model is not None and hasattr(model, "feature_name_"):
        feats = list(model.feature_name_)
    elif feats is None and model is not None and hasattr(model, "feature_name"):
        feats = list(model.feature_name())
    thr75 = spec.get("thr_alert", spec.get("thr_p75"))
    if thr75 is None and "oof_scores" in spec:
        arr = np.asarray(spec["oof_scores"], dtype=float)
        thr75 = float(np.percentile(arr[np.isfinite(arr)], 75))
    return model, feats, float(thr75)


def predict_model(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)


def to_naive_et_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    dt = pd.to_datetime(idx)
    if dt.tz is not None:
        dt = dt.tz_convert("America/New_York").tz_localize(None)
    return dt.floor("min")


def fmt_stats(label: str, r_arr: np.ndarray, sl_atr: float) -> str:
    r = r_arr[np.isfinite(r_arr)]
    n = len(r)
    if n == 0:
        return f"  {label:<38} | n=   0"
    wr = (r > 0).mean() * 100.0
    ev_r = r.mean()
    ev_atr = ev_r * sl_atr
    tot_atr = r.sum() * sl_atr
    losses = r[r < 0]
    avg_loss_atr = (losses.mean() * sl_atr) if len(losses) else 0.0
    return (
        f"  {label:<38} | n={n:4d} | WR={wr:5.1f}% | "
        f"EV(R)={ev_r:+7.4f} | EV(ATR)={ev_atr:+7.4f} | "
        f"AvgLoss={avg_loss_atr:+6.2f}ATR | TotATR={tot_atr:+7.1f}"
    )


def run_part1_1s(bundle: dict) -> None:
    print("\n" + "=" * 112)
    print("PART 1: 1-SECOND SPECIALIST (short_ema9_pb_1s — 0.75 ATR vs 1.0 ATR Stop)")
    print("=" * 112)

    ev = pd.read_csv(EVENTS_1S_PATH)
    spec = find_1s_spec(bundle)
    model, feats, thr75 = get_model_feats_thr(spec)
    ev["score"] = predict_model(model, ev.reindex(columns=feats))
    al = ev[ev["score"] >= thr75].copy()
    dev, lb, n_dev, n_lb = split_dev_lockbox(al, day_col="tday")
    print(f"Alerts >= p75 ({thr75:.4f}): {len(al)} | Dev: {n_dev}d | Lockbox: {n_lb}d")

    configs = [
        ("0.75/0.75", 0.75),
        ("0.75/1.0", 0.75),
        ("1.0/1.0", 1.00),
        ("1.0/1.5", 1.00),
    ]
    for name, part in (("DEV", dev), ("LOCKBOX", lb)):
        print(f"\n  [{name}]")
        for col, sl in configs:
            if col in part.columns:
                print(fmt_stats(f"SL/TP = {col} ATR", part[col].to_numpy(dtype=float), sl))


def eval_1m_policy(
    df: pd.DataFrame,
    indices: np.ndarray,
    side: str,
    sl_atr: float,
    tp_atr: float,
    horizon: int = 20,
    early_cut_bar: int | None = None,
    early_cut_thresh_atr: float = 0.0,
    cost_pts: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Returns (net_r, hit_tp_bool, mae_atr) for each signal index."""
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    atr = df["atr_14"].to_numpy(dtype=float)
    tdays = df["trading_day"].astype(str).to_numpy()
    n = len(df)
    is_long = side == "LONG"

    out_r = np.full(len(indices), np.nan, dtype=float)
    out_tp = np.zeros(len(indices), dtype=bool)
    out_mae = np.full(len(indices), np.nan, dtype=float)

    for k, i in enumerate(indices):
        a = atr[i]
        if not np.isfinite(a) or a <= 0 or i >= n - 1:
            continue
        ent = close[i]
        risk = sl_atr * a
        sl = ent - risk if is_long else ent + risk
        tp = ent + tp_atr * a if is_long else ent - tp_atr * a
        end = min(n - 1, i + horizon)

        exit_px = None
        last_j = i
        max_adv = 0.0

        for step, j in enumerate(range(i + 1, end + 1), start=1):
            if tdays[j] != tdays[i]:
                break
            last_j = j
            adv = (ent - low[j]) / a if is_long else (high[j] - ent) / a
            if adv > max_adv:
                max_adv = adv

            if is_long:
                if low[j] <= sl:
                    exit_px = sl
                    break
                if high[j] >= tp:
                    exit_px = tp
                    out_tp[k] = True
                    break
            else:
                if high[j] >= sl:
                    exit_px = sl
                    break
                if low[j] <= tp:
                    exit_px = tp
                    out_tp[k] = True
                    break

            # Optional early time-stop invalidation on bar close
            if early_cut_bar is not None and step == early_cut_bar:
                unr_atr = ((close[j] - ent) if is_long else (ent - close[j])) / a
                if unr_atr <= early_cut_thresh_atr:
                    exit_px = close[j]
                    break

        if last_j == i:
            continue
        if exit_px is None:
            exit_px = close[last_j]

        pnl_pts = (exit_px - ent) if is_long else (ent - exit_px)
        out_r[k] = (pnl_pts - cost_pts) / risk
        out_mae[k] = max_adv

    return out_r, out_tp, out_mae


def run_part2_1m(bundle: dict) -> None:
    print("\n" + "=" * 112)
    print("PART 2: 1-MINUTE SPECIALISTS (Winner MAE Noise Floor, Fixed SL Sweep, & Early Time-Stop)")
    print("=" * 112)

    df = build_full_3index_matrix(DATA_DIR)
    naive_et = to_naive_et_index(df.index)
    if "trading_day" not in df.columns:
        df["trading_day"] = naive_et.strftime("%Y-%m-%d")
    hhmm = naive_et.hour * 100 + naive_et.minute
    in_win = (hhmm >= 600) & (hhmm < 1600)

    specs = bundle.get("specialists", {})
    jobs = [
        ("short_fb_stop1.0", "SHORT", 1.0, 2.0, (df["bars_in_bear_stack"] == 1) & in_win),
        ("long_mr_stop1.5", "LONG", 1.5, 2.0, (df["vwap_z"] <= -0.75) & in_win),
        ("short_mr_stop1.5", "SHORT", 1.5, 2.0, (df["vwap_z"] >= 0.75) & in_win),
    ]

    for key, side, base_sl, tp_atr, trig_mask in jobs:
        if key not in specs:
            continue
        spec = specs[key]
        model, feats, thr75 = get_model_feats_thr(spec)

        # Apply existing bear_1m2m veto on long_mr_stop1.5
        if key == "long_mr_stop1.5" and {"ema_spread_1m", "ema_spread_2m"}.issubset(df.columns):
            trig_mask = trig_mask & ~((df["ema_spread_1m"] < 0) & (df["ema_spread_2m"] < 0))

        cand_pos = np.flatnonzero(trig_mask.to_numpy())
        X = df.iloc[cand_pos].reindex(columns=feats)
        scores = predict_model(model, X)
        al_pos = cand_pos[scores >= thr75]

        al_df = pd.DataFrame({"pos": al_pos, "trading_day": df["trading_day"].iloc[al_pos].to_numpy()})
        dev_df, lb_df, n_dev, n_lb = split_dev_lockbox(al_df, "trading_day")

        print(f"\n--- {key} (Base SL={base_sl}, TP={tp_atr} ATR | Dev: {n_dev}d, LB: {n_lb}d) ---")

        # 1. Winner MAE noise floor on DEV (how far winners breathe against you)
        _, tp_dev, mae_dev = eval_1m_policy(df, dev_df["pos"].to_numpy(), side, base_sl, tp_atr)
        win_mae = mae_dev[tp_dev & np.isfinite(mae_dev)]
        if len(win_mae):
            p50, p75, p90 = np.percentile(win_mae, [50, 75, 90])
            print(f"  [DEV Winner MAE Noise Floor]  p50={p50:.2f} ATR | p75={p75:.2f} ATR | p90={p90:.2f} ATR")

        # 2. Fixed SL sweep + Early Time-Stop on DEV and LOCKBOX
        sl_grid = [0.50, 0.75, 1.00, 1.25, 1.50] if base_sl >= 1.5 else [0.50, 0.75, 1.00, 1.25]
        for split_name, sdf in (("DEV", dev_df), ("LOCKBOX", lb_df)):
            pos = sdf["pos"].to_numpy()
            print(f"\n  [{split_name}]")
            for sl in sl_grid:
                tag = f"Fixed SL={sl:.2f} / TP={tp_atr:.1f}" + (" (BASE)" if abs(sl - base_sl) < 1e-6 else "")
                r_arr, _, _ = eval_1m_policy(df, pos, side, sl, tp_atr)
                print(fmt_stats(tag, r_arr, sl))

            # Early time-stop tests (keep base SL, cut if underwater at bar 3, 5, or 8)
            for cut_bar, thresh in ((3, -0.25), (5, 0.0), (8, 0.0)):
                tag = f"Base SL + Cut@{cut_bar}m if <= {thresh:+.2f}ATR"
                r_arr, _, _ = eval_1m_policy(
                    df, pos, side, base_sl, tp_atr, early_cut_bar=cut_bar, early_cut_thresh_atr=thresh
                )
                print(fmt_stats(tag, r_arr, base_sl))


def main() -> None:
    bundle = joblib.load(BUNDLE_PATH)
    run_part1_1s(bundle)
    run_part2_1m(bundle)


if __name__ == "__main__":
    main()