r"""
Short VWAP Mean-Reversion Challenger Research (`short_mr_v2`)
=============================================================

Tests structural + ML-filtered `short_mr_v2` Challengers across all 261 trading
days (230d Dev vs. 31d untouched Lockbox), directly incorporating:
  - Human VETO insight: avoiding "bounce up off 1m EMA 9" (`close < ema9_1m`)
  - Deeper VWAP stretch (`vwap_z >= 1.5 / 1.75 / 2.0` or `high >= vwap_up2`)
  - Band-width (`vwap_std` / `vwap_std_atr`), order-flow flip, and 10-bar cooldown
  - Exit geometry: Fixed `1.5/2.0 (15m/20m/30m)`, `1.5/2.5 (30m)`, and dynamic VWAP target
  - Strict 4-period chronological stability + Ex-Top1-Day + friction/latency stress

Strictly read-only research — modifies NO production bundles or live files.

Usage:
  python research_short_mr_v2_challenger.py
"""

from __future__ import annotations

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from intraday_levels import add_intraday_level_columns
from optimize_mean_reversion import add_mr_features_and_triggers
from pivot_retest_features import add_pivot_retest_features_and_triggers
from research_long_pivot_retest_stress import stats_with_extop1
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features, debounce_mask_by_day

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")


def eval_short_mr(
    df: pd.DataFrame,
    indices: np.ndarray,
    stop_atr: float = 1.5,
    tgt_atr: float = 2.0,
    horizon_bars: int = 20,
    slippage_pts: float = 0.50,
    entry_mode: str = "close",  # 'close' or 'next_open'
    target_mode: str = "fixed",  # 'fixed' or 'vwap_cap' (target VWAP, clamped to [1.0, 2.5] ATR)
) -> pd.DataFrame:
    r"""Conservative bar-by-bar SHORT evaluation with SL priority and 2-tick slippage."""
    n = len(df)
    o = df["open"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    atr = np.maximum(df["atr_14"].to_numpy(dtype=np.float64), 0.25)
    vwap = df["vwap"].to_numpy(dtype=np.float64)
    tday = df["trading_day"].to_numpy()

    rows = []
    for i in indices:
        if i >= n - 2 or not np.isfinite(c[i]) or not np.isfinite(atr[i]):
            continue
        day_i = tday[i]
        if entry_mode == "close":
            entry = c[i]
            start_step = 1
        else:
            if tday[i + 1] != day_i:
                continue
            entry = o[i + 1]
            start_step = 1

        stop_dist = max(stop_atr * atr[i], 0.25)
        if target_mode == "vwap_cap" and np.isfinite(vwap[i]) and entry > vwap[i]:
            tgt_dist = float(np.clip(entry - vwap[i], 1.0 * atr[i], 2.5 * atr[i]))
        else:
            tgt_dist = max(tgt_atr * atr[i], 0.25)

        stop_px = entry + stop_dist
        tgt_px = entry - tgt_dist
        friction_r = slippage_pts / stop_dist
        reward_r = tgt_dist / stop_dist

        net_r = np.nan
        last_j = i
        for step in range(start_step, horizon_bars + start_step):
            j = i + step
            if j >= n or tday[j] != day_i:
                break
            last_j = j
            sl_hit = h[j] >= stop_px
            tp_hit = l[j] <= tgt_px
            if sl_hit:
                net_r = -1.0 - friction_r
                break
            if tp_hit:
                net_r = reward_r - friction_r
                break

        if not np.isfinite(net_r) and last_j > i:
            net_r = ((entry - c[last_j]) / stop_dist) - friction_r

        if np.isfinite(net_r):
            rows.append({
                "idx": int(i),
                "trading_day": day_i,
                "net_r": float(net_r),
                "atr_r": float(net_r * stop_atr),
            })
    return pd.DataFrame(rows)


def main() -> None:
    print("[0/5] Loading 261-day dataset & engineering features...")
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df, _ = add_mr_features_and_triggers(df)
    df = add_intraday_level_columns(df)
    df = add_pivot_retest_features_and_triggers(df)

    bundle = joblib.load(DATA_DIR / "copilot_live_bundle.joblib")
    reg_cfg = bundle["regime"]
    reg_probs = reg_cfg["model"].predict_proba(df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan))
    df["prob_chop"] = reg_probs[:, 0]
    df["prob_trend_up"] = reg_probs[:, 1]
    df["prob_trend_down"] = reg_probs[:, 2]

    in_sess = (df["mod"] >= 6 * 60) & (df["mod"] <= 15 * 60 + 45)
    udays = sorted(df["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])
    d_sorted = sorted(dev_days)
    q1 = set(d_sorted[:77])
    q2 = set(d_sorted[77:154])
    q3 = set(d_sorted[154:])

    # Base red rejection candle
    red_rej = (df["close"] < df["open"]) & (df["close_pos_in_bar"] <= 0.45)
    lost_1m9 = df["close"] < df["ema9_1m"]
    lost_2m9 = df["close"] < df["ema9_2m"]
    neg_15s = df["nq_b_dlt_ratio_15s"] < 0.0
    wick_hi = df["upper_wick_ratio"] >= 0.25

    # =========================================================================
    # TEST 1: Pure Structural Trigger Grid (1.5/2.0 ATR, 20m, cd=10)
    # =========================================================================
    print("\n" + "=" * 112)
    print("[1/5] STRUCTURAL FAILED-POP GRID (Pure Rules, 1.5/2.0 ATR, 20m, cd=10, 0.50p slip)")
    print("=" * 112)
    configs = [
        ("S1: z>=1.0, P(Up)<0.75 (baseline cd=10)", ((df["vwap_z"] >= 1.0) | (df["high"] >= df["vwap_up1"])) & red_rej & (df["prob_trend_up"] < 0.75)),
        ("S2: z>=1.0, P(Up)<0.75 + close<1mEMA9", ((df["vwap_z"] >= 1.0) | (df["high"] >= df["vwap_up1"])) & red_rej & lost_1m9 & (df["prob_trend_up"] < 0.75)),
        ("S3: z>=1.5, P(Up)<0.75", (df["vwap_z"] >= 1.5) & red_rej & (df["prob_trend_up"] < 0.75)),
        ("S4: z>=1.5, P(Up)<0.75 + close<1mEMA9", (df["vwap_z"] >= 1.5) & red_rej & lost_1m9 & (df["prob_trend_up"] < 0.75)),
        ("S5: z>=1.5, P(Up)<0.65 + close<1mEMA9", (df["vwap_z"] >= 1.5) & red_rej & lost_1m9 & (df["prob_trend_up"] < 0.65)),
        ("S6: z>=1.5, P(Up)<0.55 + close<1mEMA9", (df["vwap_z"] >= 1.5) & red_rej & lost_1m9 & (df["prob_trend_up"] < 0.55)),
        ("S7: z>=1.5, P(Up)<0.65 + close<1m9 & 2m9", (df["vwap_z"] >= 1.5) & red_rej & lost_1m9 & lost_2m9 & (df["prob_trend_up"] < 0.65)),
        ("S8: z>=1.75, P(Up)<0.75", (df["vwap_z"] >= 1.75) & red_rej & (df["prob_trend_up"] < 0.75)),
        ("S9: z>=1.75, P(Up)<0.65", (df["vwap_z"] >= 1.75) & red_rej & (df["prob_trend_up"] < 0.65)),
        ("S10: z>=1.75, P(Up)<0.75 + close<1mEMA9", (df["vwap_z"] >= 1.75) & red_rej & lost_1m9 & (df["prob_trend_up"] < 0.75)),
        ("S11: z>=1.75, P(Up)<0.65 + close<1mEMA9", (df["vwap_z"] >= 1.75) & red_rej & lost_1m9 & (df["prob_trend_up"] < 0.65)),
        ("S12: z>=2.0 | hi>=up2, P(Up)<0.75", ((df["vwap_z"] >= 2.0) | (df["high"] >= df["vwap_up2"])) & red_rej & (df["prob_trend_up"] < 0.75)),
        ("S13: z>=2.0 | hi>=up2, P(Up)<0.65", ((df["vwap_z"] >= 2.0) | (df["high"] >= df["vwap_up2"])) & red_rej & (df["prob_trend_up"] < 0.65)),
        ("S14: z>=2.0, P(Up)<0.75", (df["vwap_z"] >= 2.0) & red_rej & (df["prob_trend_up"] < 0.75)),
        ("S15: z>=2.0, P(Up)<0.65", (df["vwap_z"] >= 2.0) & red_rej & (df["prob_trend_up"] < 0.65)),
        ("S16: z>=2.0, P(Up)<0.65 + close<1mEMA9", (df["vwap_z"] >= 2.0) & red_rej & lost_1m9 & (df["prob_trend_up"] < 0.65)),
        ("S17: z>=2.0 | hi>=up2, P(Up)<0.65 + close<1m9", ((df["vwap_z"] >= 2.0) | (df["high"] >= df["vwap_up2"])) & red_rej & lost_1m9 & (df["prob_trend_up"] < 0.65)),
        ("S18: z>=2.0 | hi>=up2, P(Up)<0.75 + neg15s", ((df["vwap_z"] >= 2.0) | (df["high"] >= df["vwap_up2"])) & red_rej & neg_15s & (df["prob_trend_up"] < 0.75)),
        ("S19: z>=2.0 | hi>=up2, P(Up)<0.75 + wick>=25%", ((df["vwap_z"] >= 2.0) | (df["high"] >= df["vwap_up2"])) & red_rej & wick_hi & (df["prob_trend_up"] < 0.75)),
        ("S20: z>=1.75, P(Up)<0.65 + vwap_std<100", (df["vwap_z"] >= 1.75) & red_rej & (df["prob_trend_up"] < 0.65) & (df["vwap_std"] < 100.0)),
        ("S21: z>=2.0 | hi>=up2, P(Up)<0.75 + atr>=8", ((df["vwap_z"] >= 2.0) | (df["high"] >= df["vwap_up2"])) & red_rej & (df["prob_trend_up"] < 0.75) & (df["atr_14"] >= 8.0)),
    ]

    r1 = []
    saved_res: dict[str, tuple[pd.Series, pd.DataFrame]] = {}
    for name, mask in configs:
        deb = debounce_mask_by_day(mask.fillna(False), df["trading_day"], 10)
        idxs = np.flatnonzero((in_sess & deb).to_numpy())
        res = eval_short_mr(df, idxs, stop_atr=1.5, tgt_atr=2.0, horizon_bars=20, slippage_pts=0.50)
        saved_res[name] = (mask, res)
        sd = stats_with_extop1(res[res["trading_day"].isin(dev_days)])
        sl = stats_with_extop1(res[res["trading_day"].isin(lkb_days)])
        r1.append({
            "Rule": name,
            "DevN": sd["n"], "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevEx1": sd["ex1_ev"], "DevPF": sd["pf"], "DevATR": sd["tot_atr"],
            "LkbN": sl["n"], "LkbWR": sl["wr"], "LkbEV": sl["ev_r"], "LkbEx1": sl["ex1_ev"], "LkbPF": sl["pf"], "LkbATR": sl["tot_atr"],
        })
    print(pd.DataFrame(r1).to_string(index=False))

    # =========================================================================
    # TEST 2: 4-Period Chronological Stability on Promising Structural Rules
    # =========================================================================
    print("\n" + "=" * 112)
    print("[2/5] 4-PERIOD CHRONOLOGICAL STABILITY (Early Dev / Mid Dev / Late Dev / Lockbox)")
    print("=" * 112)
    focus_names = [
        "S4: z>=1.5, P(Up)<0.75 + close<1mEMA9",
        "S10: z>=1.75, P(Up)<0.75 + close<1mEMA9",
        "S11: z>=1.75, P(Up)<0.65 + close<1mEMA9",
        "S14: z>=2.0, P(Up)<0.75",
        "S15: z>=2.0, P(Up)<0.65",
        "S16: z>=2.0, P(Up)<0.65 + close<1mEMA9",
    ]
    r2 = []
    for name in focus_names:
        _, res = saved_res[name]
        row = {"Rule": name}
        for plbl, pset in [("Q1_Early", q1), ("Q2_Mid", q2), ("Q3_Late", q3), ("Lockbox", lkb_days)]:
            st = stats_with_extop1(res[res["trading_day"].isin(pset)])
            row[f"{plbl}_N"] = st["n"]
            row[f"{plbl}_EV"] = st["ev_r"]
        r2.append(row)
    print(pd.DataFrame(r2).to_string(index=False))

    # =========================================================================
    # TEST 3: Exit & Target Geometry Sweep on Top 3 Candidates
    # =========================================================================
    print("\n" + "=" * 112)
    print("[3/5] EXIT / TARGET / HORIZON GEOMETRY SWEEP (cd=10, 0.50p slip)")
    print("=" * 112)
    r3 = []
    for name in [
        "S11: z>=1.75, P(Up)<0.65 + close<1mEMA9",
        "S15: z>=2.0, P(Up)<0.65",
        "S16: z>=2.0, P(Up)<0.65 + close<1mEMA9",
    ]:
        mask, _ = saved_res[name]
        deb = debounce_mask_by_day(mask.fillna(False), df["trading_day"], 10)
        idxs = np.flatnonzero((in_sess & deb).to_numpy())
        for gname, sl_a, tp_a, hz, tmode in [
            ("1.5/2.0 (15m)", 1.5, 2.0, 15, "fixed"),
            ("1.5/2.0 (20m)", 1.5, 2.0, 20, "fixed"),
            ("1.5/2.0 (30m)", 1.5, 2.0, 30, "fixed"),
            ("1.5/2.5 (30m)", 1.5, 2.5, 30, "fixed"),
            ("1.5/VWAP_cap (30m)", 1.5, 2.5, 30, "vwap_cap"),
            ("1.75/2.5 (30m)", 1.75, 2.5, 30, "fixed"),
        ]:
            res = eval_short_mr(df, idxs, stop_atr=sl_a, tgt_atr=tp_a, horizon_bars=hz, target_mode=tmode)
            sd = stats_with_extop1(res[res["trading_day"].isin(dev_days)])
            sl = stats_with_extop1(res[res["trading_day"].isin(lkb_days)])
            r3.append({
                "Rule": name[:28], "Geom": gname,
                "DevN": sd["n"], "DevEV": sd["ev_r"], "DevEx1": sd["ex1_ev"], "DevPF": sd["pf"],
                "LkbN": sl["n"], "LkbEV": sl["ev_r"], "LkbEx1": sl["ex1_ev"], "LkbPF": sl["pf"],
            })
    print(pd.DataFrame(r3).to_string(index=False))

    # =========================================================================
    # TEST 4: Purged Expanding-Window ML Filter on Broad `z>=1.5` & `z>=1.75` & `z>=2.0|up2`
    # =========================================================================
    print("\n" + "=" * 112)
    print("[4/5] PURGED 6-FOLD EXPANDING DEV OOF -> LOCKBOX ML FILTERING (Lean 24 Feats, 1.5/2.0 20m)")
    print("=" * 112)
    LEAN_24 = [
        "vwap_std", "vwap_std_atr", "vwap_z", "vwap_z_slope5", "dist_to_vwap_atr",
        "ema9_5m_below_sma54", "in_5m_sma54_chop", "dist_sma54_5m_atr",
        "ema_spread_1m", "ema_spread_2m", "ema_spread_5m", "dist_ema9_1m", "dist_ema9_5m",
        "bar_range_atr", "upper_wick_ratio", "close_pos_in_bar",
        "overlap_ratio_15", "er_10", "atr_14", "atr_rel_30",
        "nq_b_dlt_ratio_15s", "nq_m_delta_ratio_5m", "idx_delta_align_5m", "prob_trend_up",
    ]
    LEAN_24 = [c for c in LEAN_24 if c in df.columns]

    r4 = []
    for name in [
        "S3: z>=1.5, P(Up)<0.75",
        "S4: z>=1.5, P(Up)<0.75 + close<1mEMA9",
        "S8: z>=1.75, P(Up)<0.75",
        "S12: z>=2.0 | hi>=up2, P(Up)<0.75",
    ]:
        _, res = saved_res[name]
        ev = pd.concat([res.reset_index(drop=True), df.loc[res["idx"].to_numpy(), LEAN_24].reset_index(drop=True)], axis=1)
        d_sub = ev[ev["trading_day"].isin(dev_days)].reset_index(drop=True)
        l_sub = ev[ev["trading_day"].isin(lkb_days)].reset_index(drop=True)
        X_d = d_sub[LEAN_24].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X_l = l_sub[LEAN_24].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        y_reg = np.clip(d_sub["net_r"].to_numpy(float), -1.5, 2.0)
        y_cls = (d_sub["net_r"].to_numpy(float) > 0.0).astype(int)

        ud = sorted(d_sub["trading_day"].unique())
        bounds = np.linspace(0, len(ud), 8, dtype=int)

        for mname, task, fn in [
            ("Ridge_A500", "reg", lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()), ("reg", Ridge(alpha=500.0))])),
            ("LogReg_C0.01", "clf", lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=500, class_weight="balanced"))])),
        ]:
            oof = np.full(len(d_sub), np.nan)
            for f in range(1, 7):
                tr_m = d_sub["trading_day"].isin(set(ud[:max(1, bounds[f] - 1)])).to_numpy()
                va_m = d_sub["trading_day"].isin(set(ud[bounds[f]:bounds[f + 1]])).to_numpy()
                if tr_m.sum() < 60 or va_m.sum() == 0 or len(np.unique(y_cls[tr_m])) < 2:
                    continue
                p = fn()
                if task == "clf":
                    p.fit(X_d.loc[tr_m], y_cls[tr_m])
                    oof[va_m] = p.predict_proba(X_d.loc[va_m])[:, 1]
                else:
                    p.fit(X_d.loc[tr_m], y_reg[tr_m])
                    oof[va_m] = p.predict(X_d.loc[va_m])
            v = np.isfinite(oof)
            if v.sum() < 30:
                continue
            fp = fn()
            if task == "clf":
                fp.fit(X_d, y_cls)
                p_l = fp.predict_proba(X_l)[:, 1]
            else:
                fp.fit(X_d, y_reg)
                p_l = fp.predict(X_l)

            for qlbl, q in [("p50", 0.50), ("p75", 0.75), ("p80", 0.80)]:
                thr = float(np.nanquantile(oof[v], q))
                sd = stats_with_extop1(d_sub[v & (oof >= thr)])
                sl = stats_with_extop1(l_sub[p_l >= thr])
                r4.append({
                    "Base": name[:28], "Model": mname, "Tier": qlbl,
                    "DevN": sd["n"], "DevEV": sd["ev_r"], "DevEx1": sd["ex1_ev"], "DevPF": sd["pf"],
                    "LkbN": sl["n"], "LkbEV": sl["ev_r"], "LkbEx1": sl["ex1_ev"], "LkbPF": sl["pf"],
                })
    print(pd.DataFrame(r4).to_string(index=False))

    # =========================================================================
    # TEST 5: Friction & Execution Latency Stress on Best Structural Candidate
    # =========================================================================
    print("\n" + "=" * 112)
    print("[5/5] EXECUTION FRICTION & LATENCY STRESS (S11, S15, S16, 1.5/2.0 ATR, 20m)")
    print("=" * 112)
    r5 = []
    for name in [
        "S11: z>=1.75, P(Up)<0.65 + close<1mEMA9",
        "S15: z>=2.0, P(Up)<0.65",
        "S16: z>=2.0, P(Up)<0.65 + close<1mEMA9",
    ]:
        mask, _ = saved_res[name]
        deb = debounce_mask_by_day(mask.fillna(False), df["trading_day"], 10)
        idxs = np.flatnonzero((in_sess & deb).to_numpy())
        for emode, slip in [("close", 0.50), ("close", 1.00), ("close", 1.50), ("next_open", 0.50), ("next_open", 1.00)]:
            res = eval_short_mr(df, idxs, stop_atr=1.5, tgt_atr=2.0, horizon_bars=20, slippage_pts=slip, entry_mode=emode)
            sd = stats_with_extop1(res[res["trading_day"].isin(dev_days)])
            sl = stats_with_extop1(res[res["trading_day"].isin(lkb_days)])
            r5.append({
                "Rule": name[:28], "Entry": emode, "Slip": slip,
                "DevN": sd["n"], "DevEV": sd["ev_r"], "DevEx1": sd["ex1_ev"], "DevPF": sd["pf"],
                "LkbN": sl["n"], "LkbEV": sl["ev_r"], "LkbEx1": sl["ex1_ev"], "LkbPF": sl["pf"],
            })
    print(pd.DataFrame(r5).to_string(index=False))


if __name__ == "__main__":
    main()
