r"""
Robustness Stress-Test: Candidate L1 (`long_pivot_retest_60m`, Trail 2m EMA 9, Ridge)
=====================================================================================

Tries to BREAK `L1` from every angle before deciding whether it earns `SHADOW`
deployment in `copilot_live_bundle.joblib`:

  1. Alpha & Scaler Stability: Ridge alpha in (50, 100, 300, 500, 1000, 2000) x
     {RobustScaler, StandardScaler} at p80 and p85 (Dev OOF vs Lockbox).
  2. Leave-Top-1-Day-Out (`ex-Top1`) & Winner Distribution: Both Dev OOF & Lockbox
     with the single best day removed + p50/p75/p90/max trade R.
  3. Chronological Stability: Early Dev / Mid Dev / Late Dev / Lockbox sub-periods.
  4. Exit & Geometry Perturbation: `trail_col` (ema9_2m / ema20_1m / ema20_2m),
     `min_bars_before_trail` (2 / 3 / 5), `stop_atr` (1.25 / 1.50 / 1.75),
     and regression target clip (2.0 / 3.0 / 5.0).
  5. Friction & Execution Latency Stress: 2-tick (0.50p), 4-tick (1.00p), 6-tick (1.50p)
     slippage + Bar t+1 Open entry + Bar t+1 Close (+1m late) entry.
  6. Lean Feature Set Check: Full 52 features vs. compact 24-feature structural core.

Usage:
  python research_long_pivot_retest_stress.py
"""

from __future__ import annotations

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from intraday_levels import add_intraday_level_columns
from optimize_mean_reversion import add_mr_features_and_triggers
from research_episode_2026_12_18 import dedup_indices
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")


def eval_trail_long(
    df: pd.DataFrame,
    indices: np.ndarray,
    stop_atr: float = 1.5,
    horizon_bars: int = 60,
    trail_col: str = "ema9_2m",
    min_bars_before_trail: int = 3,
    slippage_pts: float = 0.50,
    entry_mode: str = "close",  # 'close' (bar t), 'next_open' (bar t+1 open), 'next_close' (bar t+1 close)
) -> pd.DataFrame:
    r"""Exact conservative bar-by-bar evaluation for LONG trailing-EMA exit."""
    n = len(df)
    o = df["open"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    atr = np.maximum(df["atr_14"].to_numpy(dtype=np.float64), 0.25)
    tday = df["trading_day"].to_numpy()
    trail = df[trail_col].to_numpy(dtype=np.float64)

    rows = []
    for i in indices:
        if i >= n - 2 or not np.isfinite(c[i]) or not np.isfinite(atr[i]):
            continue
        day_i = tday[i]
        if entry_mode == "close":
            entry = c[i]
            start_step = 1
        elif entry_mode == "next_open":
            if tday[i + 1] != day_i:
                continue
            entry = o[i + 1]
            start_step = 1  # bar i+1 itself can hit SL after open
        else:  # next_close (+1 full minute late!)
            if tday[i + 1] != day_i:
                continue
            entry = c[i + 1]
            start_step = 2

        stop_dist = max(stop_atr * atr[i], 0.25)
        friction_r = slippage_pts / stop_dist
        stop_px = entry - stop_dist

        net_r = np.nan
        net_pts = np.nan
        last_j = i
        bars_held = 0

        for step in range(start_step, horizon_bars + start_step):
            j = i + step
            if j >= n or tday[j] != day_i:
                break
            last_j = j
            bars_held = step - start_step + 1

            # Conservative SL priority
            if l[j] <= stop_px:
                net_r = -1.0 - friction_r
                net_pts = -stop_dist - slippage_pts
                break
            if bars_held >= min_bars_before_trail and np.isfinite(trail[j]) and c[j] < trail[j]:
                raw = c[j] - entry
                net_pts = raw - slippage_pts
                net_r = (raw / stop_dist) - friction_r
                break

        if not np.isfinite(net_r) and last_j > i:
            raw = c[last_j] - entry
            net_pts = raw - slippage_pts
            net_r = (raw / stop_dist) - friction_r

        if np.isfinite(net_r):
            rows.append({
                "idx": int(i),
                "trading_day": day_i,
                "net_r": float(net_r),
                "net_pts": float(net_pts),
                "atr_r": float(net_r * stop_atr),
                "bars_held": int(bars_held),
            })
    return pd.DataFrame(rows)


def stats_with_extop1(sub: pd.DataFrame) -> dict[str, float]:
    n = len(sub)
    if n == 0:
        return {
            "n": 0, "wr": np.nan, "ev_r": np.nan, "pf": np.nan,
            "tot_atr": 0.0, "top1_pct": np.nan, "ex1_ev": np.nan, "ex1_pf": np.nan, "pos_d": np.nan,
        }
    r = sub["net_r"].to_numpy(float)
    gw, gl = r[r > 0].sum(), -r[r < 0].sum()
    tot_r = float(r.sum())
    ds = sub.groupby("trading_day")["net_r"].sum()
    top1_day = ds.idxmax()
    top1_pct = float(ds.max() / tot_r * 100.0) if (tot_r > 0 and len(ds) > 0) else np.nan
    pos_d = float((ds > 0).mean() * 100.0) if len(ds) > 0 else np.nan

    ex1 = sub[sub["trading_day"] != top1_day]
    if len(ex1) > 0:
        r1 = ex1["net_r"].to_numpy(float)
        gw1, gl1 = r1[r1 > 0].sum(), -r1[r1 < 0].sum()
        ex1_ev = round(float(r1.mean()), 4)
        ex1_pf = round(float(gw1 / gl1) if gl1 > 0 else np.inf, 2)
    else:
        ex1_ev, ex1_pf = np.nan, np.nan

    return {
        "n": int(n),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "ev_r": round(float(r.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "tot_atr": round(float(sub["atr_r"].sum()), 1),
        "top1_pct": round(top1_pct, 1) if np.isfinite(top1_pct) else np.nan,
        "ex1_ev": ex1_ev,
        "ex1_pf": ex1_pf,
        "pos_d": round(pos_d, 1) if np.isfinite(pos_d) else np.nan,
    }


def fit_and_eval_ridge(
    df: pd.DataFrame,
    res: pd.DataFrame,
    feats: list[str],
    dev_days: set[str],
    lkb_days: set[str],
    alpha: float = 500.0,
    scaler_name: str = "Robust",
    clip_hi: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    ev = pd.concat([res.reset_index(drop=True), df.loc[res["idx"].to_numpy(), feats].reset_index(drop=True)], axis=1)
    d_sub = ev[ev["trading_day"].isin(dev_days)].reset_index(drop=True)
    l_sub = ev[ev["trading_day"].isin(lkb_days)].reset_index(drop=True)

    X_d = d_sub[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_l = l_sub[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y_d = np.clip(d_sub["net_r"].to_numpy(float), -1.5, clip_hi)

    def _pipe():
        sc = RobustScaler() if scaler_name == "Robust" else StandardScaler()
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", sc), ("reg", Ridge(alpha=alpha))])

    ud = sorted(d_sub["trading_day"].unique())
    bounds = np.linspace(0, len(ud), 8, dtype=int)
    oof = np.full(len(d_sub), np.nan)
    for f in range(1, 7):
        tr_m = d_sub["trading_day"].isin(set(ud[:max(1, bounds[f] - 1)])).to_numpy()
        va_m = d_sub["trading_day"].isin(set(ud[bounds[f]:bounds[f + 1]])).to_numpy()
        if tr_m.sum() < 120 or va_m.sum() == 0:
            continue
        p = _pipe()
        p.fit(X_d.loc[tr_m], y_d[tr_m])
        oof[va_m] = p.predict(X_d.loc[va_m])

    fp = _pipe()
    fp.fit(X_d, y_d)
    p_lkb = fp.predict(X_l)
    return d_sub, l_sub, oof, p_lkb


def main() -> None:
    print("[0/6] Loading 261-day dataset & building L1 (`long_pivot_retest_60m`) universe...")
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df, _ = add_mr_features_and_triggers(df)
    df = add_intraday_level_columns(df)

    idx_df = df.set_index("bar_end_et")
    c5 = idx_df["close"].resample("5min", closed="right", label="right").last().dropna()
    df["sma54_5m"] = c5.rolling(54).mean().reindex(idx_df.index, method="ffill").values

    bundle = joblib.load(DATA_DIR / "copilot_live_bundle.joblib")
    reg_cfg = bundle["regime"]
    reg_probs = reg_cfg["model"].predict_proba(df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan))
    df["prob_chop"] = reg_probs[:, 0]
    df["prob_trend_up"] = reg_probs[:, 1]
    df["prob_trend_down"] = reg_probs[:, 2]

    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df["mod"] = mod
    df = df[(mod >= 6 * 60) & (mod <= 15 * 60 + 45)].reset_index(drop=True)

    atr = df["atr_14"].clip(lower=0.25)
    df["vwap_std_atr"] = df["vwap_std"] / atr
    df["room_to_vwap_down_atr"] = (df["close"] - df["vwap"]) / atr
    df["room_to_vwap_up_atr"] = (df["vwap"] - df["close"]) / atr
    df["ema9_5m_below_sma54"] = (df["ema9_5m"] < df["sma54_5m"]).astype(float)
    df["in_5m_sma54_chop"] = (
        (df["close"] >= np.minimum(df["ema9_5m"], df["sma54_5m"]))
        & (df["close"] <= np.maximum(df["ema9_5m"], df["sma54_5m"]))
    ).astype(float)
    df["dist_sma54_5m_atr"] = (df["close"] - df["sma54_5m"]) / atr
    df["dist_onh_atr"] = (df["lvl_onh"] - df["close"]) / atr
    df["dist_onl_atr"] = (df["close"] - df["lvl_onl"]) / atr
    df["dist_pdh_atr"] = (df["lvl_eth_pdh"] - df["close"]) / atr
    df["dist_pdl_atr"] = (df["close"] - df["lvl_eth_pdl"]) / atr

    df["pivot_hi_25"] = df["high"].shift(8).rolling(25).max()
    df["broke_pivot_hi_recent"] = (
        (df["close"] > df["pivot_hi_25"] + 0.25 * atr).shift(2).rolling(14).max().fillna(0) >= 1
    ).astype(int)

    udays = sorted(df["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])

    FULL_52 = [
        "vwap_std", "vwap_std_atr", "vwap_z", "abs_vwap_z", "vwap_z_slope5",
        "room_to_vwap_down_atr", "room_to_vwap_up_atr",
        "ema9_5m_below_sma54", "in_5m_sma54_chop", "dist_sma54_5m_atr",
        "ema_spread_1m", "ema_spread_2m", "ema_spread_5m",
        "ema9_slope10_1m", "ema9_slope10_2m", "ema9_slope10_5m",
        "dist_ema9_1m", "dist_ema9_2m", "dist_ema9_5m",
        "bars_in_bear_stack", "bars_in_bull_stack",
        "bar_range_atr", "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_pos_in_bar",
        "overlap_ratio_5", "overlap_ratio_15", "er_5", "er_10", "atr_14", "atr_rel_30",
        "nq_m_delta_ratio_1m", "nq_m_delta_ratio_5m", "nq_b_dlt_ratio_15s",
        "nq_m_large_ntr_rel_20", "vol_rel_20",
        "idx_align_5m", "idx_delta_align_5m", "es_ema_spread_5m", "es_m_delta_ratio_5m",
        "ym_ema_spread_5m", "nq_minus_es_5",
        "prob_chop", "prob_trend_up", "prob_trend_down",
        "dist_onh_atr", "dist_onl_atr", "dist_pdh_atr", "dist_pdl_atr",
        "is_rth", "mod",
    ]
    FULL_52 = [c for c in FULL_52 if c in df.columns]

    LEAN_24 = [
        "vwap_std", "vwap_std_atr", "vwap_z", "vwap_z_slope5",
        "ema9_5m_below_sma54", "in_5m_sma54_chop", "dist_sma54_5m_atr",
        "ema_spread_2m", "ema_spread_5m", "ema9_slope10_2m", "dist_ema9_2m", "dist_ema9_5m",
        "overlap_ratio_15", "er_10", "atr_14", "atr_rel_30",
        "nq_m_delta_ratio_5m", "idx_delta_align_5m", "es_ema_spread_5m",
        "dist_onh_atr", "dist_onl_atr", "dist_pdh_atr", "dist_pdl_atr", "prob_trend_up",
    ]

    pivot_retest_long = (
        (df["bull_stack"] == 1)
        & (df["broke_pivot_hi_recent"] == 1)
        & (df["low"] <= np.maximum(df["pivot_hi_25"], df["ema9_2m"]) + 0.25 * atr)
        & (df["close"] > df["pivot_hi_25"])
        & (df["close"] > df["ema9_1m"])
        & (df["atr_14"] >= 8.0)
    )
    idxs = dedup_indices(pivot_retest_long.to_numpy(), cooldown=10)
    base_res = eval_trail_long(df, idxs, stop_atr=1.5, horizon_bars=60, trail_col="ema9_2m", min_bars_before_trail=3, slippage_pts=0.50)

    # =========================================================================
    # TEST 1: Alpha x Scaler Grid (p80 & p85) with Leave-Top-1-Day-Out!
    # =========================================================================
    print("\n[1/6] ALPHA x SCALER GRID (Full 52 feats, Trail 2m EMA9, 1.5 ATR SL, 0.50p slip) — incl. Ex-Top1-Day:")
    r1 = []
    for sc in ("Robust", "Standard"):
        for alp in (50, 100, 300, 500, 1000, 2000):
            d_sub, l_sub, oof, p_lkb = fit_and_eval_ridge(df, base_res, FULL_52, dev_days, lkb_days, alpha=alp, scaler_name=sc)
            v = np.isfinite(oof)
            for ql, q in (("p80", 0.80), ("p85", 0.85)):
                thr = float(np.nanquantile(oof[v], q))
                sd = stats_with_extop1(d_sub[v & (oof >= thr)])
                sl = stats_with_extop1(l_sub[p_lkb >= thr])
                r1.append({
                    "Scaler": sc, "Alpha": alp, "Tier": ql,
                    "DevN": sd["n"], "DevEV": sd["ev_r"], "DevEx1": sd["ex1_ev"], "DevPF": sd["pf"],
                    "LkbN": sl["n"], "LkbWR": sl["wr"], "LkbEV": sl["ev_r"], "LkbEx1": sl["ex1_ev"],
                    "LkbPF": sl["pf"], "LkbTotATR": sl["tot_atr"], "Top1%": sl["top1_pct"],
                })
    print(pd.DataFrame(r1).to_string(index=False))

    # =========================================================================
    # TEST 2: Chronological Regime Stability (3 Dev Thirds + Lockbox) & Trade R Distribution
    # =========================================================================
    print("\n[2/6] CHRONOLOGICAL STABILITY (Early/Mid/Late Dev + Lockbox) — Ridge(alpha=500, Robust & Standard):")
    for sc in ("Robust", "Standard"):
        d_sub, l_sub, oof, p_lkb = fit_and_eval_ridge(df, base_res, FULL_52, dev_days, lkb_days, alpha=500, scaler_name=sc)
        v = np.isfinite(oof)
        d_valid = d_sub[v].copy()
        d_valid["score"] = oof[v]
        l_eval = l_sub.copy()
        l_eval["score"] = p_lkb

        oof_days = sorted(d_valid["trading_day"].unique())
        t1, t2 = len(oof_days) // 3, 2 * len(oof_days) // 3
        p_sets = [
            ("Early Dev OOF", set(oof_days[:t1]), d_valid),
            ("Mid Dev OOF", set(oof_days[t1:t2]), d_valid),
            ("Late Dev OOF", set(oof_days[t2:]), d_valid),
            ("Untouched Lockbox", lkb_days, l_eval),
        ]
        for ql, q in (("p80", 0.80), ("p85", 0.85)):
            thr = float(np.nanquantile(oof[v], q))
            p_rows = []
            for plbl, dset, frame in p_sets:
                sub = frame[frame["trading_day"].isin(dset) & (frame["score"] >= thr)]
                st = stats_with_extop1(sub)
                p_rows.append({
                    "Model": f"{sc}_500_{ql}", "Period": plbl,
                    "N": st["n"], "WR%": st["wr"], "EV(R)": st["ev_r"], "Ex1_EV": st["ex1_ev"],
                    "PF": st["pf"], "TotATR": st["tot_atr"], "PosDays%": st["pos_d"],
                })
            print(pd.DataFrame(p_rows).to_string(index=False))
            if sc == "Robust" and ql == "p85":
                l_sel = l_eval[l_eval["score"] >= thr]
                r_arr = l_sel["net_r"].to_numpy(float)
                qs = np.quantile(r_arr, [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).round(2)
                print(f"    -> Lockbox p85 R quantiles [p10,p25,p50,p75,p90,max]: {qs.tolist()}")
                top_days = l_sel.groupby("trading_day")["net_r"].agg(["count", "sum"]).sort_values("sum", ascending=False).head(5)
                print(f"    -> Lockbox p85 Top 5 Days:\n{top_days.to_string()}")

    # =========================================================================
    # TEST 3: Exit, Stop, Trail-Delay & Target-Clip Perturbations (Ridge 500 Robust, p80/p85)
    # =========================================================================
    print("\n[3/6] EXIT, STOP, TRAIL-DELAY & TARGET-CLIP PERTURBATIONS (Ridge alpha=500, RobustScaler):")
    r3 = []
    configs = [
        ("Baseline (ema9_2m, min3, SL1.5, clip3)", "ema9_2m", 3, 1.5, 3.0),
        ("Trail ema20_1m (min3, SL1.5, clip3)", "ema20_1m", 3, 1.5, 3.0),
        ("Trail ema20_2m (min3, SL1.5, clip3)", "ema20_2m", 3, 1.5, 3.0),
        ("Delay min_bars=2 (ema9_2m, SL1.5)", "ema9_2m", 2, 1.5, 3.0),
        ("Delay min_bars=5 (ema9_2m, SL1.5)", "ema9_2m", 5, 1.5, 3.0),
        ("Stop 1.25 ATR (ema9_2m, min3)", "ema9_2m", 3, 1.25, 3.0),
        ("Stop 1.75 ATR (ema9_2m, min3)", "ema9_2m", 3, 1.75, 3.0),
        ("Target Clip [-1.5, +2.0] (strict)", "ema9_2m", 3, 1.5, 2.0),
        ("Target Clip [-1.5, +5.0] (wide)", "ema9_2m", 3, 1.5, 5.0),
    ]
    for lbl, tcol, mb, sl_a, clip_hi in configs:
        res_c = eval_trail_long(df, idxs, stop_atr=sl_a, horizon_bars=60, trail_col=tcol, min_bars_before_trail=mb, slippage_pts=0.50)
        d_sub, l_sub, oof, p_lkb = fit_and_eval_ridge(df, res_c, FULL_52, dev_days, lkb_days, alpha=500, scaler_name="Robust", clip_hi=clip_hi)
        v = np.isfinite(oof)
        thr80, thr85 = float(np.nanquantile(oof[v], 0.80)), float(np.nanquantile(oof[v], 0.85))
        sd80, sl80 = stats_with_extop1(d_sub[v & (oof >= thr80)]), stats_with_extop1(l_sub[p_lkb >= thr80])
        sd85, sl85 = stats_with_extop1(d_sub[v & (oof >= thr85)]), stats_with_extop1(l_sub[p_lkb >= thr85])
        r3.append({
            "Config": lbl,
            "Dev80_EV": sd80["ev_r"], "Lkb80_EV": sl80["ev_r"], "Lkb80_Ex1": sl80["ex1_ev"],
            "Dev85_EV": sd85["ev_r"], "Lkb85_EV": sl85["ev_r"], "Lkb85_Ex1": sl85["ex1_ev"], "Lkb85_PF": sl85["pf"],
        })
    print(pd.DataFrame(r3).to_string(index=False))

    # =========================================================================
    # TEST 4: Slippage & Entry Latency Stress (0.50p / 1.00p / 1.50p + Next Open / Next Close)
    # =========================================================================
    print("\n[4/6] EXECUTION FRICTION & LATENCY STRESS (Ridge alpha=500, RobustScaler, ema9_2m):")
    r4 = []
    for lbl, slip, emode in [
        ("Bar t Close | 2-tick (0.50p) slip [baseline]", 0.50, "close"),
        ("Bar t Close | 4-tick (1.00p) slip", 1.00, "close"),
        ("Bar t Close | 6-tick (1.50p) slip [harsh]", 1.50, "close"),
        ("Bar t+1 Open | 2-tick (0.50p) slip", 0.50, "next_open"),
        ("Bar t+1 Open | 4-tick (1.00p) slip", 1.00, "next_open"),
        ("Bar t+1 Close (+1m late) | 2-tick slip", 0.50, "next_close"),
    ]:
        res_f = eval_trail_long(df, idxs, stop_atr=1.5, horizon_bars=60, trail_col="ema9_2m", min_bars_before_trail=3, slippage_pts=slip, entry_mode=emode)
        # Train on standard 0.50p labels, evaluate realistic execution fills!
        d_sub, l_sub, oof, p_lkb = fit_and_eval_ridge(df, base_res, FULL_52, dev_days, lkb_days, alpha=500, scaler_name="Robust")
        # Map stressed outcomes by idx
        f_map_r = res_f.set_index("idx")["net_r"]
        f_map_a = res_f.set_index("idx")["atr_r"]
        d_ev = d_sub.copy()
        d_ev["net_r"] = d_ev["idx"].map(f_map_r)
        d_ev["atr_r"] = d_ev["idx"].map(f_map_a)
        l_ev = l_sub.copy()
        l_ev["net_r"] = l_ev["idx"].map(f_map_r)
        l_ev["atr_r"] = l_ev["idx"].map(f_map_a)

        v = np.isfinite(oof)
        thr80, thr85 = float(np.nanquantile(oof[v], 0.80)), float(np.nanquantile(oof[v], 0.85))
        sd80, sl80 = stats_with_extop1(d_ev[v & (oof >= thr80)].dropna(subset=["net_r"])), stats_with_extop1(l_ev[p_lkb >= thr80].dropna(subset=["net_r"]))
        sd85, sl85 = stats_with_extop1(d_ev[v & (oof >= thr85)].dropna(subset=["net_r"])), stats_with_extop1(l_ev[p_lkb >= thr85].dropna(subset=["net_r"]))
        r4.append({
            "Execution_Stress": lbl,
            "Dev80_EV": sd80["ev_r"], "Lkb80_EV": sl80["ev_r"], "Lkb80_Ex1": sl80["ex1_ev"],
            "Dev85_EV": sd85["ev_r"], "Lkb85_EV": sl85["ev_r"], "Lkb85_Ex1": sl85["ex1_ev"],
        })
    print(pd.DataFrame(r4).to_string(index=False))

    # =========================================================================
    # TEST 5: Feature Set Ablation — Full 52 vs. Lean 24 Structural Core
    # =========================================================================
    print("\n[5/6] FEATURE ABLATION (Full 52 vs. Lean 24 Structural Core, Ridge Robust & Standard):")
    r5 = []
    for fname, flist in (("Full_52", FULL_52), ("Lean_24", LEAN_24)):
        for sc in ("Robust", "Standard"):
            for alp in (300, 500, 1000):
                d_sub, l_sub, oof, p_lkb = fit_and_eval_ridge(df, base_res, flist, dev_days, lkb_days, alpha=alp, scaler_name=sc)
                v = np.isfinite(oof)
                thr80, thr85 = float(np.nanquantile(oof[v], 0.80)), float(np.nanquantile(oof[v], 0.85))
                sd80, sl80 = stats_with_extop1(d_sub[v & (oof >= thr80)]), stats_with_extop1(l_sub[p_lkb >= thr80])
                sd85, sl85 = stats_with_extop1(d_sub[v & (oof >= thr85)]), stats_with_extop1(l_sub[p_lkb >= thr85])
                r5.append({
                    "Feats": fname, "Scaler": sc, "Alpha": alp,
                    "Dev80_EV": sd80["ev_r"], "Dev80_Ex1": sd80["ex1_ev"], "Lkb80_EV": sl80["ev_r"], "Lkb80_Ex1": sl80["ex1_ev"],
                    "Dev85_EV": sd85["ev_r"], "Dev85_Ex1": sd85["ex1_ev"], "Lkb85_EV": sl85["ev_r"], "Lkb85_Ex1": sl85["ex1_ev"],
                })
    print(pd.DataFrame(r5).to_string(index=False))
    print("\n[6/6] Stress-test complete.")


if __name__ == "__main__":
    main()
