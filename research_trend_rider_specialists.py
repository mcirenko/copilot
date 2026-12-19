r"""
ML Specialist Research: Candidate New Specialists from 2026-12-18 Episodes
==========================================================================

Tests two standalone candidate specialists (strictly separate from existing LIVE
specialists) using purged expanding-window Dev OOF (230 days) -> single-shot
Lockbox (31 days, 2026-10-16..2026-11-27), incorporating `vwap_std` / `vwap_std_atr`
(Episode 2) and `5m SMA 54` chop-zone exit features (Episode 1):

  1. Candidate S (`short_trend_rider`):
     Established bear-stack pullback to `2m EMA 9 / 1m EMA 20` (45-60m ride,
     fixed `1.5/3.0`, `1.5/2.5`, and hybrid `50%@1.5R + Trail 2m EMA9`).
  2. Candidate L (`long_pivot_retest`):
     Structural swing-pivot break & retest-hold (60m ride, Trail `2m EMA 9`,
     Trail `1m EMA 20`, and Fixed `1.5/3.0`).
  3. Bonus Diagnostic: Existing `short_mr_stop1.5` (from bundle v1.2) sliced by
     `vwap_std` (narrow vs medium vs wide) across Dev vs Lockbox!

Strict Quant Discipline (AGENTS.md §4):
  - Purged 6-fold expanding Dev OOF (1-day embargo) for all thresholds (p75/p80/p85).
  - Single-shot evaluation on untouched 31-day Lockbox.
  - Reports N, WR%, EV(R), PF, EV(ATR), TotATR, Top-1 Day %, and % Positive Days.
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
from optimize_fresh_breaks import score_model
from optimize_mean_reversion import add_mr_features_and_triggers
from research_episode_2026_12_18 import dedup_indices, eval_exit_paths
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")


def summarize_res(res: pd.DataFrame) -> dict[str, float]:
    n = len(res)
    if n == 0:
        return {
            "n": 0, "wr": np.nan, "ev_r": np.nan, "pf": np.nan,
            "ev_atr": np.nan, "tot_atr": 0.0, "top1": np.nan, "pos_days": np.nan,
        }
    r = res["net_r"].to_numpy(float)
    a = res["atr_r"].to_numpy(float)
    gw, gl = r[r > 0].sum(), -r[r < 0].sum()
    tot_r = float(r.sum())
    ds = res.groupby("trading_day")["net_r"].sum()
    top1 = float(ds.max() / tot_r * 100.0) if (tot_r > 0 and len(ds) > 0) else np.nan
    pos_days = float((ds > 0).mean() * 100.0) if len(ds) > 0 else np.nan
    return {
        "n": int(n),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "ev_r": round(float(r.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "ev_atr": round(float(a.mean()), 4),
        "tot_atr": round(float(a.sum()), 1),
        "top1": round(top1, 1) if np.isfinite(top1) else np.nan,
        "pos_days": round(pos_days, 1) if np.isfinite(pos_days) else np.nan,
    }


def make_model(kind: str) -> tuple[Pipeline, str]:
    if kind == "LogReg_C0.02":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.02, max_iter=500, class_weight="balanced")),
        ]), "clf"
    if kind == "LogReg_C0.005":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.005, max_iter=500, class_weight="balanced")),
        ]), "clf"
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", RobustScaler()),
        ("reg", Ridge(alpha=500.0)),
    ]), "reg"


def run_candidate_ml(
    title: str,
    df: pd.DataFrame,
    res_df: pd.DataFrame,
    feats: list[str],
    dev_days: set[str],
    lkb_days: set[str],
    model_kinds: tuple[str, ...] = ("LogReg_C0.02", "LogReg_C0.005", "Ridge_A500"),
) -> None:
    print("\n" + "=" * 104)
    print(f"CANDIDATE: {title}")
    print("=" * 104)

    # Align features by idx
    ev = res_df.copy()
    feat_frame = df.loc[ev["idx"].to_numpy(), feats].reset_index(drop=True)
    ev = pd.concat([ev.reset_index(drop=True), feat_frame], axis=1)

    d_sub = ev[ev["trading_day"].isin(dev_days)].reset_index(drop=True)
    l_sub = ev[ev["trading_day"].isin(lkb_days)].reset_index(drop=True)
    sd_raw = summarize_res(d_sub)
    sl_raw = summarize_res(l_sub)
    print(
        f"  RAW BASELINE | Dev: N={sd_raw['n']} WR={sd_raw['wr']}% EV={sd_raw['ev_r']:+.4f}R PF={sd_raw['pf']} TotATR={sd_raw['tot_atr']:+.1f} "
        f"| Lkb: N={sl_raw['n']} WR={sl_raw['wr']}% EV={sl_raw['ev_r']:+.4f}R PF={sl_raw['pf']} TotATR={sl_raw['tot_atr']:+.1f}"
    )

    X_dev = d_sub[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_lkb = l_sub[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y_cls = (d_sub["net_r"].to_numpy(float) > 0.0).astype(int)
    y_reg = np.clip(d_sub["net_r"].to_numpy(float), -1.5, 3.0)

    ud = sorted(d_sub["trading_day"].unique())
    bounds = np.linspace(0, len(ud), 8, dtype=int)

    rows = []
    best_dev_pipe = None
    best_dev_ev = -999.0
    best_dev_label = ""

    for mkind in model_kinds:
        oof = np.full(len(d_sub), np.nan)
        for f in range(1, 7):
            tr_m = d_sub["trading_day"].isin(set(ud[:max(1, bounds[f] - 1)])).to_numpy()
            va_m = d_sub["trading_day"].isin(set(ud[bounds[f]:bounds[f + 1]])).to_numpy()
            if tr_m.sum() < 120 or va_m.sum() == 0 or len(np.unique(y_cls[tr_m])) < 2:
                continue
            pipe, task = make_model(mkind)
            if task == "clf":
                pipe.fit(X_dev.loc[tr_m], y_cls[tr_m])
                oof[va_m] = pipe.predict_proba(X_dev.loc[va_m])[:, 1]
            else:
                pipe.fit(X_dev.loc[tr_m], y_reg[tr_m])
                oof[va_m] = pipe.predict(X_dev.loc[va_m])

        v_oof = np.isfinite(oof)
        final_p, task = make_model(mkind)
        if task == "clf":
            final_p.fit(X_dev, y_cls)
            p_lkb = final_p.predict_proba(X_lkb)[:, 1]
        else:
            final_p.fit(X_dev, y_reg)
            p_lkb = final_p.predict(X_lkb)

        for qlbl, q in [("p75", 0.75), ("p80", 0.80), ("p85", 0.85)]:
            thr = float(np.nanquantile(oof[v_oof], q))
            sd = summarize_res(d_sub[v_oof & (oof >= thr)])
            sl = summarize_res(l_sub[p_lkb >= thr])
            rows.append({
                "Model": mkind, "Tier": qlbl,
                "DevN": sd["n"], "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevPF": sd["pf"], "DevTotATR": sd["tot_atr"],
                "LkbN": sl["n"], "LkbWR": sl["wr"], "LkbEV": sl["ev_r"], "LkbPF": sl["pf"],
                "LkbTotATR": sl["tot_atr"], "Top1%": sl["top1"], "PosD%": sl["pos_days"],
            })
            if qlbl == "p80" and np.isfinite(sd["ev_r"]) and sd["ev_r"] > best_dev_ev:
                best_dev_ev = sd["ev_r"]
                best_dev_pipe = final_p
                best_dev_label = f"{mkind} ({task})"

    print(pd.DataFrame(rows).to_string(index=False))

    if best_dev_pipe is not None:
        est = best_dev_pipe.named_steps.get("clf") or best_dev_pipe.named_steps.get("reg")
        if hasattr(est, "coef_"):
            coefs = np.asarray(est.coef_, dtype=float).ravel()
            order = np.argsort(coefs)
            print(f"\n  [Feature Weights — {best_dev_label}]:")
            top_pos = ", ".join(f"{feats[i]}({coefs[i]:+.3f})" for i in order[-6:][::-1])
            top_neg = ", ".join(f"{feats[i]}({coefs[i]:+.3f})" for i in order[:6])
            print(f"    + Helps: {top_pos}")
            print(f"    - Hurts: {top_neg}")
            # Explicitly show vwap_std & sma54 weights
            key_check = ["vwap_std", "vwap_std_atr", "ema9_5m_below_sma54", "in_5m_sma54_chop", "dist_sma54_5m_atr"]
            kw = ", ".join(f"{k}={coefs[feats.index(k)]:+.4f}" for k in key_check if k in feats)
            print(f"    * Episode 1 & 2 features: {kw}")


def main() -> None:
    print("[0/3] Loading 261-day dataset & engineering Episode 1/2/3 + Regime v2 features...")
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df, _ = add_mr_features_and_triggers(df)
    df = add_intraday_level_columns(df)

    # 5m SMA 54 on full index (zero lookahead)
    idx_df = df.set_index("bar_end_et")
    c5 = idx_df["close"].resample("5min", closed="right", label="right").last().dropna()
    df["sma54_5m"] = c5.rolling(54).mean().reindex(idx_df.index, method="ffill").values

    # Score Regime v2 probabilities (needed as features, matching live bundle)
    bundle = joblib.load(DATA_DIR / "copilot_live_bundle.joblib")
    reg_cfg = bundle["regime"]
    reg_X = df[reg_cfg["features"]].replace([np.inf, -np.inf], np.nan)
    reg_probs = reg_cfg["model"].predict_proba(reg_X)
    df["prob_chop"] = reg_probs[:, 0]
    df["prob_trend_up"] = reg_probs[:, 1]
    df["prob_trend_down"] = reg_probs[:, 2]

    # Active session 06:00-15:45 ET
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

    # Swing pivot (completed prior 25 bars, shifted 8 bars back)
    df["pivot_hi_25"] = df["high"].shift(8).rolling(25).max()
    df["broke_pivot_hi_recent"] = (
        (df["close"] > df["pivot_hi_25"] + 0.25 * atr).shift(2).rolling(14).max().fillna(0) >= 1
    ).astype(int)

    udays = sorted(df["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])

    CAND_FEATS = [
        # Episode 2: VWAP Band Width & VWAP context
        "vwap_std", "vwap_std_atr", "vwap_z", "abs_vwap_z", "vwap_z_slope5",
        "room_to_vwap_down_atr", "room_to_vwap_up_atr",
        # Episode 1: 5m SMA 54 & MTF EMA structure
        "ema9_5m_below_sma54", "in_5m_sma54_chop", "dist_sma54_5m_atr",
        "ema_spread_1m", "ema_spread_2m", "ema_spread_5m",
        "ema9_slope10_1m", "ema9_slope10_2m", "ema9_slope10_5m",
        "dist_ema9_1m", "dist_ema9_2m", "dist_ema9_5m",
        "bars_in_bear_stack", "bars_in_bull_stack",
        # Bar & volatility/chop structure
        "bar_range_atr", "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_pos_in_bar",
        "overlap_ratio_5", "overlap_ratio_15", "er_5", "er_10", "atr_14", "atr_rel_30",
        # Order flow & cross-index
        "nq_m_delta_ratio_1m", "nq_m_delta_ratio_5m", "nq_b_dlt_ratio_15s",
        "nq_m_large_ntr_rel_20", "vol_rel_20",
        "idx_align_5m", "idx_delta_align_5m", "es_ema_spread_5m", "es_m_delta_ratio_5m",
        "ym_ema_spread_5m", "nq_minus_es_5",
        # Regime, intraday magnets & session time
        "prob_chop", "prob_trend_up", "prob_trend_down",
        "dist_onh_atr", "dist_onl_atr", "dist_pdh_atr", "dist_pdl_atr",
        "is_rth", "mod",
    ]
    CAND_FEATS = [c for c in CAND_FEATS if c in df.columns]
    print(f"      Feature count: {len(CAND_FEATS)} | Dev={len(dev_days)}d | Lockbox={len(lkb_days)}d")

    # =========================================================================
    # CANDIDATE S1: Short Trend-Rider (`2m EMA9 / 1m EMA20` Bear PB + `5m < SMA54`, Fixed 1.5/3.0, 60m)
    # =========================================================================
    pb_short_sma54 = (
        (df["bear_stack"] == 1)
        & (df["ema9_5m_below_sma54"] == 1)
        & (df["close"] < df["sma54_5m"])
        & (df["high"] >= np.minimum(df["ema9_2m"], df["ema20_1m"]) - 0.15 * atr)
        & (df["close"] < df["ema9_2m"])
        & (df["close"] < df["ema20_1m"])
        & (df["close"] < df["open"])
        & (df["atr_14"] >= 8.0)
    )
    idxs_s = dedup_indices(pb_short_sma54.to_numpy(), cooldown=10)
    res_s_15_30 = eval_exit_paths(df, idxs_s, "SHORT", stop_atr=1.5, tgt_atr=3.0, horizon_bars=60, exit_mode="fixed")
    run_candidate_ml("S1: Short Trend-Rider (2m9/1m20 + 5m<SMA54) — Fixed 1.5/3.0 (60m)", df, res_s_15_30, CAND_FEATS, dev_days, lkb_days)

    res_s_15_25 = eval_exit_paths(df, idxs_s, "SHORT", stop_atr=1.5, tgt_atr=2.5, horizon_bars=45, exit_mode="fixed")
    run_candidate_ml("S2: Short Trend-Rider (2m9/1m20 + 5m<SMA54) — Fixed 1.5/2.5 (45m)", df, res_s_15_25, CAND_FEATS, dev_days, lkb_days)

    res_s_hyb = eval_exit_paths(df, idxs_s, "SHORT", stop_atr=1.5, tgt_atr=3.0, horizon_bars=60, exit_mode="hybrid", trail_col="ema9_2m")
    run_candidate_ml("S3: Short Trend-Rider (2m9/1m20 + 5m<SMA54) — Hybrid 50%@1.5R + Trail 2m9", df, res_s_hyb, CAND_FEATS, dev_days, lkb_days)

    # =========================================================================
    # CANDIDATE L1: Long Pivot Break & Retest-Hold (Trail 2m EMA9 & Fixed 1.5/2.5, 60m)
    # =========================================================================
    pivot_retest_long = (
        (df["bull_stack"] == 1)
        & (df["broke_pivot_hi_recent"] == 1)
        & (df["low"] <= np.maximum(df["pivot_hi_25"], df["ema9_2m"]) + 0.25 * atr)
        & (df["close"] > df["pivot_hi_25"])
        & (df["close"] > df["ema9_1m"])
        & (df["atr_14"] >= 8.0)
    )
    idxs_l = dedup_indices(pivot_retest_long.to_numpy(), cooldown=10)
    res_l_trail = eval_exit_paths(df, idxs_l, "LONG", stop_atr=1.5, tgt_atr=3.0, horizon_bars=60, exit_mode="trail", trail_col="ema9_2m")
    run_candidate_ml("L1: Long Pivot Break & Retest-Hold — Trail 2m EMA9 (60m)", df, res_l_trail, CAND_FEATS, dev_days, lkb_days)

    res_l_fix = eval_exit_paths(df, idxs_l, "LONG", stop_atr=1.5, tgt_atr=2.5, horizon_bars=45, exit_mode="fixed")
    run_candidate_ml("L2: Long Pivot Break & Retest-Hold — Fixed 1.5/2.5 (45m)", df, res_l_fix, CAND_FEATS, dev_days, lkb_days)

    # =========================================================================
    # BONUS: Does `vwap_std` gate help existing `short_mr_stop1.5` (SHADOW)?
    # =========================================================================
    print("\n" + "=" * 104)
    print("BONUS DIAGNOSTIC: Existing `short_mr_stop1.5` (Bundle v1.2, P(Up)<0.75, >=p75) Sliced by `vwap_std`")
    print("=" * 104)
    smr = bundle["specialists"]["short_mr_stop1.5"]
    trig = (df["short_mr"].astype(bool)) & (df["prob_trend_up"] < 0.75)
    t_idxs = np.flatnonzero(trig.to_numpy())
    X_smr = df.loc[t_idxs, smr["features"]].replace([np.inf, -np.inf], np.nan)
    scores = score_model(smr["model"], X_smr, smr["task"])
    alert_idxs = t_idxs[scores >= smr["thr_alert"]]
    smr_res = eval_exit_paths(df, alert_idxs, "SHORT", stop_atr=1.5, tgt_atr=2.0, horizon_bars=15, exit_mode="fixed")
    smr_res["vwap_std"] = df.loc[smr_res["idx"].to_numpy(), "vwap_std"].values

    b_rows = []
    for bname, fn in [
        ("ALL short_mr (>=p75, P(Up)<0.75)", lambda d: pd.Series(True, index=d.index)),
        ("Narrow vwap_std (<70 pts)", lambda d: d["vwap_std"] < 70.0),
        ("Narrow/Mod vwap_std (<90 pts)", lambda d: d["vwap_std"] < 90.0),
        ("Medium vwap_std (70-130 pts)", lambda d: (d["vwap_std"] >= 70.0) & (d["vwap_std"] <= 130.0)),
        ("Wide vwap_std (>130 pts)", lambda d: d["vwap_std"] > 130.0),
    ]:
        sd = summarize_res(smr_res[smr_res["trading_day"].isin(dev_days) & fn(smr_res)])
        sl = summarize_res(smr_res[smr_res["trading_day"].isin(lkb_days) & fn(smr_res)])
        b_rows.append({
            "Band_Bucket": bname,
            "DevN": sd["n"], "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevPF": sd["pf"],
            "LkbN": sl["n"], "LkbWR": sl["wr"], "LkbEV": sl["ev_r"], "LkbPF": sl["pf"], "LkbTotATR": sl["tot_atr"],
        })
    print(pd.DataFrame(b_rows).to_string(index=False))


if __name__ == "__main__":
    main()
