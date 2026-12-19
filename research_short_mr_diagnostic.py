r"""
Deep-Dive Diagnostic: `short_mr_stop1.5` (Live 6-Day Tape + 261-Day Dev vs. Lockbox)
====================================================================================

Investigates why `short_mr_stop1.5` fires ~17x/day with frequent SL hits, and
tests strictly offline (230d Dev vs. 31d untouched Lockbox, incl. Ex-Top1-Day)
whether a cleaner, selective `short_mr_v2` SHADOW Challenger has genuine edge
or whether shorting VWAP pops on NQ is structurally negative-EV.

Parts:
  A. Live 104-trade breakdown (`data/live_alerts_log.csv` + `feedback_episodes.jsonl`)
  B. Current production `short_mr_stop1.5` sliced across thresholds, bull-stack vetoes,
     VWAP stretch/band-width (`vwap_std`), time-of-day, ATR, order flow, and cooldown
  C. Purged expanding-window Dev OOF -> Lockbox test of selective `short_mr_v2`
     Challenger archetypes (strictly read-only; modifies NO production files)

Usage:
  python research_short_mr_diagnostic.py
"""

from __future__ import annotations

import json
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
from pivot_retest_features import add_pivot_retest_features_and_triggers
from research_episode_2026_12_18 import eval_exit_paths
from research_long_pivot_retest_stress import stats_with_extop1
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features, debounce_mask_by_day

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")


def part_a_live_audit() -> None:
    print("=" * 108)
    print("PART A: LIVE `short_mr_stop1.5` DISSECTION (`data/live_alerts_log.csv` + `feedback_episodes.jsonl`)")
    print("=" * 108)
    df = pd.read_csv(DATA_DIR / "live_alerts_log.csv")
    smr = df[df["spec_key"] == "short_mr_stop1.5"].copy()
    if smr.empty:
        print("No live short_mr_stop1.5 rows found.")
        return

    smr["net_r"] = pd.to_numeric(smr["net_r"], errors="coerce")
    smr["atr_14"] = pd.to_numeric(smr["atr_14"], errors="coerce")
    smr["pct_rank"] = pd.to_numeric(smr["pct_rank"], errors="coerce")
    mins = smr["time_et"].astype(str).str.split(":").apply(lambda p: int(p[0]) * 60 + int(p[1]) if len(p) >= 2 else -1)
    smr["tod"] = np.select(
        [mins < 9 * 60 + 30, mins < 10 * 60 + 30, mins < 14 * 60, mins <= 16 * 60],
        ["Pre-Mkt (06:00-09:29)", "Open (09:30-10:29)", "Midday (10:30-13:59)", "PowerHr (14:00-16:00)"],
        default="Other",
    )
    smr["atr_bkt"] = np.select(
        [smr["atr_14"] < 20, smr["atr_14"] <= 35, smr["atr_14"] > 35],
        ["Low (<20)", "Mid (20-35)", "High (>35)"],
        default="Unknown",
    )

    def _tbl(col: str) -> None:
        g = smr.groupby(col, dropna=False).agg(
            N=("net_r", "size"),
            TP=("status", lambda s: (s == "TP HIT").sum()),
            SL=("status", lambda s: (s == "SL HIT").sum()),
            WR=("net_r", lambda s: round(100.0 * (s > 0).mean(), 1)),
            EV_R=("net_r", lambda s: round(s.mean(), 3)),
            Net_R=("net_r", lambda s: round(s.sum(), 2)),
        )
        print(f"\n  By {col}:")
        print(g.to_string())

    _tbl("trading_day")
    _tbl("grade")
    _tbl("regime")
    _tbl("tod")
    _tbl("atr_bkt")

    # Inspect human feedback episodes on short_mr_stop1.5
    fb_p = DATA_DIR / "feedback_episodes.jsonl"
    if fb_p.exists():
        eps = [json.loads(l) for l in fb_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        seps = [e for e in eps if e.get("spec_key") == "short_mr_stop1.5" and str(e.get("outcome", "")).upper() not in ("", "OPEN")]
        if seps:
            print(f"\n  Human Feedback on `short_mr_stop1.5` ({len(seps)} resolved episodes):")
            rows = []
            for e in seps:
                f = e.get("features") or {}
                rows.append({
                    "day": e.get("trading_day"), "time": e.get("time_et"),
                    "vote": e.get("vote"), "tag": e.get("tag"), "out": e.get("outcome"),
                    "net_r": round(float(e.get("net_r", 0.0)), 2),
                    "bull_stk": f.get("bull_stack"), "p_up": round(float(f.get("prob_trend_up") or 0), 2),
                    "vwap_z": round(float(f.get("vwap_z") or 0), 2),
                    "e_sp_1m": round(float(f.get("ema_spread_1m") or 0), 2),
                    "e_sp_2m": round(float(f.get("ema_spread_2m") or 0), 2),
                    "dist_5m": round(float(f.get("dist_ema9_5m") or 0), 2),
                    "note": str(e.get("note", ""))[:45],
                })
            print(pd.DataFrame(rows).to_string(index=False))


def part_b_and_c_offline() -> None:
    print("\n" + "=" * 108)
    print("PART B: 261-DAY OFFLINE DIAGNOSTIC OF PRODUCTION `short_mr_stop1.5` (230d Dev vs. 31d Lockbox)")
    print("=" * 108)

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

    # Exact bull_1m2m mirror of long_mr's bear_1m2m hard veto
    df["is_bull_1m2m"] = (
        (df["bull_stack"] == 1)
        | ((df["ema_spread_1m"] > 0.0) & (df["ema_spread_2m"] > 0.0) & (df["dist_ema9_5m"] > 0.0))
    ).astype(int)

    in_sess = (df["mod"] >= 6 * 60) & (df["mod"] <= 16 * 60)
    udays = sorted(df["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])

    smr = bundle["specialists"]["short_mr_stop1.5"]
    trig_mask = in_sess & df["short_mr"].astype(bool) & (df["prob_trend_up"] < 0.75)
    t_idxs = np.flatnonzero(trig_mask.to_numpy())
    X_smr = df.loc[t_idxs, smr["features"]].replace([np.inf, -np.inf], np.nan)
    scores = score_model(smr["model"], X_smr, smr["task"])

    # Evaluate ALL triggered bars (with P(Up)<0.75) using exact 1.5/2.0 ATR, 15m horizon
    res_all = eval_exit_paths(df, t_idxs, "SHORT", stop_atr=1.5, tgt_atr=2.0, horizon_bars=15, exit_mode="fixed")
    score_map = dict(zip(t_idxs.tolist(), scores.tolist()))
    res_all["score"] = res_all["idx"].map(score_map)

    extra_cols = [
        "mod", "atr_14", "vwap_z", "vwap_std", "vwap_std_atr", "dist_to_vwap_atr",
        "prob_trend_up", "prob_chop", "prob_trend_down",
        "bull_stack", "is_bull_1m2m", "bear_stack", "ema9_5m_below_sma54",
        "delta_div_short", "nq_b_dlt_ratio_15s", "nq_m_delta_ratio_1m", "idx_align_5m",
        "close_pos_in_bar", "upper_wick_ratio",
    ]
    res_all = pd.concat(
        [res_all.reset_index(drop=True), df.loc[res_all["idx"].to_numpy(), extra_cols].reset_index(drop=True)],
        axis=1,
    )

    # Current production fired alerts (>= thr_alert = p75)
    cur = res_all[res_all["score"] >= smr["thr_alert"]].copy()
    cur_p85 = res_all[res_all["score"] >= smr["thr_a_plus"]].copy()
    p90_thr = float(np.nanquantile(res_all.loc[res_all["trading_day"].isin(dev_days), "score"], 0.90))

    # Simulate 10-bar cooldown on current alerts
    idx_10 = []
    last_d, last_i = None, -999
    for r in cur.itertuples(index=False):
        if r.trading_day != last_d:
            last_d, last_i = r.trading_day, -999
        if r.idx - last_i > 10:
            idx_10.append(r.idx)
            last_i = r.idx
    cur_cd10 = cur[cur["idx"].isin(set(idx_10))].copy()

    slices = [
        ("CURRENT PROD (>=p75, P(Up)<0.75, cd=3)", cur),
        ("  + Cooldown 10 bars (de-spam)", cur_cd10),
        ("  + Enforced A+ ONLY (>=p85)", cur_p85),
        ("  + Ultra-strict >=p90", res_all[res_all["score"] >= p90_thr]),
        ("  + Veto bull_stack == 1", cur[cur["bull_stack"] == 0]),
        ("  + Veto bull_1m2m (mirror of long_mr!)", cur[cur["is_bull_1m2m"] == 0]),
        ("  + A+ (>=p85) + Veto bull_1m2m", cur_p85[cur_p85["is_bull_1m2m"] == 0]),
        ("  + Stricter P(Trend Up) < 0.50", cur[cur["prob_trend_up"] < 0.50]),
        ("  + Stricter P(Trend Up) < 0.35", cur[cur["prob_trend_up"] < 0.35]),
        ("  + Chop dominant (P(Chop) >= 0.50)", cur[cur["prob_chop"] >= 0.50]),
        ("  + Deeper stretch vwap_z >= 1.5", cur[cur["vwap_z"] >= 1.5]),
        ("  + Extreme stretch vwap_z >= 2.0", cur[cur["vwap_z"] >= 2.0]),
        ("  + Narrow VWAP width (vwap_std < 70p)", cur[cur["vwap_std"] < 70.0]),
        ("  + Mod/Narrow VWAP width (< 100p)", cur[cur["vwap_std"] < 100.0]),
        ("  + Wide VWAP width (>= 100p)", cur[cur["vwap_std"] >= 100.0]),
        ("  + Room to VWAP >= 2.5 ATR", cur[cur["dist_to_vwap_atr"] >= 2.5]),
        ("  + 5m EMA9 < SMA54 (bear HTF)", cur[cur["ema9_5m_below_sma54"] == 1]),
        ("  + 1s Delta Divergence (delta_div_short)", cur[cur["delta_div_short"] == 1]),
        ("  + Negative 15s burst (dlt_15s < -0.10)", cur[cur["nq_b_dlt_ratio_15s"] < -0.10]),
        ("  + Pre-Market (06:00-09:29)", cur[cur["mod"] < 9 * 60 + 30]),
        ("  + RTH Open (09:30-10:29)", cur[(cur["mod"] >= 9 * 60 + 30) & (cur["mod"] < 10 * 60 + 30)]),
        ("  + Midday (10:30-13:59)", cur[(cur["mod"] >= 10 * 60 + 30) & (cur["mod"] < 14 * 60)]),
        ("  + Power Hour (14:00-16:00)", cur[cur["mod"] >= 14 * 60]),
        ("  + Low Vol (ATR < 25)", cur[cur["atr_14"] < 25.0]),
        ("  + High Vol (ATR >= 30)", cur[cur["atr_14"] >= 30.0]),
    ]

    rows = []
    for name, sub in slices:
        sd = stats_with_extop1(sub[sub["trading_day"].isin(dev_days)])
        sl = stats_with_extop1(sub[sub["trading_day"].isin(lkb_days)])
        rows.append({
            "Slice": name,
            "DevN": sd["n"], "Dev/d": round(sd["n"] / len(dev_days), 1),
            "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevEx1": sd["ex1_ev"], "DevPF": sd["pf"],
            "LkbN": sl["n"], "Lkb/d": round(sl["n"] / len(lkb_days), 1),
            "LkbWR": sl["wr"], "LkbEV": sl["ev_r"], "LkbEx1": sl["ex1_ev"], "LkbPF": sl["pf"],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # =========================================================================
    # PART C: CLEAN RE-TRAINED `short_mr_v2` CHALLENGER SEARCH (Purged Dev OOF -> Lockbox)
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART C: `short_mr_v2` CHALLENGER SEARCH (Purged 6-Fold Dev OOF -> Untouched 31d Lockbox)")
    print("=" * 108)

    # Compact, non-overfit 48-feature set (VWAP width, MTF structure, bar geometry, order flow, magnets, regime)
    FEATS_V2 = [
        "vwap_std", "vwap_std_atr", "vwap_z", "abs_vwap_z", "vwap_z_slope5",
        "dist_to_vwap_atr", "vwap_band_level",
        "ema9_5m_below_sma54", "in_5m_sma54_chop", "dist_sma54_5m_atr",
        "ema_spread_1m", "ema_spread_2m", "ema_spread_5m",
        "ema9_slope10_1m", "ema9_slope10_2m", "ema9_slope10_5m",
        "dist_ema9_1m", "dist_ema9_2m", "dist_ema9_5m",
        "bars_in_bull_stack", "bars_in_bear_stack", "is_bull_1m2m",
        "bar_range_atr", "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_pos_in_bar",
        "overlap_ratio_5", "overlap_ratio_15", "er_5", "er_10", "atr_14", "atr_rel_30",
        "delta_div_short", "nq_m_delta_ratio_1m", "nq_m_delta_ratio_5m", "nq_b_dlt_ratio_15s",
        "nq_m_large_ntr_rel_20", "vol_rel_20",
        "idx_align_5m", "idx_delta_align_5m", "es_ema_spread_5m", "es_m_delta_ratio_5m",
        "ym_ema_spread_5m", "nq_minus_es_5",
        "prob_chop", "prob_trend_up", "prob_trend_down",
        "dist_onh_atr", "dist_pdh_atr", "is_rth", "mod",
    ]
    FEATS_V2 = [c for c in FEATS_V2 if c in df.columns]

    raw_smr = (
        ((df["vwap_z"] >= 1.0) | (df["high"] >= df["vwap_up1"]))
        & (df["close"] < df["open"])
        & (df["close_pos_in_bar"] <= 0.45)
    )
    archetypes = [
        ("V2A: cd=10, no bull_1m2m, 1.5/2.0 (15m)", raw_smr & (df["is_bull_1m2m"] == 0), 10, 1.5, 2.0, 15),
        ("V2B: cd=10, vwap_z>=1.5, no bull_1m2m, 1.5/2.0 (20m)", raw_smr & (df["vwap_z"] >= 1.5) & (df["is_bull_1m2m"] == 0), 10, 1.5, 2.0, 20),
        ("V2C: cd=10, vwap_z>=1.5, P(Up)<0.55, 1.5/2.0 (20m)", raw_smr & (df["vwap_z"] >= 1.5) & (df["prob_trend_up"] < 0.55), 10, 1.5, 2.0, 20),
        ("V2D: cd=10, vwap_z>=2.0, P(Up)<0.65, 1.5/2.0 (20m)", raw_smr & (df["vwap_z"] >= 2.0) & (df["prob_trend_up"] < 0.65), 10, 1.5, 2.0, 20),
        ("V2E: cd=10, no bull_1m2m, 1.5/2.5 (30m)", raw_smr & (df["is_bull_1m2m"] == 0), 10, 1.5, 2.5, 30),
        ("V2F: cd=10, vwap_z>=1.5, no bull_1m2m, 1.5/2.5 (30m)", raw_smr & (df["vwap_z"] >= 1.5) & (df["is_bull_1m2m"] == 0), 10, 1.5, 2.5, 30),
    ]

    c_rows = []
    for label, mask_raw, cd, sl_a, tp_a, hz in archetypes:
        deb = debounce_mask_by_day(mask_raw.fillna(False), df["trading_day"], cd)
        idxs = np.flatnonzero((in_sess & deb).to_numpy())
        res = eval_exit_paths(df, idxs, "SHORT", stop_atr=sl_a, tgt_atr=tp_a, horizon_bars=hz, exit_mode="fixed")
        ev = pd.concat([res.reset_index(drop=True), df.loc[res["idx"].to_numpy(), FEATS_V2].reset_index(drop=True)], axis=1)

        d_sub = ev[ev["trading_day"].isin(dev_days)].reset_index(drop=True)
        l_sub = ev[ev["trading_day"].isin(lkb_days)].reset_index(drop=True)
        sd_raw = stats_with_extop1(d_sub)
        sl_raw = stats_with_extop1(l_sub)
        c_rows.append({
            "Candidate": label, "Model": "RAW", "Tier": "all",
            "DevN": sd_raw["n"], "DevEV": sd_raw["ev_r"], "DevEx1": sd_raw["ex1_ev"], "DevPF": sd_raw["pf"],
            "LkbN": sl_raw["n"], "LkbEV": sl_raw["ev_r"], "LkbEx1": sl_raw["ex1_ev"], "LkbPF": sl_raw["pf"],
        })

        X_d = d_sub[FEATS_V2].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X_l = l_sub[FEATS_V2].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        y_cls = (d_sub["net_r"].to_numpy(float) > 0.0).astype(int)
        y_reg = np.clip(d_sub["net_r"].to_numpy(float), -1.5, 2.5)

        ud = sorted(d_sub["trading_day"].unique())
        bounds = np.linspace(0, len(ud), 8, dtype=int)

        for mname, task, make_fn in [
            ("LogReg_C0.01", "clf", lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=500, class_weight="balanced"))])),
            ("Ridge_A500", "reg", lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()), ("reg", Ridge(alpha=500.0))])),
        ]:
            oof = np.full(len(d_sub), np.nan)
            for f in range(1, 7):
                tr_m = d_sub["trading_day"].isin(set(ud[:max(1, bounds[f] - 1)])).to_numpy()
                va_m = d_sub["trading_day"].isin(set(ud[bounds[f]:bounds[f + 1]])).to_numpy()
                if tr_m.sum() < 80 or va_m.sum() == 0 or len(np.unique(y_cls[tr_m])) < 2:
                    continue
                p = make_fn()
                if task == "clf":
                    p.fit(X_d.loc[tr_m], y_cls[tr_m])
                    oof[va_m] = p.predict_proba(X_d.loc[va_m])[:, 1]
                else:
                    p.fit(X_d.loc[tr_m], y_reg[tr_m])
                    oof[va_m] = p.predict(X_d.loc[va_m])

            v_oof = np.isfinite(oof)
            if v_oof.sum() < 30:
                continue
            fp = make_fn()
            if task == "clf":
                fp.fit(X_d, y_cls)
                p_lkb = fp.predict_proba(X_l)[:, 1]
            else:
                fp.fit(X_d, y_reg)
                p_lkb = fp.predict(X_l)

            for qlbl, q in [("p80", 0.80), ("p85", 0.85)]:
                thr = float(np.nanquantile(oof[v_oof], q))
                sd = stats_with_extop1(d_sub[v_oof & (oof >= thr)])
                sl = stats_with_extop1(l_sub[p_lkb >= thr])
                c_rows.append({
                    "Candidate": label, "Model": mname, "Tier": qlbl,
                    "DevN": sd["n"], "DevEV": sd["ev_r"], "DevEx1": sd["ex1_ev"], "DevPF": sd["pf"],
                    "LkbN": sl["n"], "LkbEV": sl["ev_r"], "LkbEx1": sl["ex1_ev"], "LkbPF": sl["pf"],
                })

    print(pd.DataFrame(c_rows).to_string(index=False))


def main() -> None:
    part_a_live_audit()
    part_b_and_c_offline()


if __name__ == "__main__":
    main()
