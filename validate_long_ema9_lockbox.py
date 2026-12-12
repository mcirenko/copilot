r"""
Feruza Pillar 3C — Single-Shot Untouched Lockbox Validation of Dev-Selected Long EMA9 Candidates
================================================================================================

Evaluates ONLY the 3 candidates pre-selected strictly on Dev chronological OOF
(`research_long_ema9_search.py` + `CORE_LEVELS_39`) against the untouched 31-day Lockbox
(`2026-10-16..2026-11-27`).

Reports BOTH 0.75-pt (3-tick, matching `short_ema9_pb_1s`) and 0.50-pt (2-tick,
`AGENTS.md` §4.3) friction, plus `+0s` and `+2s` latency, `EV(R)`, `EV(ATR)`, `TotATR`, and `PF`.

Usage:
  python validate_long_ema9_lockbox.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

CORE_LEVELS_39 = [
    "dlt_5s", "dlt_15s", "dlt_60s", "dlt_accel_5v15", "lrg_15s",
    "sec_lower_wick_atr", "atr_14", "atr_rel_30",
    "bars_in_bull_stack", "in_5m_sma54_chop", "sup_confluence",
    "ema_spread_1m_atr", "ema_spread_2m_atr", "ema_spread_5m_atr", "ema_spread_5m_chg5",
    "ema9_slope10_1m", "ema9_slope3_5m",
    "above_vwap", "vwap_z", "vwap_z_slope5", "rsi_14", "bear_rsi_div_recent", "er_10", "overlap_ratio_15",
    "dist_onh_atr", "dist_onl_atr", "dist_pdh_atr", "dist_pdl_atr", "above_onh", "above_pdh", "room_to_resistance_atr",
    "idx_align_5m", "es_dist_ema9_5m", "es_m_delta_ratio_5m", "ym_ema_spread_5m",
    "is_rth", "is_open_buffer", "is_lunch", "min_from_open",
]
assert len(CORE_LEVELS_39) == 39


def summarize(r_vals: np.ndarray, stop_atr: float) -> dict:
    r_vals = r_vals[np.isfinite(r_vals)]
    if len(r_vals) == 0:
        return {"n": 0, "win": np.nan, "ev_r": np.nan, "pf": np.nan, "ev_atr": np.nan, "tot_atr": 0.0}
    gw, gl = r_vals[r_vals > 0].sum(), -r_vals[r_vals < 0].sum()
    av = r_vals * stop_atr
    return {
        "n": int(len(r_vals)),
        "win": round(100.0 * (r_vals > 0).mean(), 1),
        "ev_r": round(float(r_vals.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "ev_atr": round(float(av.mean()), 4),
        "tot_atr": round(float(av.sum()), 2),
    }


def evaluate_candidate(
    df: pd.DataFrame,
    dev_days: set[str],
    lkb_days: set[str],
    title: str,
    trigger: str,
    gate_fn,
    geom: str,
    stop_atr: float,
    model_type: str,
) -> None:
    sub = df[df["trigger"] == trigger].copy()
    sub = sub[gate_fn(sub)].dropna(subset=[geom, f"{geom}_+2s"]).reset_index(drop=True)
    d_sub = sub[sub["tday"].isin(dev_days)].reset_index(drop=True)
    l_sub = sub[sub["tday"].isin(lkb_days)].reset_index(drop=True)

    X_dev = d_sub[CORE_LEVELS_39].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_lkb = l_sub[CORE_LEVELS_39].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y_dev_cls = (d_sub[geom].to_numpy(float) > 0).astype(int)
    y_dev_reg = np.clip(d_sub[geom].to_numpy(float), -1.5, 3.0)

    def _make():
        if model_type == "LogReg":
            return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.02, max_iter=500, class_weight="balanced"))]), "cls"
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler()), ("reg", Ridge(alpha=100.0))]), "reg"

    udays = sorted(d_sub["tday"].unique())
    bounds = np.linspace(0, len(udays), 7, dtype=int)
    oof = np.full(len(d_sub), np.nan)
    for f in range(1, 6):
        tr_m = d_sub["tday"].isin(set(udays[:max(1, bounds[f] - 1)])).values
        va_m = d_sub["tday"].isin(set(udays[bounds[f]:bounds[f + 1]])).values
        if tr_m.sum() < 60 or va_m.sum() == 0 or len(np.unique(y_dev_cls[tr_m])) < 2:
            continue
        m, kind = _make()
        if kind == "cls":
            m.fit(X_dev.loc[tr_m], y_dev_cls[tr_m])
            oof[va_m] = m.predict_proba(X_dev.loc[va_m])[:, 1]
        else:
            m.fit(X_dev.loc[tr_m], y_dev_reg[tr_m])
            oof[va_m] = m.predict(X_dev.loc[va_m])

    final_m, kind = _make()
    if kind == "cls":
        final_m.fit(X_dev, y_dev_cls)
        lkb_score = final_m.predict_proba(X_lkb)[:, 1]
        coefs = final_m.named_steps["clf"].coef_[0]
    else:
        final_m.fit(X_dev, y_dev_reg)
        lkb_score = final_m.predict(X_lkb)
        coefs = final_m.named_steps["reg"].coef_

    valid = np.isfinite(oof)
    # 2-tick (0.50 pt) adjustment relative to 3-tick (0.75 pt) stored Net R: +0.25 / (stop_atr * atr_14)
    d_adj = 0.25 / (stop_atr * d_sub["atr_14"].clip(lower=0.25).to_numpy(float))
    l_adj = 0.25 / (stop_atr * l_sub["atr_14"].clip(lower=0.25).to_numpy(float))

    print("\n" + "=" * 130)
    print(f"LOCKBOX VALIDATION: {title} ({geom} ATR | {model_type})")
    print("=" * 130)
    rows = []
    for tier, q in [("All (Raw)", 0.0), ("Top 25% (p75)", 0.75), ("Top 20% (p80)", 0.80), ("Top 15% (p85)", 0.85)]:
        thr = -1e9 if q == 0.0 else float(np.nanquantile(oof[valid], q))
        dm = valid & (oof >= thr)
        lm = lkb_score >= thr
        for delay_lbl, col in (("+0s", geom), ("+2s", f"{geom}_+2s")):
            ds = summarize(d_sub.loc[dm, col].to_numpy(float), stop_atr)
            ls = summarize(l_sub.loc[lm, col].to_numpy(float), stop_atr)
            ls_2t = summarize(l_sub.loc[lm, col].to_numpy(float) + l_adj[lm], stop_atr)
            rows.append({
                "Tier": tier, "Delay": delay_lbl,
                "Dev_N": ds["n"], "Dev_Win%": ds["win"], "Dev_EV_R": ds["ev_r"], "Dev_TotATR": ds["tot_atr"],
                "Lkb_N": ls["n"], "Lkb_Win%": ls["win"],
                "Lkb_EV_R(3t)": ls["ev_r"], "Lkb_PF(3t)": ls["pf"], "Lkb_EV_ATR(3t)": ls["ev_atr"], "Lkb_TotATR(3t)": ls["tot_atr"],
                "Lkb_EV_R(2t)": ls_2t["ev_r"], "Lkb_TotATR(2t)": ls_2t["tot_atr"],
            })
    print(pd.DataFrame(rows).to_string(index=False))

    order = np.argsort(np.abs(coefs))[::-1][:10]
    print("Top Drivers:", ", ".join(f"{CORE_LEVELS_39[k]} ({coefs[k]:+.3f})" for k in order))


def main():
    df = pd.read_parquet(Path("data/long_ema9_search_events.parquet"))
    all_days = sorted(df["tday"].unique())
    split = int(len(all_days) * 0.75)
    dev_days, lkb_days = set(all_days[:split]), set(all_days[split:])
    print(f"[Split] Dev: {len(dev_days)} days ({all_days[0]}..{all_days[split - 1]}) | "
          f"Untouched Lockbox: {len(lkb_days)} days ({all_days[split]}..{all_days[-1]})")

    pd.set_option("display.width", 220)

    evaluate_candidate(
        df, dev_days, lkb_days,
        "Candidate #1: 1s 5m-EMA9 Dip (All 06:00-16:00)",
        "L4_1s_EMA9_5m_Dip", lambda x: np.ones(len(x), dtype=bool),
        "1.5/2.5", 1.5, "LogReg",
    )
    evaluate_candidate(
        df, dev_days, lkb_days,
        "Candidate #2: 1s 5m-EMA9 Dip (Above VWAP)",
        "L4_1s_EMA9_5m_Dip", lambda x: x["above_vwap"] == 1,
        "1.5/2.5", 1.5, "LogReg",
    )
    evaluate_candidate(
        df, dev_days, lkb_days,
        "Candidate #3: 15s 1m-EMA9 Reclaim (RTH + Above VWAP)",
        "L5_15s_EMA9_Reclaim", lambda x: (x["is_rth"] == 1) & (x["above_vwap"] == 1),
        "1.5/2.5", 1.5, "Ridge",
    )


if __name__ == "__main__":
    main()
