r"""
Feruza Pillar 3D — Closing Phase 1–2 Research Deltas vs. `long_pb_build.pdf`
=============================================================================

Closes the exact 3 research deltas identified against `long_pb_build.pdf`:
  1. Delta #1 (Phase 1): Test `dlt_5s >= +0.10` on the direct 1m EMA9 mirror
     (`bull_stack | is_transition_bull`, `c > o`, `l <= ema9_1m + 0.15*atr`,
     `c >= ema9_1m - 0.05*atr`, 06:00-16:00 ET, 180s cooldown).
  2. Delta #2 (Phase 2.1): Label and train directly on `+2s` entry latency
     with `0.50 pt` (2-tick) slippage across `0.75/0.75`, `0.75/1.0`,
     `1.0/1.0`, `1.0/1.5`, `1.0/2.0` (and `1.5/2.5`).
  3. Delta #3 (Phase 2.2): Use `SimpleImputer -> RobustScaler -> LogisticRegression`
     (vs. `StandardScaler` and shallow regularized `LightGBM`), evaluating exact
     PDF promotion thresholds `thr_alert = p75` and `thr_a_plus = p85` plus
     week-by-week & day-level spread on BOTH the direct mirror (`dlt_5s >= +0.10`)
     and our Dev-winning `L4_1s_EMA9_5m_Dip (1.5/2.5 ATR, CORE_LEVELS_39)`.

Usage:
  python research_long_ema9_phase2_deltas.py
"""

from pathlib import Path
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from research_long_ema9_pb_1s import ML_COLS as MIRROR_COLS
from research_long_ema9_pb_1s import build_1m_bull_context, to_unix_seconds
from validate_long_ema9_lockbox import CORE_LEVELS_39

warnings.filterwarnings("ignore")

FRICTION_2T = 0.50
HORIZON_SEC_20M = 1200
COOLDOWN_SEC = 180

PDF_GEOMS = [
    ("0.75/0.75", 0.75, 0.75, 1200),
    ("0.75/1.0", 0.75, 1.0, 1200),
    ("1.0/1.0", 1.0, 1.0, 1200),
    ("1.0/1.5", 1.0, 1.5, 1200),
    ("1.0/2.0", 1.0, 2.0, 1200),
    ("1.5/2.5", 1.5, 2.5, 1800),
]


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


def resolve_2s_2tick(
    i_trig: int,
    c: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    ts_sec: np.ndarray,
    atr: float,
) -> dict[str, float] | None:
    r"""Label long trigger directly at +2s entry latency with 0.50 pt (2-tick) slippage."""
    n = len(c)
    if atr <= 0.25 or i_trig >= n - 2:
        return None
    i_ent = int(np.searchsorted(ts_sec, ts_sec[i_trig] + 2, side="left"))
    if i_ent >= n - 1 or (ts_sec[i_ent] - ts_sec[i_trig]) > 17:
        return None

    entry = float(c[i_ent])
    out: dict[str, float] = {}
    j_cache: dict[int, int] = {}

    for gname, s_atr, t_atr, h_sec in PDF_GEOMS:
        if h_sec not in j_cache:
            j_cache[h_sec] = int(np.searchsorted(ts_sec, ts_sec[i_ent] + h_sec, side="right"))
        j_end = j_cache[h_sec]
        if j_end <= i_ent + 1:
            out[gname] = np.nan
            continue
        risk = s_atr * atr
        reward = t_atr * atr
        fut_h = h[i_ent + 1:j_end]
        fut_l = l[i_ent + 1:j_end]
        last_c = float(c[j_end - 1])

        sl_hits = np.flatnonzero(fut_l <= entry - risk)
        tp_hits = np.flatnonzero(fut_h >= entry + reward)
        sl_i = int(sl_hits[0]) if len(sl_hits) else 999999
        tp_i = int(tp_hits[0]) if len(tp_hits) else 999999

        if sl_i == 999999 and tp_i == 999999:
            pnl = last_c - entry
        elif sl_i <= tp_i:
            pnl = -risk
        else:
            pnl = reward
        out[gname] = (pnl - FRICTION_2T) / risk

    if not np.isfinite(out.get("1.0/1.5", np.nan)):
        return None
    return out


def make_model(kind: str):
    if kind == "RobustLogReg":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", RobustScaler()),
            ("clf", LogisticRegression(C=0.02, max_iter=500, class_weight="balanced")),
        ])
    if kind == "StdLogReg":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.02, max_iter=500, class_weight="balanced")),
        ])
    if kind == "LGBM_Clf":
        return lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=35, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=10.0,
            class_weight="balanced", random_state=42, verbose=-1, n_jobs=1,
        )
    raise ValueError(kind)


def run_dev_lkb_eval(
    df: pd.DataFrame,
    feat_cols: list[str],
    train_r_col: str,
    eval_r_col: str,
    stop_atr: float,
    model_kind: str,
    dev_days: set[str],
    lkb_days: set[str],
    label: str,
    show_spread: bool = False,
) -> None:
    sub = df.dropna(subset=[train_r_col, eval_r_col]).reset_index(drop=True)
    d_sub = sub[sub["tday"].isin(dev_days)].reset_index(drop=True)
    l_sub = sub[sub["tday"].isin(lkb_days)].reset_index(drop=True)

    X_d = d_sub[feat_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_l = l_sub[feat_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y_d = (d_sub[train_r_col].to_numpy(float) > 0.0).astype(int)

    udays = sorted(d_sub["tday"].unique())
    bounds = np.linspace(0, len(udays), 7, dtype=int)
    oof = np.full(len(d_sub), np.nan)
    fids = np.full(len(d_sub), -1, dtype=int)

    for f in range(1, 6):
        tr_m = d_sub["tday"].isin(set(udays[:max(1, bounds[f] - 1)])).values
        va_m = d_sub["tday"].isin(set(udays[bounds[f]:bounds[f + 1]])).values
        if tr_m.sum() < 50 or va_m.sum() == 0 or len(np.unique(y_d[tr_m])) < 2:
            continue
        m = make_model(model_kind)
        m.fit(X_d.loc[tr_m], y_d[tr_m])
        oof[va_m] = m.predict_proba(X_d.loc[va_m])[:, 1]
        fids[va_m] = f

    final_m = make_model(model_kind)
    final_m.fit(X_d, y_d)
    lkb_p = final_m.predict_proba(X_l)[:, 1]

    valid = np.isfinite(oof)
    rows = []
    for tier, q in [("All (Raw)", 0.0), ("ALERT (p75)", 0.75), ("p80", 0.80), ("A+ (p85)", 0.85)]:
        thr = -1.0 if q == 0.0 else float(np.nanquantile(oof[valid], q))
        dm = valid & (oof >= thr)
        lm = lkb_p >= thr
        ds = summarize(d_sub.loc[dm, eval_r_col].to_numpy(float), stop_atr)
        ls = summarize(l_sub.loc[lm, eval_r_col].to_numpy(float), stop_atr)
        pos_f = sum(1 for f in range(1, 6) if (dm & (fids == f)).sum() >= 3 and np.nanmean(d_sub.loc[dm & (fids == f), eval_r_col]) > 0)
        tot_f = sum(1 for f in range(1, 6) if (dm & (fids == f)).sum() >= 3)

        # Lockbox active days & top-1-day share
        if lm.sum() > 0:
            by_day = l_sub.loc[lm].groupby("tday")[eval_r_col].sum()
            n_days = len(by_day)
            g_days = int((by_day > 0).sum())
            top1_share = f"{(by_day.max() / by_day.sum()):.0%}" if by_day.sum() > 0 else "n/a"
            spread_s = f"{g_days}/{n_days}d (top1={top1_share})"
        else:
            spread_s = "0d"

        rows.append({
            "Tier": tier,
            "Dev_N": ds["n"], "Dev_Win%": ds["win"], "Dev_EV_R": ds["ev_r"], "Dev_TotATR": ds["tot_atr"], "DevFolds": f"{pos_f}/{tot_f}",
            "Lkb_N": ls["n"], "Lkb_Win%": ls["win"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"],
            "Lkb_EV_ATR": ls["ev_atr"], "Lkb_TotATR": ls["tot_atr"], "Lkb_Spread": spread_s,
        })

    print(f"\n--- {label} ---")
    print(pd.DataFrame(rows).to_string(index=False))

    if show_spread:
        for tier, q in [("ALERT (p75)", 0.75), ("A+ (p85)", 0.85)]:
            thr = float(np.nanquantile(oof[valid], q))
            ls = l_sub.loc[lkb_p >= thr].copy()
            if ls.empty:
                continue
            ls["week"] = pd.to_datetime(ls["tday"]).dt.isocalendar().week.astype(int)
            wk = ls.groupby("week")[eval_r_col].agg(n="count", win=lambda s: round(100 * (s > 0).mean(), 1), ev_r="mean", tot_r="sum")
            print(f"  Weekly Lockbox ({tier}):")
            for w, r in wk.iterrows():
                print(f"    W{int(w):02d}: N={int(r['n']):2d} | Win%={r['win']:5.1f} | EV_R={r['ev_r']:+.3f} | TotR={r['tot_r']:+.2f}")


def run_part1_mirror_dlt010(data_dir: Path) -> None:
    print("=" * 130)
    print("PART 1 (DELTA #1 + #2 + #3): DIRECT 1m EMA9 MIRROR WITH dlt_5s >= +0.10, +2s LATENCY, 0.50pt SLIPPAGE, RobustScaler")
    print("=" * 130)
    df_lvl = build_1m_bull_context(data_dir)

    use_cols = ["sec_end_et", "trading_day", "o", "h", "l", "c", "buy_v", "sell_v", "large_ntr"]
    df_1s = pd.read_parquet(data_dir / "NQ_1s_micro.parquet", columns=use_cols)
    ts1 = pd.DatetimeIndex(pd.to_datetime(df_1s["sec_end_et"]))
    ts1 = ts1.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT") if ts1.tz is None else ts1.tz_convert("America/New_York")
    df_1s["sec_end_et"] = ts1
    df_1s = df_1s[~df_1s["sec_end_et"].isna()]
    hhmm = df_1s["sec_end_et"].dt.hour * 100 + df_1s["sec_end_et"].dt.minute
    df_1s = df_1s[(hhmm >= 555) & (hhmm <= 1625)].sort_values("sec_end_et")
    df_lvl["bar_end_et"] = df_lvl["bar_end_et"].astype(df_1s["sec_end_et"].dtype)

    events = []
    for _, grp in df_1s.groupby("trading_day", sort=True):
        if len(grp) < 120:
            continue
        grp = grp.sort_values("sec_end_et").reset_index(drop=True)
        lvl_slice = df_lvl[(df_lvl["bar_end_et"] >= grp["sec_end_et"].iloc[0] - pd.Timedelta(minutes=5)) &
                           (df_lvl["bar_end_et"] <= grp["sec_end_et"].iloc[-1])]
        if lvl_slice.empty:
            continue
        m = pd.merge_asof(
            grp, lvl_slice, left_on="sec_end_et", right_on="bar_end_et",
            direction="backward", allow_exact_matches=False, tolerance=pd.Timedelta(minutes=3),
        ).dropna(subset=["atr_14", "ema9_1m", "es_dist_ema9_5m"]).reset_index(drop=True)
        if len(m) < 60:
            continue

        dlt = (m["buy_v"].values - m["sell_v"].values).astype(np.float64)
        tot = (m["buy_v"].values + m["sell_v"].values).astype(np.float64)
        lrg = m["large_ntr"].values.astype(np.float64)

        # Wall-clock time-based rolling ("5s"/"15s"/"60s") matching Live1sSpecialistEngine deque
        idx_1s = pd.DatetimeIndex(m["sec_end_et"])
        s_dlt = pd.Series(dlt, index=idx_1s)
        s_tot = pd.Series(tot, index=idx_1s)
        s_lrg = pd.Series(lrg, index=idx_1s)
        dlt_5s = (s_dlt.rolling("5s").sum() / s_tot.rolling("5s").sum().replace(0, np.nan)).fillna(0.0).to_numpy()
        dlt_15s = (s_dlt.rolling("15s").sum() / s_tot.rolling("15s").sum().replace(0, np.nan)).fillna(0.0).to_numpy()
        dlt_60s = (s_dlt.rolling("60s").sum() / s_tot.rolling("60s").sum().replace(0, np.nan)).fillna(0.0).to_numpy()
        lrg_15s = s_lrg.rolling("15s").sum().to_numpy()

        o, h, l, c = m["o"].values, m["h"].values, m["l"].values, m["c"].values
        atr, ema9 = m["atr_14"].values, m["ema9_1m"].values
        ts_sec = to_unix_seconds(m["sec_end_et"])
        hhmm_m = (m["sec_end_et"].dt.hour * 100 + m["sec_end_et"].dt.minute).values
        in_win = (hhmm_m >= 600) & (hhmm_m <= 1600)
        is_comb = (m["bull_stack"].values == 1) | (m["is_transition_bull"].values == 1)
        tday_str = (m["sec_end_et"].iloc[0] + pd.Timedelta(hours=6)).strftime("%Y-%m-%d")

        # Exact PDF Phase 1 trigger with relaxed dlt_5s >= +0.10
        mask = in_win & is_comb & (l <= ema9 + 0.15 * atr) & (c >= ema9 - 0.05 * atr) & (dlt_5s >= 0.10) & (c > o)
        last_sec = -1
        for i in np.flatnonzero(mask):
            if last_sec > 0 and (ts_sec[i] - last_sec) < COOLDOWN_SEC:
                continue
            res = resolve_2s_2tick(int(i), c, h, l, ts_sec, float(atr[i]))
            if res is None:
                continue
            last_sec = int(ts_sec[i])
            row_m = m.iloc[i]
            events.append({
                "tday": tday_str,
                "dlt_5s": float(dlt_5s[i]), "dlt_15s": float(dlt_15s[i]),
                "dlt_60s": float(dlt_60s[i]), "lrg_15s": float(lrg_15s[i]),
                "atr_14": float(atr[i]),
                **{col: float(row_m[col]) for col in MIRROR_COLS if col not in ("dlt_5s", "dlt_15s", "dlt_60s", "lrg_15s", "atr_14")},
                **res,
            })

    ev = pd.DataFrame(events)
    all_days = sorted(ev["tday"].unique())
    split = int(len(all_days) * 0.75)
    dev_days, lkb_days = set(all_days[:split]), set(all_days[split:])
    print(f"[dlt_5s >= +0.10] {len(ev):,} events | Dev={len(dev_days)}d, Lockbox={len(lkb_days)}d")

    # Raw grid across all PDF geometries (+2s, 0.50pt)
    g_rows = []
    for gname, s_atr, _, _ in PDF_GEOMS:
        ds = summarize(ev.loc[ev["tday"].isin(dev_days), gname].to_numpy(float), s_atr)
        ls = summarize(ev.loc[ev["tday"].isin(lkb_days), gname].to_numpy(float), s_atr)
        g_rows.append({
            "Geom": gname,
            "Dev_N": ds["n"], "Dev_Win%": ds["win"], "Dev_EV_R": ds["ev_r"], "Dev_EV_ATR": ds["ev_atr"], "Dev_TotATR": ds["tot_atr"],
            "Lkb_N": ls["n"], "Lkb_Win%": ls["win"], "Lkb_EV_R": ls["ev_r"], "Lkb_PF": ls["pf"], "Lkb_EV_ATR": ls["ev_atr"], "Lkb_TotATR": ls["tot_atr"],
        })
    print("\nRaw +2s / 0.50pt Grid (dlt_5s >= +0.10):")
    print(pd.DataFrame(g_rows).to_string(index=False))

    # ML models trained directly on +2s / 0.50pt labels with RobustScaler & LightGBM
    for gname, s_atr in (("1.0/1.5", 1.0), ("1.0/2.0", 1.0), ("1.5/2.5", 1.5)):
        for mkind in ("RobustLogReg", "LGBM_Clf"):
            run_dev_lkb_eval(
                ev, MIRROR_COLS, gname, gname, s_atr, mkind, dev_days, lkb_days,
                f"Direct Mirror (dlt>=+0.10) | {gname} ATR | {mkind} (trained on +2s/0.50pt)",
            )


def run_part2_candidate1_deltas(data_dir: Path) -> None:
    print("\n" + "=" * 130)
    print("PART 2 (DELTA #2 + #3): CANDIDATE #1 (1s 5m-EMA9 Dip, 1.5/2.5 ATR, CORE_LEVELS_39)")
    print("Comparing StandardScaler vs RobustScaler vs LGBM_Clf & +0s vs +2s/0.50pt training labels")
    print("=" * 130)

    df = pd.read_parquet(data_dir / "long_ema9_search_events.parquet")
    sub = df[df["trigger"] == "L4_1s_EMA9_5m_Dip"].dropna(subset=["1.5/2.5", "1.5/2.5_+2s"]).reset_index(drop=True)

    # Convert stored 0.75-pt (3-tick) Net R to exact 0.50-pt (2-tick) Net R
    adj_2t = 0.25 / (1.5 * sub["atr_14"].clip(lower=0.25).to_numpy(float))
    sub["r0_2t"] = sub["1.5/2.5"].to_numpy(float) + adj_2t
    sub["r2_2t"] = sub["1.5/2.5_+2s"].to_numpy(float) + adj_2t

    all_days = sorted(df["tday"].unique())
    split = int(len(all_days) * 0.75)
    dev_days, lkb_days = set(all_days[:split]), set(all_days[split:])

    # Evaluate all 4 exact ablations on +2s / 0.50pt outcome
    run_dev_lkb_eval(
        sub, CORE_LEVELS_39, "r0_2t", "r2_2t", 1.5, "StdLogReg", dev_days, lkb_days,
        "(A) Baseline: StdLogReg trained on +0s/2t -> eval +2s/2t",
        show_spread=False,
    )
    run_dev_lkb_eval(
        sub, CORE_LEVELS_39, "r0_2t", "r2_2t", 1.5, "RobustLogReg", dev_days, lkb_days,
        "(B) Delta #3: RobustLogReg trained on +0s/2t -> eval +2s/2t",
        show_spread=True,
    )
    run_dev_lkb_eval(
        sub, CORE_LEVELS_39, "r2_2t", "r2_2t", 1.5, "RobustLogReg", dev_days, lkb_days,
        "(C) Exact PDF Spec: RobustLogReg trained directly on +2s/2t -> eval +2s/2t",
        show_spread=True,
    )
    run_dev_lkb_eval(
        sub, CORE_LEVELS_39, "r2_2t", "r2_2t", 1.5, "LGBM_Clf", dev_days, lkb_days,
        "(D) Benchmark: LGBM_Clf trained directly on +2s/2t -> eval +2s/2t",
        show_spread=False,
    )


def main():
    pd.set_option("display.width", 220)
    data_dir = Path("data")
    run_part1_mirror_dlt010(data_dir)
    run_part2_candidate1_deltas(data_dir)


if __name__ == "__main__":
    main()
