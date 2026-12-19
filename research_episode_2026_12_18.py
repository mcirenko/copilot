r"""
Research Study: 2026-12-18 Voice Journal Episodes (Dev vs. 31-Day Lockbox, 261 Days)
====================================================================================

Tests all 4 quantitative hypotheses raised by the user's three 2026-12-18 episodes:

  H1 (Episode 1 — 09:10 ET):
    Short Trend Ride & Scale-In off `2m EMA 9` / `1m EMA 20` (wick peek without closing
    above either EMA) after `5m EMA 9` crosses below `5m SMA 54` (exiting the 5m chop zone),
    comparing:
      - Fixed stops/targets (`1.0/2.0`, `1.5/2.5`, `1.5/3.0` over 45–60m)
      - VWAP-targeted exits (when above VWAP with room >= 1.5 ATR)
      - Trailing-EMA close-break exits (`close > 2m EMA 9`, `close > 1m EMA 20`, `close > 2m EMA 20`)

  H2 (Episode 2 — 09:20 ET):
    VWAP Standard Deviation Band Width (`vwap_std` in points & in ATRs):
    How does `vwap_std` (<70 pts, 70-120 pts, >120 pts) affect:
      (a) Level-to-level continuation (`VWAP -> ±1σ`, `±1σ -> ±2σ`)
      (b) Trend rides (H1 shorts & H3 longs)
      (c) Mean-reversion fades (does narrow `vwap_std` make fades dangerous?)

  H3 (Episode 3 — 09:29 ET):
    Structural Long Breakout -> Swing-Pivot Retest & Hold (45–60m horizon):
      - Price breaks above a prior 20-bar / 30-bar swing high pivot (or +1σ VWAP),
        stays in bull structure, pulls back to wick-test the pivot + `1m EMA 20` / `2m EMA 9`
        without closing below, and resumes higher.
      - Tests both fixed targets (`1.5/2.5`, `1.5/3.0`, `2.0/4.0` ATR) and trailing-EMA exits!

  H4 (Episodes 1 & 3 — Exit Mechanics):
    Fixed Target vs. Trailing EMA Close-Break (`1m EMA 20`, `2m EMA 9`, `2m EMA 20`,
    and Hybrid `50% @ +1.5R + 50% Trailing 2m EMA 9`) on 45–60m trend rides.

Strict Quant Discipline (AGENTS.md §4):
  - Dev = first 230 trading days (2025-11-24..2026-10-15)
  - Lockbox = untouched 31 trading days (2026-10-16..2026-11-27)
  - Zero lookahead; conservative same-bar SL tie-break; 0.50 pt (2-tick) slippage.
  - Reports N, WR%, EV(R), PF, EV(ATR), TotATR, AvgPts, and Top-1 Day concentration.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from intraday_levels import add_intraday_level_columns
from train_regime_v2 import engineer_features, load_and_join_data

warnings.filterwarnings("ignore")

SLIPPAGE_PTS = 0.50


def eval_exit_paths(
    df: pd.DataFrame,
    indices: np.ndarray,
    side: str,
    stop_atr: float = 1.5,
    tgt_atr: float = 3.0,
    horizon_bars: int = 60,
    exit_mode: str = "fixed",
    trail_col: str | None = None,
    min_bars_before_trail: int = 3,
) -> pd.DataFrame:
    r"""
    Evaluate conservative bar-by-bar outcomes starting strictly AFTER bar `i`.
    exit_mode:
      - 'fixed': SL = stop_atr, TP = tgt_atr, Timeout = horizon_bars
      - 'vwap':  SL = stop_atr, TP = current bar's Globex VWAP (when favorable), Timeout = horizon_bars
      - 'trail': SL = stop_atr, exit at bar close when close breaks `trail_col`
                 (after >= `min_bars_before_trail` bars), Timeout = horizon_bars
      - 'hybrid': 50% fixed @ +1.5R (moves runner SL to BE), 50% trails `trail_col` up to horizon_bars
    """
    n = len(df)
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    atr = np.maximum(df["atr_14"].to_numpy(dtype=np.float64), 0.25)
    vwap = df["vwap"].to_numpy(dtype=np.float64)
    tday = df["trading_day"].to_numpy()
    trail = df[trail_col].to_numpy(dtype=np.float64) if trail_col else None
    is_long = side.upper() == "LONG"

    rows = []
    for i in indices:
        if i >= n - 1 or not np.isfinite(c[i]) or not np.isfinite(atr[i]):
            continue
        day_i = tday[i]
        entry = c[i]
        stop_dist = max(stop_atr * atr[i], 0.25)
        friction_r = SLIPPAGE_PTS / stop_dist
        stop_px = entry - stop_dist if is_long else entry + stop_dist
        tgt_px = entry + tgt_atr * atr[i] if is_long else entry - tgt_atr * atr[i]
        tp1_px = entry + 1.5 * stop_dist if is_long else entry - 1.5 * stop_dist

        net_r = np.nan
        net_pts = np.nan
        mfe_atr = 0.0
        bars_held = 0
        tp1_hit = False
        last_j = i

        for step in range(1, horizon_bars + 1):
            j = i + step
            if j >= n or tday[j] != day_i:
                break
            last_j = j
            bars_held = step

            up = (h[j] - entry) if is_long else (entry - l[j])
            if up / atr[i] > mfe_atr:
                mfe_atr = up / atr[i]

            if exit_mode == "fixed":
                sl_hit = (l[j] <= stop_px) if is_long else (h[j] >= stop_px)
                tp_hit = (h[j] >= tgt_px) if is_long else (l[j] <= tgt_px)
                if sl_hit:
                    net_r = -1.0 - friction_r
                    net_pts = -stop_dist - SLIPPAGE_PTS
                    break
                if tp_hit:
                    net_r = (tgt_atr / stop_atr) - friction_r
                    net_pts = (tgt_atr * atr[i]) - SLIPPAGE_PTS
                    break

            elif exit_mode == "vwap":
                v_tgt = vwap[j]
                sl_hit = (l[j] <= stop_px) if is_long else (h[j] >= stop_px)
                tp_hit = (h[j] >= v_tgt and v_tgt > entry) if is_long else (l[j] <= v_tgt and v_tgt < entry)
                if sl_hit:
                    net_r = -1.0 - friction_r
                    net_pts = -stop_dist - SLIPPAGE_PTS
                    break
                if tp_hit:
                    raw = (v_tgt - entry) if is_long else (entry - v_tgt)
                    net_pts = raw - SLIPPAGE_PTS
                    net_r = (raw / stop_dist) - friction_r
                    break

            elif exit_mode == "trail":
                assert trail is not None
                sl_hit = (l[j] <= stop_px) if is_long else (h[j] >= stop_px)
                if sl_hit:
                    net_r = -1.0 - friction_r
                    net_pts = -stop_dist - SLIPPAGE_PTS
                    break
                if step >= min_bars_before_trail and np.isfinite(trail[j]):
                    broke = (c[j] < trail[j]) if is_long else (c[j] > trail[j])
                    if broke:
                        raw = (c[j] - entry) if is_long else (entry - c[j])
                        net_pts = raw - SLIPPAGE_PTS
                        net_r = (raw / stop_dist) - friction_r
                        break

            elif exit_mode == "hybrid":
                assert trail is not None
                if not tp1_hit:
                    sl_hit = (l[j] <= stop_px) if is_long else (h[j] >= stop_px)
                    if sl_hit:
                        net_r = -1.0 - friction_r
                        net_pts = -stop_dist - SLIPPAGE_PTS
                        break
                    hit1 = (h[j] >= tp1_px) if is_long else (l[j] <= tp1_px)
                    if hit1:
                        tp1_hit = True
                else:
                    # Runner has BE stop + EMA close-break trail
                    be_hit = (l[j] <= entry) if is_long else (h[j] >= entry)
                    if be_hit:
                        net_r = 0.5 * (1.5 - friction_r) + 0.5 * (0.0 - friction_r)
                        net_pts = 0.5 * (1.5 * stop_dist - SLIPPAGE_PTS) + 0.5 * (-SLIPPAGE_PTS)
                        break
                    if np.isfinite(trail[j]):
                        broke = (c[j] < trail[j]) if is_long else (c[j] > trail[j])
                        if broke:
                            raw = (c[j] - entry) if is_long else (entry - c[j])
                            net_r = 0.5 * (1.5 - friction_r) + 0.5 * ((raw / stop_dist) - friction_r)
                            net_pts = 0.5 * (1.5 * stop_dist - SLIPPAGE_PTS) + 0.5 * (raw - SLIPPAGE_PTS)
                            break

        if not np.isfinite(net_r) and last_j > i:
            raw = (c[last_j] - entry) if is_long else (entry - c[last_j])
            if exit_mode == "hybrid" and tp1_hit:
                net_r = 0.5 * (1.5 - friction_r) + 0.5 * ((raw / stop_dist) - friction_r)
                net_pts = 0.5 * (1.5 * stop_dist - SLIPPAGE_PTS) + 0.5 * (raw - SLIPPAGE_PTS)
            else:
                net_pts = raw - SLIPPAGE_PTS
                net_r = (raw / stop_dist) - friction_r

        if np.isfinite(net_r):
            rows.append({
                "idx": int(i),
                "trading_day": day_i,
                "net_r": float(net_r),
                "net_pts": float(net_pts),
                "atr_r": float(net_r * stop_atr),
                "mfe_atr": float(mfe_atr),
                "bars_held": int(bars_held),
            })

    return pd.DataFrame(rows)


def dedup_indices(mask: np.ndarray, cooldown: int = 15) -> np.ndarray:
    idxs = np.flatnonzero(mask)
    out = []
    last = -9999
    for idx in idxs:
        if idx - last >= cooldown:
            out.append(idx)
            last = idx
    return np.asarray(out, dtype=np.int64)


def summarize(res: pd.DataFrame, days_set: set[str]) -> dict[str, float]:
    sub = res[res["trading_day"].isin(days_set)]
    n = len(sub)
    if n == 0:
        return {"n": 0, "wr": np.nan, "ev_r": np.nan, "pf": np.nan, "tot_atr": 0.0, "avg_p": np.nan, "mfe": np.nan, "top1": np.nan}
    r = sub["net_r"].to_numpy(float)
    gw, gl = r[r > 0].sum(), -r[r < 0].sum()
    tot_r = float(r.sum())
    ds = sub.groupby("trading_day")["net_r"].sum()
    top1 = float(ds.max() / tot_r * 100.0) if (tot_r > 0 and len(ds) > 0) else np.nan
    return {
        "n": int(n),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "ev_r": round(float(r.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "tot_atr": round(float(sub["atr_r"].sum()), 1),
        "avg_p": round(float(sub["net_pts"].mean()), 2),
        "mfe": round(float(sub["mfe_atr"].mean()), 2),
        "top1": round(top1, 1) if np.isfinite(top1) else np.nan,
    }


def main() -> None:
    print("[0/4] Loading 261-day NQ/ES/YM dataset & adding 5m SMA54 + swing pivots + VWAP band width...")
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df = add_intraday_level_columns(df)

    # Compute 5m SMA 54 on full index BEFORE filtering time window (zero lookahead!)
    idx_df = df.set_index("bar_end_et")
    c5 = idx_df["close"].resample("5min", closed="right", label="right").last().dropna()
    sma54_5m = c5.rolling(54).mean().reindex(idx_df.index, method="ffill")
    df["sma54_5m"] = sma54_5m.values

    # Filter to active session 06:00-15:45 ET
    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df["mod"] = mod
    df = df[(mod >= 6 * 60) & (mod <= 15 * 60 + 45)].reset_index(drop=True)

    atr = df["atr_14"].clip(lower=0.25)
    df["vwap_std_atr"] = df["vwap_std"] / atr
    df["room_to_vwap_down_atr"] = (df["close"] - df["vwap"]) / atr
    df["room_to_vwap_up_atr"] = (df["vwap"] - df["close"]) / atr

    # 5m EMA9 vs SMA54 chop-zone exit features (Episode 1)
    df["ema9_5m_below_sma54"] = (df["ema9_5m"] < df["sma54_5m"]).astype(int)
    df["ema9_5m_above_sma54"] = (df["ema9_5m"] > df["sma54_5m"]).astype(int)
    df["fresh_5m_sma54_bear_cross"] = (
        (df["ema9_5m"] < df["sma54_5m"])
        & (df["ema9_5m"].shift(5) >= df["sma54_5m"].shift(5))
        & (df["close"] < df["sma54_5m"])
    ).astype(int)
    df["in_5m_sma54_chop"] = (
        (df["close"] >= np.minimum(df["ema9_5m"], df["sma54_5m"]))
        & (df["close"] <= np.maximum(df["ema9_5m"], df["sma54_5m"]))
    ).astype(int)

    # Prior swing pivots (strictly causal: highest high / lowest low of [t-35..t-10], i.e. a completed pivot!)
    df["pivot_hi_25"] = df["high"].shift(8).rolling(25).max()
    df["pivot_lo_25"] = df["low"].shift(8).rolling(25).min()
    # Did price break above pivot_hi_25 recently (within bars t-15..t-2)?
    df["broke_pivot_hi_recent"] = (
        (df["close"] > df["pivot_hi_25"] + 0.25 * atr).shift(2).rolling(14).max().fillna(0) >= 1
    ).astype(int)
    df["broke_pivot_lo_recent"] = (
        (df["close"] < df["pivot_lo_25"] - 0.25 * atr).shift(2).rolling(14).max().fillna(0) >= 1
    ).astype(int)

    udays = sorted(df["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])
    print(f"      Days: {len(udays)} | Dev: {len(dev_days)} | Lockbox: {len(lkb_days)}")

    # =========================================================================
    # STUDY 1 (Episode 1): Short Trend Ride off 2m EMA9 / 1m EMA20 + 5m SMA54
    # =========================================================================
    print("\n" + "=" * 95)
    print("STUDY 1 (Episode 1 — 09:10 ET): SHORT TREND RIDES (5m EMA9<SMA54 & 2m EMA9 / 1m EMA20 Pullbacks)")
    print("=" * 95)

    # Core 2m EMA9 + 1m EMA20 confluence bounce (wick peek into resistance without closing above either)
    pb_2m9_1m20_short = (
        (df["bear_stack"] == 1)
        & (df["high"] >= np.minimum(df["ema9_2m"], df["ema20_1m"]) - 0.15 * atr)
        & (df["close"] < df["ema9_2m"])
        & (df["close"] < df["ema20_1m"])
        & (df["close"] < df["open"])
        & (df["atr_14"] >= 8.0)
    )
    # Variant 1B: Plus out of 5m SMA54 chop (5m EMA9 < SMA54 & close < SMA54)
    pb_short_sma54 = pb_2m9_1m20_short & (df["ema9_5m_below_sma54"] == 1) & (df["close"] < df["sma54_5m"])
    # Variant 1C: Plus ABOVE VWAP with room >= 1.5 ATR down to VWAP (targeting VWAP!)
    pb_short_to_vwap = pb_2m9_1m20_short & (df["room_to_vwap_down_atr"] >= 1.5)
    # Variant 1D: Master Short initiation — Fresh 5m EMA9 < SMA54 cross + bear stack
    master_short_sma54 = (
        (df["bear_stack"] == 1)
        & (df["fresh_5m_sma54_bear_cross"] == 1)
        & (df["close"] < df["ema9_5m"])
        & (df["atr_14"] >= 8.0)
    )

    s1_tests = [
        ("S1A: 2m9/1m20 Bear PB — Fixed 1.0/2.0 (30m)", pb_2m9_1m20_short, 1.0, 2.0, 30, "fixed", None),
        ("S1B: 2m9/1m20 Bear PB — Fixed 1.5/3.0 (60m)", pb_2m9_1m20_short, 1.5, 3.0, 60, "fixed", None),
        ("S1C: 2m9/1m20 Bear PB — Trail 2m EMA9 (60m)", pb_2m9_1m20_short, 1.5, 3.0, 60, "trail", "ema9_2m"),
        ("S1D: 2m9/1m20 Bear PB — Trail 1m EMA20 (60m)", pb_2m9_1m20_short, 1.5, 3.0, 60, "trail", "ema20_1m"),
        ("S1E: 2m9/1m20 Bear PB — Trail 2m EMA20 (60m)", pb_2m9_1m20_short, 1.5, 3.0, 60, "trail", "ema20_2m"),
        ("S1F: 2m9/1m20 Bear PB — Hybrid 50%@1.5R + Trail 2m9", pb_2m9_1m20_short, 1.5, 3.0, 60, "hybrid", "ema9_2m"),
        ("S1G: + 5m EMA9<SMA54 — Fixed 1.5/3.0 (60m)", pb_short_sma54, 1.5, 3.0, 60, "fixed", None),
        ("S1H: + 5m EMA9<SMA54 — Trail 2m EMA9 (60m)", pb_short_sma54, 1.5, 3.0, 60, "trail", "ema9_2m"),
        ("S1I: + Above VWAP (>=1.5 ATR) — Target VWAP (60m)", pb_short_to_vwap, 1.5, 3.0, 60, "vwap", None),
        ("S1J: + Above VWAP (>=1.5 ATR) — Fixed 1.5/2.5 (45m)", pb_short_to_vwap, 1.5, 2.5, 45, "fixed", None),
        ("S1K: Master Short (Fresh 5m<SMA54) — Fixed 1.5/3.0", master_short_sma54, 1.5, 3.0, 60, "fixed", None),
        ("S1L: Master Short (Fresh 5m<SMA54) — Trail 2m EMA20", master_short_sma54, 1.5, 3.0, 60, "trail", "ema20_2m"),
    ]
    rows_s1 = []
    for name, mask, sl, tp, hor, mode, tcol in s1_tests:
        idxs = dedup_indices(mask.to_numpy(), cooldown=10)
        res = eval_exit_paths(df, idxs, "SHORT", stop_atr=sl, tgt_atr=tp, horizon_bars=hor, exit_mode=mode, trail_col=tcol)
        sd = summarize(res, dev_days)
        slk = summarize(res, lkb_days)
        rows_s1.append({
            "Setup": name,
            "DevN": sd["n"], "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevPF": sd["pf"], "DevTotATR": sd["tot_atr"],
            "LkbN": slk["n"], "LkbWR": slk["wr"], "LkbEV": slk["ev_r"], "LkbPF": slk["pf"], "LkbTotATR": slk["tot_atr"], "Top1%": slk["top1"],
        })
    print(pd.DataFrame(rows_s1).to_string(index=False))

    # =========================================================================
    # STUDY 2 (Episode 2): Narrow vs. Wide VWAP Std Dev Band Regime (`vwap_std`)
    # =========================================================================
    print("\n" + "=" * 95)
    print("STUDY 2 (Episode 2 — 09:20 ET): NARROW vs. WIDE VWAP BAND WIDTH (`vwap_std`)")
    print("=" * 95)

    # Check distribution of vwap_std in points across 06:00-15:45 ET
    qs = df["vwap_std"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(1).to_dict()
    print(f"      vwap_std quantiles (pts): {qs}")

    # Test A: Level-to-Level Breakout from +1σ VWAP (does crossing +1σ reach +2σ more cleanly when vwap_std is narrow?)
    cross_up_1s = (
        (df["vwap_z"].shift(1) < 1.0) & (df["vwap_z"] >= 1.0) & (df["close"] > df["open"]) & (df["atr_14"] >= 8.0)
    )
    # Test B: Level-to-Level Bounce off VWAP (pullback near VWAP in bull_stack -> ride toward +1σ / +2σ)
    bounce_vwap_long = (
        (df["low"] <= df["vwap"] + 0.5 * atr)
        & (df["low"] >= df["vwap"] - 0.5 * atr)
        & (df["close"] > df["vwap"])
        & (df["close"] > df["open"])
        & (df["atr_14"] >= 8.0)
    )
    # Test C: Short Fade at +1σ/+2σ VWAP (does narrow vwap_std hurt mean-reversion fades?)
    bar_rng = (df["high"] - df["low"]).clip(lower=0.25)
    upper_wick_ratio = (df["high"] - np.maximum(df["open"], df["close"])) / bar_rng
    fade_upper_vwap = (
        (df["vwap_z"] >= 1.0)
        & (df["close"] < df["open"])
        & (upper_wick_ratio >= 0.30)
        & (df["atr_14"] >= 8.0)
    )

    std_buckets = [
        ("Narrow (<70 pts)", lambda d: d["vwap_std"] < 70.0),
        ("Medium (70-130 pts)", lambda d: (d["vwap_std"] >= 70.0) & (d["vwap_std"] <= 130.0)),
        ("Wide (>130 pts)", lambda d: d["vwap_std"] > 130.0),
    ]

    for lbl, base_mask, side, sl, tp, hor in [
        ("A. Cross UP through +1σ VWAP (LONG 1.5/2.5, 45m)", cross_up_1s, "LONG", 1.5, 2.5, 45),
        ("B. Bounce UP off VWAP (LONG 1.5/2.5, 45m)", bounce_vwap_long, "LONG", 1.5, 2.5, 45),
        ("C. Short Fade >= +1σ VWAP (SHORT 1.5/2.0, 20m)", fade_upper_vwap, "SHORT", 1.5, 2.0, 20),
        ("D. Episode 1 Short Trend Ride (2m9/1m20, 1.5/3.0, 60m)", pb_2m9_1m20_short, "SHORT", 1.5, 3.0, 60),
    ]:
        print(f"\n  --- {lbl} ---")
        rows_s2 = []
        for bname, bfn in std_buckets:
            idxs = dedup_indices((base_mask & bfn(df)).to_numpy(), cooldown=15)
            res = eval_exit_paths(df, idxs, side, stop_atr=sl, tgt_atr=tp, horizon_bars=hor, exit_mode="fixed")
            sd = summarize(res, dev_days)
            slk = summarize(res, lkb_days)
            rows_s2.append({
                "VWAP_Band_Width": bname,
                "DevN": sd["n"], "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevPF": sd["pf"],
                "LkbN": slk["n"], "LkbWR": slk["wr"], "LkbEV": slk["ev_r"], "LkbPF": slk["pf"],
                "LkbTotATR": slk["tot_atr"], "LkbAvgP": slk["avg_p"],
            })
        print(pd.DataFrame(rows_s2).to_string(index=False))

    # =========================================================================
    # STUDY 3 (Episode 3): Long Structural Swing-Pivot Retest & 1m/2m EMA Ride
    # =========================================================================
    print("\n" + "=" * 95)
    print("STUDY 3 (Episode 3 — 09:29 ET): LONG SWING-PIVOT BREAK & RETEST-HOLD + LONG TREND RIDES (45-60m)")
    print("=" * 95)

    # 3A: Pivot Break & Retest-Hold (broke prior 25-bar pivot high, now wicks down near pivot or 1m EMA20/2m EMA9, closes ABOVE pivot & EMA9)
    pivot_retest_long = (
        (df["bull_stack"] == 1)
        & (df["broke_pivot_hi_recent"] == 1)
        & (df["low"] <= np.maximum(df["pivot_hi_25"], df["ema9_2m"]) + 0.25 * atr)
        & (df["close"] > df["pivot_hi_25"])
        & (df["close"] > df["ema9_1m"])
        & (df["atr_14"] >= 8.0)
    )
    # 3B: Symmetric Long Mirror of Episode 1 (2m EMA9 + 1m EMA20 bull pullback without closing below either)
    pb_2m9_1m20_long = (
        (df["bull_stack"] == 1)
        & (df["low"] <= np.maximum(df["ema9_2m"], df["ema20_1m"]) + 0.15 * atr)
        & (df["close"] > df["ema9_2m"])
        & (df["close"] > df["ema20_1m"])
        & (df["close"] > df["open"])
        & (df["atr_14"] >= 8.0)
    )
    # 3C: Fresh Bull Breakout (fresh 5m EMA9 > SMA54 + bull stack + above VWAP)
    master_long_sma54 = (
        (df["bull_stack"] == 1)
        & (df["ema9_5m"] > df["sma54_5m"])
        & (df["ema9_5m"].shift(5) <= df["sma54_5m"].shift(5))
        & (df["close"] > df["sma54_5m"])
        & (df["close"] > df["vwap"])
        & (df["atr_14"] >= 8.0)
    )
    # 3D: ONH / IBH Break-and-Hold Retest (structural breakout/retest from AGENTS.md §3)
    onh_retest_long = (
        np.isfinite(df["lvl_onh"])
        & (df["bull_stack"] == 1)
        & (df["close"].shift(2).rolling(15).max() > df["lvl_onh"] + 0.20 * atr)
        & (df["low"] <= df["lvl_onh"] + 0.35 * atr)
        & (df["close"] > df["lvl_onh"])
        & (df["close"] > df["open"])
        & (df["atr_14"] >= 8.0)
    )
    # 3E: Episode 3 + Narrow VWAP bands (< 85 pts) + VWAP reclaim/hold
    pivot_retest_narrow = pivot_retest_long & (df["vwap_std"] < 85.0)
    pb_long_narrow = pb_2m9_1m20_long & (df["vwap_std"] < 85.0) & (df["close"] > df["vwap"])

    s3_tests = [
        ("L3A: Pivot Break & Retest-Hold — Fixed 1.5/2.5 (45m)", pivot_retest_long, 1.5, 2.5, 45, "fixed", None),
        ("L3B: Pivot Break & Retest-Hold — Fixed 1.5/3.0 (60m)", pivot_retest_long, 1.5, 3.0, 60, "fixed", None),
        ("L3C: Pivot Break & Retest-Hold — Trail 2m EMA9 (60m)", pivot_retest_long, 1.5, 3.0, 60, "trail", "ema9_2m"),
        ("L3D: Pivot Break & Retest-Hold — Trail 1m EMA20 (60m)", pivot_retest_long, 1.5, 3.0, 60, "trail", "ema20_1m"),
        ("L3E: Pivot Break & Retest-Hold — Hybrid 50%@1.5R + 2m9", pivot_retest_long, 1.5, 3.0, 60, "hybrid", "ema9_2m"),
        ("L3F: Pivot Retest + Narrow VWAP (<85p) — Fixed 1.5/3.0", pivot_retest_narrow, 1.5, 3.0, 60, "fixed", None),
        ("L3G: 2m9/1m20 Bull PB — Fixed 1.5/3.0 (60m)", pb_2m9_1m20_long, 1.5, 3.0, 60, "fixed", None),
        ("L3H: 2m9/1m20 Bull PB — Trail 2m EMA9 (60m)", pb_2m9_1m20_long, 1.5, 3.0, 60, "trail", "ema9_2m"),
        ("L3I: 2m9/1m20 Bull PB — Hybrid 50%@1.5R + Trail 2m9", pb_2m9_1m20_long, 1.5, 3.0, 60, "hybrid", "ema9_2m"),
        ("L3J: 2m9/1m20 Bull PB + Narrow VWAP (<85p) — 1.5/3.0", pb_long_narrow, 1.5, 3.0, 60, "fixed", None),
        ("L3K: Master Long (Fresh 5m>SMA54 + >VWAP) — 1.5/3.0", master_long_sma54, 1.5, 3.0, 60, "fixed", None),
        ("L3L: Master Long (Fresh 5m>SMA54) — Trail 2m EMA20", master_long_sma54, 1.5, 3.0, 60, "trail", "ema20_2m"),
        ("L3M: ONH Break & Retest-Hold — Fixed 1.5/3.0 (60m)", onh_retest_long, 1.5, 3.0, 60, "fixed", None),
        ("L3N: ONH Break & Retest-Hold — Trail 2m EMA9 (60m)", onh_retest_long, 1.5, 3.0, 60, "trail", "ema9_2m"),
    ]
    rows_s3 = []
    for name, mask, sl, tp, hor, mode, tcol in s3_tests:
        idxs = dedup_indices(mask.to_numpy(), cooldown=10)
        res = eval_exit_paths(df, idxs, "LONG", stop_atr=sl, tgt_atr=tp, horizon_bars=hor, exit_mode=mode, trail_col=tcol)
        sd = summarize(res, dev_days)
        slk = summarize(res, lkb_days)
        rows_s3.append({
            "Setup": name,
            "DevN": sd["n"], "DevWR": sd["wr"], "DevEV": sd["ev_r"], "DevPF": sd["pf"], "DevTotATR": sd["tot_atr"],
            "LkbN": slk["n"], "LkbWR": slk["wr"], "LkbEV": slk["ev_r"], "LkbPF": slk["pf"], "LkbTotATR": slk["tot_atr"], "Top1%": slk["top1"],
        })
    print(pd.DataFrame(rows_s3).to_string(index=False))


if __name__ == "__main__":
    main()
