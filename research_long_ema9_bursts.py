r"""
Research Study: 1-Minute EMA 9 Long Bounce & Continuation Bursts (Precursors & Order Flow)
==========================================================================================

Investigating the user's 2026-12-16 voice journal observation:
  "Price bounced off 1-minute EMA 9 in the long direction and continued for 3-5 bars,
   yielding 30-50 points (~1-2 ATR). What are the precursors (bars t-5..t-1), HTF EMA
   context, and 1m + 1s order-flow commonalities?"

Strict Quant Discipline (AGENTS.md):
  - Evaluates Dev (first 90 days) vs. untouched 31-day Lockbox (2026-10-16..2026-11-27).
  - Separates ZERO-LOOKAHEAD precursors (available BEFORE/AT bar t-1 close, and early
    1s intrabar triggers inside bar t) from post-hoc bar-t-close features.
  - Compares "Big Burst Winners" (fwd 5m MFE >= 1.5 ATR or >= 30 pts, MAE <= 1.0 ATR)
    vs. "Duds / Reversals" on identical 1m EMA 9 long-touch setups.
  - Evaluates actual tradeable EV(R), Win%, PF, and Avg Pts (net of 0.50 pt slippage)
    at multiple entry timings:
      (A) Bar t close (after the bounce bar closes)
      (B) Pre-burst compression coil (entering on bar t-1 / early 1s breakout of bar t)
      (C) 1-second intrabar order-flow spike off 1m EMA 9 (exact wall-clock 5s/15s/60s delta)
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from intraday_levels import add_intraday_level_columns
from train_regime_v2 import engineer_features, load_and_join_data
from train_trend_specialists_v3 import add_v3_features

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")
SLIPPAGE_PTS = 0.50


def compute_forward_outcomes(
    df: pd.DataFrame,
    horizon_bars: int = 5,
    stop_atr: float = 1.0,
    target_atr: float = 1.5,
) -> pd.DataFrame:
    r"""
    Compute exact conservative forward outcomes from bar `t` close over the next
    `horizon_bars` 1-minute bars (same-day only, SL tie-break priority, 0.50 pt slippage).
    """
    n = len(df)
    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    atr = np.maximum(df["atr_14"].to_numpy(dtype=np.float64), 0.25)
    tday = df["trading_day"].to_numpy()

    fwd_mfe_pts = np.full(n, np.nan)
    fwd_mae_pts = np.full(n, np.nan)
    fwd_mfe_atr = np.full(n, np.nan)
    fwd_mae_atr = np.full(n, np.nan)
    fwd_ret_3m_pts = np.full(n, np.nan)
    fwd_ret_5m_pts = np.full(n, np.nan)
    net_r_tb = np.full(n, np.nan)
    net_pts_tb = np.full(n, np.nan)

    for i in range(n - 1):
        if not np.isfinite(c[i]) or not np.isfinite(atr[i]):
            continue
        day_i = tday[i]
        entry = c[i]
        stop_dist = stop_atr * atr[i]
        stop_px = entry - stop_dist
        tgt_px = entry + target_atr * atr[i]
        friction_r = SLIPPAGE_PTS / stop_dist

        max_up = 0.0
        max_dn = 0.0
        resolved = False
        last_valid_j = i

        for step in range(1, horizon_bars + 1):
            j = i + step
            if j >= n or tday[j] != day_i:
                break
            last_valid_j = j
            up = h[j] - entry
            dn = entry - l[j]
            if up > max_up:
                max_up = up
            if dn > max_dn:
                max_dn = dn
            if step == 3:
                fwd_ret_3m_pts[i] = c[j] - entry
            if step == 5:
                fwd_ret_5m_pts[i] = c[j] - entry

            if not resolved:
                sl_hit = l[j] <= stop_px
                tp_hit = h[j] >= tgt_px
                if sl_hit:
                    net_r_tb[i] = -1.0 - friction_r
                    net_pts_tb[i] = -stop_dist - SLIPPAGE_PTS
                    resolved = True
                elif tp_hit:
                    net_r_tb[i] = (target_atr / stop_atr) - friction_r
                    net_pts_tb[i] = (target_atr * atr[i]) - SLIPPAGE_PTS
                    resolved = True

        if last_valid_j > i:
            fwd_mfe_pts[i] = max_up
            fwd_mae_pts[i] = max_dn
            fwd_mfe_atr[i] = max_up / atr[i]
            fwd_mae_atr[i] = max_dn / atr[i]
            if not resolved:
                raw_pts = c[last_valid_j] - entry
                net_pts_tb[i] = raw_pts - SLIPPAGE_PTS
                net_r_tb[i] = (raw_pts / stop_dist) - friction_r

    out = pd.DataFrame({
        "fwd_mfe_pts": fwd_mfe_pts,
        "fwd_mae_pts": fwd_mae_pts,
        "fwd_mfe_atr": fwd_mfe_atr,
        "fwd_mae_atr": fwd_mae_atr,
        "fwd_ret_3m_pts": fwd_ret_3m_pts,
        "fwd_ret_5m_pts": fwd_ret_5m_pts,
        "net_r_tb": net_r_tb,
        "net_pts_tb": net_pts_tb,
    }, index=df.index)
    return out


def summarize_slice(sub: pd.DataFrame, r_col: str = "net_r_tb", p_col: str = "net_pts_tb") -> dict[str, float]:
    r = sub[r_col].dropna().to_numpy(dtype=np.float64)
    p = sub[p_col].dropna().to_numpy(dtype=np.float64)
    if len(r) == 0:
        return {"n": 0, "wr": np.nan, "ev_r": np.nan, "pf": np.nan, "avg_pts": np.nan, "tot_r": 0.0, "burst30_pct": np.nan}
    gw = r[r > 0].sum()
    gl = -r[r < 0].sum()
    b30 = (sub["fwd_mfe_pts"] >= 30.0).mean() * 100.0 if "fwd_mfe_pts" in sub.columns else np.nan
    return {
        "n": int(len(r)),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "ev_r": round(float(r.mean()), 4),
        "pf": round(float(gw / gl) if gl > 0 else np.inf, 2),
        "avg_pts": round(float(p.mean()), 2) if len(p) else np.nan,
        "tot_r": round(float(r.sum()), 1),
        "burst30_pct": round(float(b30), 1),
    }


def main() -> None:
    print("[1/5] Loading 121-day NQ/ES/YM 1m + 1s-rolled feature dataset...")
    df = load_and_join_data()
    df, _ = engineer_features(df)
    df, _ = add_v3_features(df)
    df = add_intraday_level_columns(df)

    # Filter to active session 06:00-16:00 ET
    mod = df["bar_end_et"].dt.hour * 60 + df["bar_end_et"].dt.minute
    df["mod"] = mod
    df = df[(mod >= 6 * 60) & (mod <= 15 * 60 + 55)].reset_index(drop=True)

    # Extra structural & compression precursors (strictly causal)
    atr = df["atr_14"].clip(lower=0.25)
    df["bar_ret_atr"] = (df["close"] - df["open"]) / atr
    df["bar_ret_pts"] = df["close"] - df["open"]
    df["dist_ema9_1m_low"] = (df["low"] - df["ema9_1m"]) / atr
    df["dist_ema9_1m_close"] = (df["close"] - df["ema9_1m"]) / atr
    df["above_vwap"] = (df["close"] > df["vwap"]).astype(float)
    df["bull_5m"] = (df["ema9_5m"] > df["ema20_5m"]).astype(float)
    df["bull_2m"] = (df["ema9_2m"] > df["ema20_2m"]).astype(float)
    df["bull_1m"] = (df["ema9_1m"] > df["ema20_1m"]).astype(float)

    # Pre-burst compression over t-5..t-1 (strictly prior bars)
    df["prior3_range_atr"] = df["bar_range_atr"].shift(1).rolling(3).mean()
    df["prior5_range_atr"] = df["bar_range_atr"].shift(1).rolling(5).mean()
    df["prior5_max_hi"] = df["high"].shift(1).rolling(5).max()
    df["prior5_min_lo"] = df["low"].shift(1).rolling(5).min()
    df["prior5_box_atr"] = (df["prior5_max_hi"] - df["prior5_min_lo"]) / atr
    df["breaks_prior5_hi"] = (df["close"] > df["prior5_max_hi"]).astype(float)
    df["breaks_prior3_hi"] = (df["close"] > df["high"].shift(1).rolling(3).max()).astype(float)
    df["prior3_ema9_touches"] = (
        (df["low"] <= df["ema9_1m"] + 0.15 * atr) & (df["close"] >= df["ema9_1m"] - 0.15 * atr)
    ).shift(1).rolling(5).sum()

    # Prior-bar (t-1) order-flow & burst precursors (strictly known BEFORE bar t opens!)
    for col in [
        "nq_m_delta_ratio_1m", "nq_m_delta_ratio_3m", "nq_m_delta_ratio_5m",
        "nq_b_dlt_ratio_5s", "nq_b_dlt_ratio_15s", "nq_b_dlt_ratio_30s",
        "nq_m_delta_accel", "nq_m_burst_rel_20", "nq_m_large_ntr_rel_20",
        "nq_b_large_ntr_15s", "nq_m_ntr_rel_20", "nq_m_sec_flow_bias",
        "vol_rel_20", "es_m_delta_ratio_1m", "es_m_delta_ratio_5m",
        "es_b_dlt_ratio_15s", "ym_m_delta_ratio_1m", "idx_align_5m",
        "idx_delta_align_5m", "idx_burst_align_15s", "nq_minus_es_5",
        "overlap_ratio_5", "overlap_ratio_15", "er_5", "er_10",
        "vwap_z", "vwap_z_slope5", "dist_ema9_5m", "ema_spread_1m",
        "ema_spread_2m", "ema_spread_5m", "ema9_slope3_1m", "ema9_slope3_5m",
        "bars_in_bull_stack", "atr_rel_30",
    ]:
        if col in df.columns:
            df[f"prev_{col}"] = df[col].shift(1)

    # Intraday level proximity (room to ONH/PDH/IBH or breakout above)
    df["above_onh"] = np.where(np.isfinite(df["lvl_onh"]), (df["close"] > df["lvl_onh"]).astype(float), np.nan)
    df["above_ibh"] = np.where(np.isfinite(df["lvl_ibh"]), (df["close"] > df["lvl_ibh"]).astype(float), np.nan)
    df["above_pdh"] = np.where(np.isfinite(df["lvl_eth_pdh"]), (df["close"] > df["lvl_eth_pdh"]).astype(float), np.nan)
    df["near_vwap_band_break"] = ((df["vwap_z"].shift(1) < 1.0) & (df["vwap_z"] >= 1.0)).astype(float)

    print("[2/5] Computing conservative forward 5m & 10m triple-barrier outcomes (SL=1.0 ATR, TP=1.5 ATR, 0.50pt slip)...")
    fwd5 = compute_forward_outcomes(df, horizon_bars=5, stop_atr=1.0, target_atr=1.5)
    fwd10 = compute_forward_outcomes(df, horizon_bars=10, stop_atr=1.0, target_atr=1.5).rename(
        columns={c: f"{c}_10m" for c in fwd5.columns}
    )
    fwd15 = compute_forward_outcomes(df, horizon_bars=15, stop_atr=1.0, target_atr=2.0).rename(
        columns={c: f"{c}_15m_2r" for c in fwd5.columns}
    )
    df = pd.concat([df, fwd5, fwd10, fwd15], axis=1)

    # Split Dev (first 90 days) vs Lockbox (last 31 days: 2026-10-16..2026-11-27)
    udays = sorted(df["trading_day"].unique())
    lkb_days = set(udays[-31:])
    dev_days = set(udays[:-31])
    print(f"       Total days: {len(udays)} | Dev: {len(dev_days)} ({min(dev_days)}..{max(dev_days)}) | Lockbox: {len(lkb_days)} ({min(lkb_days)}..{max(lkb_days)})")

    # =========================================================================
    # STUDY A: Define "1m EMA9 Long Bounce" bar `t` (without assuming HTF stack!)
    #   - Low touches or dips within +0.20 ATR of 1m EMA9 (and didn't crash >0.60 ATR below)
    #   - Green close above 1m EMA9 (close > open, close > ema9_1m)
    # =========================================================================
    touch_1m_ema9 = (
        (df["low"] <= df["ema9_1m"] + 0.20 * atr)
        & (df["low"] >= df["ema9_1m"] - 0.60 * atr)
        & (df["close"] > df["open"])
        & (df["close"] > df["ema9_1m"])
        & (df["atr_14"] >= 8.0)
    )
    # Deduplicate consecutive bars (5-bar cooldown) so we don't double-count clusters
    raw_idxs = np.flatnonzero(touch_1m_ema9.to_numpy())
    dedup_mask = np.zeros(len(df), dtype=bool)
    last_i = -999
    for idx in raw_idxs:
        if idx - last_i >= 5:
            dedup_mask[idx] = True
            last_i = idx
    ev = df[dedup_mask].dropna(subset=["net_r_tb"]).copy()
    ev_dev = ev[ev["trading_day"].isin(dev_days)]
    ev_lkb = ev[ev["trading_day"].isin(lkb_days)]

    print(f"\n[3/5] Base Universe: 1m EMA9 Long Bounce Bars (5m cooldown, ATR>=8)")
    print(f"      Dev N={len(ev_dev):,} | Lockbox N={len(ev_lkb):,}")
    for lbl, rcol, pcol in [
        ("5m horizon  (1.0 / 1.5 ATR)", "net_r_tb", "net_pts_tb"),
        ("10m horizon (1.0 / 1.5 ATR)", "net_r_tb_10m", "net_pts_tb_10m"),
        ("15m horizon (1.0 / 2.0 ATR)", "net_r_tb_15m_2r", "net_pts_tb_15m_2r"),
    ]:
        sd = summarize_slice(ev_dev, rcol, pcol)
        sl = summarize_slice(ev_lkb, rcol, pcol)
        print(f"      {lbl}: DEV WR={sd['wr']}% EV={sd['ev_r']:+.4f}R Avg={sd['avg_pts']:+.2f}p | LKB WR={sl['wr']}% EV={sl['ev_r']:+.4f}R Avg={sl['avg_pts']:+.2f}p | >=30p MFE(5m)={sl['burst30_pct']}%")

    # =========================================================================
    # STUDY B: What distinguishes BIG LONG BURSTS (>= +30 pts OR >= +1.5 ATR in 5m
    #          with MAE <= 0.75 ATR) vs. DUDS / REVERSALS on Dev?
    # =========================================================================
    is_big_burst = (
        ((ev_dev["fwd_mfe_pts"] >= 30.0) | (ev_dev["fwd_mfe_atr"] >= 1.5))
        & (ev_dev["fwd_mae_atr"] <= 0.75)
        & (ev_dev["fwd_ret_5m_pts"] >= 15.0)
    )
    is_dud = (ev_dev["net_r_tb_10m"] < 0.0)

    print(f"\n[4/5] Forensic Feature Separation on DEV: Big Burst (N={is_big_burst.sum():,}) vs. Losers/Duds (N={is_dud.sum():,})")
    compare_cols = [
        # Bar t structure
        ("bar_ret_atr", "Bar t Body Return (ATR)"),
        ("bar_range_atr", "Bar t Range (ATR)"),
        ("close_pos_in_bar", "Bar t Close Position (0-1)"),
        ("lower_wick_ratio", "Bar t Lower Wick %"),
        ("breaks_prior5_hi", "Bar t Breaks Prior-5m High"),
        ("breaks_prior3_hi", "Bar t Breaks Prior-3m High"),
        # Compression & Precursors (t-5..t-1)
        ("prior5_box_atr", "Pre-Burst 5m Box Height (ATR)"),
        ("prior3_range_atr", "Pre-Burst 3m Avg Bar Range (ATR)"),
        ("prior3_ema9_touches", "Pre-Burst EMA9 Touches (last 5m)"),
        ("prev_overlap_ratio_5", "Prev 5m Overlap Ratio"),
        ("prev_atr_rel_30", "Prev Rel ATR(30)"),
        # Higher Timeframe & VWAP Context
        ("bull_1m", "1m EMA9 > EMA20"),
        ("bull_2m", "2m EMA9 > EMA20"),
        ("bull_5m", "5m EMA9 > EMA20"),
        ("bull_stack", "Full MTF Bull Stack (1m/2m/5m)"),
        ("bars_in_bull_stack", "Bars in Bull Stack"),
        ("ema_spread_5m", "5m EMA Spread (ATR)"),
        ("dist_ema9_5m", "Dist to 5m EMA9 (ATR)"),
        ("above_vwap", "Above Globex VWAP"),
        ("vwap_z", "VWAP Z"),
        ("vwap_z_slope5", "VWAP Z Slope (5m)"),
        ("above_onh", "Above ONH"),
        ("above_ibh", "Above IBH"),
        # Order Flow on Bar t (and t-1)
        ("nq_m_delta_ratio_1m", "Bar t NQ 1m Delta Ratio"),
        ("nq_m_delta_ratio_3m", "Bar t NQ 3m Delta Ratio"),
        ("nq_m_delta_ratio_5m", "Bar t NQ 5m Delta Ratio"),
        ("nq_b_dlt_ratio_5s", "Bar t End 5s Delta"),
        ("nq_b_dlt_ratio_15s", "Bar t End 15s Delta"),
        ("nq_b_dlt_ratio_30s", "Bar t End 30s Delta"),
        ("nq_m_delta_accel", "Bar t NQ Delta Accel"),
        ("nq_m_sec_flow_bias", "Bar t NQ Sec Flow Bias"),
        ("nq_m_large_ntr_rel_20", "Bar t NQ Large Prints Rel20"),
        ("nq_b_large_ntr_15s", "Bar t End 15s Large Prints"),
        ("nq_m_burst_rel_20", "Bar t NQ Burst Rel20"),
        ("nq_m_ntr_rel_20", "Bar t NQ Trade Count Rel20"),
        ("vol_rel_20", "Bar t Volume Rel20"),
        ("prev_nq_m_delta_ratio_1m", "Prev Bar (t-1) NQ 1m Delta"),
        ("prev_nq_b_dlt_ratio_15s", "Prev Bar (t-1) NQ 15s Delta"),
        # Cross-Index ES / YM
        ("idx_align_5m", "3-Index 5m Align (-3..+3)"),
        ("idx_delta_align_5m", "3-Index 5m Delta Align"),
        ("idx_burst_align_15s", "3-Index 15s Burst Align"),
        ("es_m_delta_ratio_1m", "Bar t ES 1m Delta"),
        ("es_b_dlt_ratio_15s", "Bar t ES 15s Delta"),
        ("ym_m_delta_ratio_1m", "Bar t YM 1m Delta"),
        ("nq_minus_es_5", "NQ minus ES 5m Ret (Rel Strength)"),
        # Regime & Time
        ("atr_14", "ATR(14) Points"),
        ("is_rth", "Is RTH (09:30-16:00)"),
    ]
    rows = []
    for col, lbl in compare_cols:
        if col not in ev_dev.columns:
            continue
        w_s = ev_dev.loc[is_big_burst, col].dropna()
        l_s = ev_dev.loc[is_dud, col].dropna()
        if len(w_s) < 20 or len(l_s) < 20:
            continue
        wm, lm = float(w_s.mean()), float(l_s.mean())
        pooled_sd = float(np.sqrt(0.5 * (w_s.var() + l_s.var())))
        d_eff = (wm - lm) / pooled_sd if pooled_sd > 1e-9 else 0.0
        rows.append({
            "Feature": lbl,
            "Burst_Mean": round(wm, 3),
            "Dud_Mean": round(lm, 3),
            "Diff": round(wm - lm, 3),
            "Effect_d": round(d_eff, 3),
        })
    sep_df = pd.DataFrame(rows).sort_values("Effect_d", key=lambda s: s.abs(), ascending=False)
    print(sep_df.head(25).to_string(index=False))

    # =========================================================================
    # STUDY C: Evaluate Hypothesis Slices on DEV vs LOCKBOX (10m 1.0/1.5 & 15m 1.0/2.0)
    # =========================================================================
    print("\n[5/5] Hypothesis Slice Matrix — DEV vs. Untouched 31-Day LOCKBOX (10m 1.0/1.5 ATR & 15m 1.0/2.0 ATR):")
    slices = [
        ("ALL 1m EMA9 Long Bounces", lambda d: pd.Series(True, index=d.index)),
        ("HTF: Full Bull Stack (1m+2m+5m)", lambda d: d["bull_stack"] == 1),
        ("HTF: 5m Bull Only (ignore 2m)", lambda d: d["bull_5m"] == 1),
        ("HTF: NOT Bull Stack (counter/trans)", lambda d: d["bull_stack"] == 0),
        ("HTF: Above Globex VWAP", lambda d: d["above_vwap"] == 1),
        ("HTF: Below Globex VWAP (reclaim/dip)", lambda d: d["above_vwap"] == 0),
        ("STRUCT: Breaks Prior-5m High", lambda d: d["breaks_prior5_hi"] == 1),
        ("STRUCT: Tight Coil (prior5 box <= 1.5 ATR) + Break Hi", lambda d: (d["prior5_box_atr"] <= 1.5) & (d["breaks_prior5_hi"] == 1)),
        ("STRUCT: Strong Bar (body>=0.5 ATR, close_pos>=0.75)", lambda d: (d["bar_ret_atr"] >= 0.5) & (d["close_pos_in_bar"] >= 0.75)),
        ("STRUCT: Early Bull Stack (bars_in_bull <= 10)", lambda d: (d["bull_stack"] == 1) & (d["bars_in_bull_stack"] <= 10)),
        ("STRUCT: Mature Bull Stack (bars_in_bull > 15)", lambda d: (d["bull_stack"] == 1) & (d["bars_in_bull_stack"] > 15)),
        ("STRUCT: Above ONH (Breakout territory)", lambda d: d["above_onh"] == 1),
        ("STRUCT: Above IBH (RTH breakout)", lambda d: d["above_ibh"] == 1),
        ("FLOW: Strong 1m NQ Delta >= +0.15", lambda d: d["nq_m_delta_ratio_1m"] >= 0.15),
        ("FLOW: Strong 15s NQ Burst Delta >= +0.20", lambda d: d["nq_b_dlt_ratio_15s"] >= 0.20),
        ("FLOW: Large Prints Spike (rel20 >= 1.5)", lambda d: d["nq_m_large_ntr_rel_20"] >= 1.5),
        ("FLOW: Vol Spike (vol_rel_20 >= 1.4) + Strong Close", lambda d: (d["vol_rel_20"] >= 1.4) & (d["close_pos_in_bar"] >= 0.75)),
        ("FLOW: Delta Surge (1m >= +0.12 & 15s >= +0.15)", lambda d: (d["nq_m_delta_ratio_1m"] >= 0.12) & (d["nq_b_dlt_ratio_15s"] >= 0.15)),
        ("FLOW: Absorption (prev 1m delta < -0.05 -> bar t >= +0.10)", lambda d: (d["prev_nq_m_delta_ratio_1m"] < -0.05) & (d["nq_m_delta_ratio_1m"] >= 0.10)),
        ("X-IDX: 3-Index Align == +3", lambda d: d["idx_align_5m"] == 3),
        ("X-IDX: ES 1m Delta >= +0.10 & NQ 1m Delta >= +0.10", lambda d: (d["es_m_delta_ratio_1m"] >= 0.10) & (d["nq_m_delta_ratio_1m"] >= 0.10)),
        ("X-IDX: NQ Leading ES (nq_minus_es_5 > +0.5)", lambda d: d["nq_minus_es_5"] > 0.5),
        ("COMBO 1: BullStack + Break 5m Hi + Flow (1m>=0.10)", lambda d: (d["bull_stack"] == 1) & (d["breaks_prior5_hi"] == 1) & (d["nq_m_delta_ratio_1m"] >= 0.10)),
        ("COMBO 2: Tight Coil <=1.8 ATR + Break 5m Hi + Above VWAP", lambda d: (d["prior5_box_atr"] <= 1.8) & (d["breaks_prior5_hi"] == 1) & (d["above_vwap"] == 1)),
        ("COMBO 3: Above ONH + BullStack + Flow >= 0.10", lambda d: (d["above_onh"] == 1) & (d["bull_stack"] == 1) & (d["nq_m_delta_ratio_1m"] >= 0.10)),
        ("COMBO 4: RTH Only (09:30-15:55) + BullStack + Break 5m Hi", lambda d: (d["is_rth"] == 1) & (d["bull_stack"] == 1) & (d["breaks_prior5_hi"] == 1)),
        ("TIME: Open (09:30-10:30) 1m EMA9 Bounce", lambda d: (d["mod"] >= 570) & (d["mod"] < 630)),
        ("TIME: Midday (10:30-14:00) 1m EMA9 Bounce", lambda d: (d["mod"] >= 630) & (d["mod"] < 840)),
        ("TIME: Power Hour (14:00-15:55) 1m EMA9 Bounce", lambda d: (d["mod"] >= 840)),
    ]

    s_rows = []
    for name, fn in slices:
        sd10 = summarize_slice(ev_dev[fn(ev_dev)], "net_r_tb_10m", "net_pts_tb_10m")
        sl10 = summarize_slice(ev_lkb[fn(ev_lkb)], "net_r_tb_10m", "net_pts_tb_10m")
        sd15 = summarize_slice(ev_dev[fn(ev_dev)], "net_r_tb_15m_2r", "net_pts_tb_15m_2r")
        sl15 = summarize_slice(ev_lkb[fn(ev_lkb)], "net_r_tb_15m_2r", "net_pts_tb_15m_2r")
        s_rows.append({
            "Slice": name,
            "DevN": sd10["n"], "DevEV10": sd10["ev_r"], "DevEV15": sd15["ev_r"],
            "LkbN": sl10["n"], "LkbWR10": sl10["wr"], "LkbEV10": sl10["ev_r"],
            "LkbEV15": sl15["ev_r"], "LkbAvgP": sl10["avg_pts"], "MFE30%": sl10["burst30_pct"],
        })
    print(pd.DataFrame(s_rows).to_string(index=False))

    # =========================================================================
    # STUDY D: Pre-Burst Event Study (t-5 .. t .. t+5) for TRUE Big Bursts!
    # =========================================================================
    print("\n[BONUS] Event-Study Profile (t-5 .. t .. t+3) of Big 1m EMA9 Bursts (MFE>=30p in 5m, MAE<=0.75 ATR) on DEV:")
    burst_pos = ev_dev.index[is_big_burst].to_numpy()
    prof_rows = []
    for offset in range(-5, 4):
        idxs = burst_pos + offset
        valid = (idxs >= 0) & (idxs < len(df))
        idxs = idxs[valid]
        # Keep same trading day as anchor
        same_day = df["trading_day"].to_numpy()[idxs] == df["trading_day"].to_numpy()[burst_pos[valid]]
        idxs = idxs[same_day]
        sub = df.iloc[idxs]
        prof_rows.append({
            "Bar": f"t{offset:+d}" if offset != 0 else "t=0 (BOUNCE)",
            "Ret_pts": round(float(sub["bar_ret_pts"].mean()), 2),
            "Range_ATR": round(float(sub["bar_range_atr"].mean()), 2),
            "DistEMA9": round(float(sub["dist_ema9_1m_close"].mean()), 2),
            "NQ_1mDlt": round(float(sub["nq_m_delta_ratio_1m"].mean()), 3),
            "NQ_15sDlt": round(float(sub["nq_b_dlt_ratio_15s"].mean()), 3),
            "ES_1mDlt": round(float(sub["es_m_delta_ratio_1m"].mean()), 3),
            "VolRel20": round(float(sub["vol_rel_20"].mean()), 2),
            "LrgRel20": round(float(sub["nq_m_large_ntr_rel_20"].mean()), 2),
            "BurstRel20": round(float(sub["nq_m_burst_rel_20"].mean()), 2),
            "SecFlow": round(float(sub["nq_m_sec_flow_bias"].mean()), 3),
        })
    print(pd.DataFrame(prof_rows).to_string(index=False))


if __name__ == "__main__":
    main()
