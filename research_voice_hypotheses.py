r"""
Feruza Phase 6 — Offline Historical Validation of Voice-Journal Hypotheses
==========================================================================

Tests all Candidate Agents and Structural Vetoes from 2026-12-04 voice notes
against historical 1-minute NQ data using a strict chronological split:
  * Development: First 75% of Globex trading days
  * Lockbox:     Final 25% of Globex trading days (untouched)

Zero-Lookahead Guarantees:
  * 2m and 5m indicators resampled with `closed='right', label='right'` and
    forward-filled onto 1m bars only after the HTF bar closes.
  * Dynamic Daily ATR (80% / 100%) matches `DynamicDailyATRBoundaries.cs`:
    completed Globex sessions only (18:00 ET open), Wilder 14-session ATR,
    developing `cummax()` / `cummin()` session bounds.
  * ETH Prior Day / Prior Week H/L/C shifted by 1 completed session/week.
  * 5-bar cooldown per trigger prevents overlapping bars from inflating N.

Usage:
  python research_voice_hypotheses.py
  python research_voice_hypotheses.py --data data\your_nq_1m.parquet
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Execution assumptions (1-minute close entry, 0.75 pt = 3 ticks round-trip friction)
FRICTION_PTS = 0.75
DEFAULT_STOP_ATR = 1.0
DEFAULT_TARGET_ATR = 1.5
HORIZON_BARS = 20
COOLDOWN_BARS = 5


def load_nq_1m(data_path: Path | None) -> pd.DataFrame:
    r"""Load historical 1-minute NQ OHLCV from Parquet or CSV and normalize ET index."""
    if data_path is None:
        data_dir = Path("data")
        cands = sorted(
            [p for p in data_dir.glob("*.parquet") if "bundle" not in p.name.lower()],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if not cands:
            raise FileNotFoundError("No .parquet dataset found in data/. Pass --data <path>.")
        data_path = cands[0]

    print(f"[Load] Reading {data_path} ...")
    df = pd.read_parquet(data_path) if data_path.suffix.lower() == ".parquet" else pd.read_csv(data_path)

    # Identify timestamp column or DatetimeIndex
    if isinstance(df.index, pd.DatetimeIndex):
        ts = df.index
    else:
        ts_col = next((c for c in ("bar_end_et", "timestamp", "datetime", "ts_et", "time", "date") if c in df.columns), None)
        if ts_col is None:
            raise ValueError(f"Could not find timestamp column in {list(df.columns[:15])}")
        ts = pd.DatetimeIndex(pd.to_datetime(df[ts_col]))

    if ts.tz is None:
        ts = ts.tz_localize("America/New_York", nonexistent="shift_forward", ambiguous="NaT")
    else:
        ts = ts.tz_convert("America/New_York")

    df = df.copy()
    df.index = ts
    df = df[~df.index.isna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Map OHLCV columns (supports 'open' or 'nq_open' / capitalized variants)
    lower_map = {c.lower(): c for c in df.columns}
    out = pd.DataFrame(index=df.index)
    for col in ("open", "high", "low", "close", "volume"):
        src = lower_map.get(col) or lower_map.get(f"nq_{col}")
        if src is None:
            raise ValueError(f"Missing required column '{col}' (or 'nq_{col}').")
        out[col] = pd.to_numeric(df[src], errors="coerce")

    out = out.dropna(subset=["open", "high", "low", "close"])
    print(f"[Load] {len(out):,} 1m bars | {out.index[0]} -> {out.index[-1]}")
    return out


def compute_dynamic_daily_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    r"""Exact Python port of DynamicDailyATRBoundaries.cs (completed Globex sessions)."""
    tday = (df.index + pd.Timedelta(hours=6)).normalize()
    df["tday"] = tday

    daily = df.groupby("tday").agg(
        s_high=("high", "max"),
        s_low=("low", "min"),
        s_close=("close", "last"),
        n_bars=("close", "size"),
    )

    # Discard partial first session if < 600 bars (matches sawSessionOpen logic)
    valid_days = daily.index[1:] if len(daily) > 1 and daily.iloc[0]["n_bars"] < 600 else daily.index
    daily_atr_map: dict[pd.Timestamp, float] = {}

    completed = 0
    atr_val = 0.0
    prev_close = np.nan

    for i, day in enumerate(daily.index):
        # Today's allowance uses ATR completed BEFORE today opened
        if completed >= period:
            daily_atr_map[day] = atr_val
        else:
            daily_atr_map[day] = np.nan

        if day not in valid_days:
            continue

        row = daily.loc[day]
        tr = row["s_high"] - row["s_low"]
        if np.isfinite(prev_close):
            tr = max(tr, abs(row["s_high"] - prev_close), abs(row["s_low"] - prev_close))

        completed += 1
        n = min(completed, period)
        atr_val = ((n - 1) * atr_val + tr) / n
        prev_close = row["s_close"]

    df["daily_atr"] = df["tday"].map(daily_atr_map)
    df["sess_high"] = df.groupby("tday")["high"].cummax()
    df["sess_low"] = df.groupby("tday")["low"].cummin()
    df["atr_used_pct"] = ((df["sess_high"] - df["sess_low"]) / df["daily_atr"]) * 100.0

    for pct in (80, 100):
        allow = df["daily_atr"] * (pct / 100.0)
        df[f"datr_{pct}_hi"] = (df["sess_low"] + allow).mul(4).round().div(4)
        df[f"datr_{pct}_lo"] = (df["sess_high"] - allow).mul(4).round().div(4)

    # ETH Prior Day H/L/C (shifted 1 Globex day)
    prev_day = daily[["s_high", "s_low", "s_close"]].shift(1)
    df["eth_pdh"] = df["tday"].map(prev_day["s_high"])
    df["eth_pdl"] = df["tday"].map(prev_day["s_low"])
    df["eth_pdc"] = df["tday"].map(prev_day["s_close"])

    # ETH Prior Week H/L/C (ISO week of Globex trading day, shifted 1 week)
    tweek = df["tday"].dt.isocalendar().year * 100 + df["tday"].dt.isocalendar().week
    df["tweek"] = tweek.values
    weekly = df.groupby("tweek").agg(w_high=("high", "max"), w_low=("low", "min"), w_close=("close", "last")).shift(1)
    df["eth_pwh"] = df["tweek"].map(weekly["w_high"])
    df["eth_pwl"] = df["tweek"].map(weekly["w_low"])
    df["eth_pwc"] = df["tweek"].map(weekly["w_close"])
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    r"""Compute all voice-journal features with strict zero-lookahead."""
    df = compute_dynamic_daily_atr(df)

    # 1m ATR(14)
    prev_c = df["close"].shift(1)
    tr = pd.concat([(df["high"] - df["low"]).abs(), (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    df["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().clip(lower=0.25)

    # 1m EMAs & candle geometry
    df["ema9_1m"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema20_1m"] = df["close"].ewm(span=20, adjust=False).mean()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["upper_wick_ratio"] = ((df["high"] - df[["open", "close"]].max(axis=1)) / rng).fillna(0.0)
    df["lower_wick_ratio"] = ((df[["open", "close"]].min(axis=1) - df["low"]) / rng).fillna(0.0)

    # 2m and 5m zero-lookahead indicators
    for tf in (2, 5):
        agg = df[["open", "high", "low", "close"]].resample(f"{tf}min", closed="right", label="right").agg({
            "open": "first", "high": "max", "low": "min", "close": "last",
        }).dropna()
        agg[f"ema9_{tf}m"] = agg["close"].ewm(span=9, adjust=False).mean()
        agg[f"ema20_{tf}m"] = agg["close"].ewm(span=20, adjust=False).mean()
        if tf == 2:
            agg["close_2m"] = agg["close"]
        if tf == 5:
            agg["ema40_5m"] = agg["close"].ewm(span=40, adjust=False).mean()
            agg["sma54_5m"] = agg["close"].rolling(54).mean()
            agg["close_5m"] = agg["close"]
        cols = [c for c in agg.columns if c.endswith(f"_{tf}m")]
        aligned = agg[cols].reindex(df.index, method="ffill")
        for c in cols:
            df[c] = aligned[c]

    # EMA stacks (1m + 2m + 5m)
    df["bear_stack"] = ((df["ema9_1m"] < df["ema20_1m"]) & (df["ema9_2m"] < df["ema20_2m"]) & (df["ema9_5m"] < df["ema20_5m"])).astype(int)
    df["bull_stack"] = ((df["ema9_1m"] > df["ema20_1m"]) & (df["ema9_2m"] > df["ema20_2m"]) & (df["ema9_5m"] > df["ema20_5m"])).astype(int)
    df["bear_1m2m"] = ((df["ema9_1m"] < df["ema20_1m"]) & (df["ema9_2m"] < df["ema20_2m"]) & (df["close"] < df["ema9_5m"])).astype(int)
    df["bull_1m2m"] = ((df["ema9_1m"] > df["ema20_1m"]) & (df["ema9_2m"] > df["ema20_2m"]) & (df["close"] > df["ema9_5m"])).astype(int)

    # 5m SMA 54 / EMA 9 chop zone (price trapped between 5m EMA 9 and 5m SMA 54)
    lo_zone = np.minimum(df["ema9_5m"], df["sma54_5m"])
    hi_zone = np.maximum(df["ema9_5m"], df["sma54_5m"])
    df["in_5m_sma54_chop"] = ((df["close"] >= lo_zone) & (df["close"] <= hi_zone)).astype(int)

    # Globex VWAP + ±1σ / ±2σ + band width
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].clip(lower=0.0)
    cum_v = vol.groupby(df["tday"]).cumsum().replace(0, np.nan)
    cum_pv = (tp * vol).groupby(df["tday"]).cumsum()
    cum_pv2 = ((tp ** 2) * vol).groupby(df["tday"]).cumsum()
    df["vwap"] = (cum_pv / cum_v).ffill()
    df["vwap_std"] = np.sqrt(((cum_pv2 / cum_v) - (df["vwap"] ** 2)).clip(lower=0.0).fillna(0.0))
    df["vwap_up1"] = df["vwap"] + df["vwap_std"]
    df["vwap_dn1"] = df["vwap"] - df["vwap_std"]
    df["vwap_up2"] = df["vwap"] + 2.0 * df["vwap_std"]
    df["vwap_dn2"] = df["vwap"] - 2.0 * df["vwap_std"]
    df["vwap_z"] = (df["close"] - df["vwap"]) / df["vwap_std"].replace(0, np.nan)

    # 1m Wilder RSI(14) & simple 20-bar RSI divergence
    delta = df["close"].diff()
    up = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    dn = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rs = up / dn.replace(0, np.nan)
    df["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    # Bullish RSI div: new 20-bar low in price, but RSI >= 3 pts above its 20-bar min (and oversold < 42)
    # Bearish RSI div: new 20-bar high in price, but RSI <= 3 pts below its 20-bar max (and overbought > 58)
    low_20 = df["low"].rolling(20).min().shift(1)
    high_20 = df["high"].rolling(20).max().shift(1)
    rsi_min_20 = df["rsi_14"].rolling(20).min().shift(1)
    rsi_max_20 = df["rsi_14"].rolling(20).max().shift(1)
    df["bull_rsi_div_raw"] = ((df["low"] < low_20) & (df["rsi_14"] > rsi_min_20 + 3.0) & (df["rsi_14"] < 42.0)).astype(int)
    df["bear_rsi_div_raw"] = ((df["high"] > high_20) & (df["rsi_14"] < rsi_max_20 - 3.0) & (df["rsi_14"] > 58.0)).astype(int)
    # Active for 10 bars after divergence prints (matches "happened just before")
    df["bull_rsi_div_recent"] = (df["bull_rsi_div_raw"].rolling(10).max() > 0).astype(int)
    df["bear_rsi_div_recent"] = (df["bear_rsi_div_raw"].rolling(10).max() > 0).astype(int)

    # Efficiency ratio (10-bar) to distinguish directional vs chop
    net_10 = (df["close"] - df["close"].shift(10)).abs()
    path_10 = df["close"].diff().abs().rolling(10).sum().replace(0, np.nan)
    df["er_10"] = (net_10 / path_10).fillna(0.0)

    # RTH Open Dead Zone (09:15 - 09:45 ET) & Active trading window (06:00 - 15:45 ET)
    hhmm = df.index.hour * 100 + df.index.minute
    df["is_open_buffer"] = ((hhmm >= 915) & (hhmm <= 945)).astype(int)
    df["in_active_hrs"] = ((hhmm >= 600) & (hhmm <= 1545)).astype(int)

    # Confluence Density (count of dynamic + structural levels within 0.25 ATR of bar High / Low)
    level_cols = [
        "ema9_1m", "ema20_1m", "ema9_2m", "ema20_2m", "ema9_5m", "ema20_5m",
        "ema40_5m", "sma54_5m", "vwap", "vwap_up1", "vwap_dn1", "vwap_up2", "vwap_dn2",
        "datr_80_hi", "datr_80_lo", "datr_100_hi", "datr_100_lo",
        "eth_pdh", "eth_pdl", "eth_pwh", "eth_pwl",
    ]
    tol = 0.25 * df["atr_14"].values
    hi_vals = df["high"].values
    lo_vals = df["low"].values
    res_cnt = np.zeros(len(df), dtype=np.int16)
    sup_cnt = np.zeros(len(df), dtype=np.int16)
    for col in level_cols:
        lv = df[col].values
        res_cnt += (np.abs(hi_vals - lv) <= tol).astype(np.int16)
        sup_cnt += (np.abs(lo_vals - lv) <= tol).astype(np.int16)
    df["res_confluence"] = res_cnt
    df["sup_confluence"] = sup_cnt

    return df


def eval_trigger(
    df: pd.DataFrame,
    mask: pd.Series,
    side: int,  # +1 = LONG, -1 = SHORT
    stop_atr: float = DEFAULT_STOP_ATR,
    target_atr: float = DEFAULT_TARGET_ATR,
    horizon: int = HORIZON_BARS,
) -> dict[str, float]:
    r"""Triple-barrier evaluation (net of friction) with 5-bar cooldown."""
    idx = np.flatnonzero(mask.values)
    if len(idx) == 0:
        return {"n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan}

    # Enforce cooldown
    filtered = []
    last_i = -999999
    n_total = len(df)
    for i in idx:
        if i - last_i >= COOLDOWN_BARS and i + horizon < n_total:
            filtered.append(i)
            last_i = i

    if not filtered:
        return {"n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan}

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    atr = df["atr_14"].values

    r_list = []
    wins = 0
    for i in filtered:
        entry = c[i]
        risk = stop_atr * atr[i]
        reward = target_atr * atr[i]
        if risk <= 0.25:
            continue

        if side == 1:
            sl_px, tp_px = entry - risk, entry + reward
        else:
            sl_px, tp_px = entry + risk, entry - reward

        pnl_pts = None
        for k in range(i + 1, i + horizon + 1):
            if side == 1:
                hit_sl = l[k] <= sl_px
                hit_tp = h[k] >= tp_px
            else:
                hit_sl = h[k] >= sl_px
                hit_tp = l[k] <= tp_px

            # Conservative tie-breaker: if both hit in same 1m bar, count as SL
            if hit_sl:
                pnl_pts = -risk
                break
            if hit_tp:
                pnl_pts = reward
                break

        if pnl_pts is None:
            pnl_pts = (c[i + horizon] - entry) * side

        net_r = (pnl_pts - FRICTION_PTS) / risk
        r_list.append(net_r)
        if net_r > 0:
            wins += 1

    arr = np.array(r_list, dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "win_pct": np.nan, "ev_r": np.nan, "pf": np.nan}
    gross_win = arr[arr > 0].sum()
    gross_loss = -arr[arr < 0].sum()
    pf = gross_win / gross_loss if gross_loss > 0 else np.inf
    return {
        "n": int(len(arr)),
        "win_pct": round(100.0 * wins / len(arr), 1),
        "ev_r": round(float(arr.mean()), 4),
        "pf": round(float(pf), 2),
    }


def run_suite(df: pd.DataFrame) -> pd.DataFrame:
    r"""Run all Candidate Agents & Hypotheses across Dev (75%) and Lockbox (25%)."""
    days = sorted(df["tday"].dropna().unique())
    split_idx = int(len(days) * 0.75)
    dev_days = set(days[:split_idx])
    lkb_days = set(days[split_idx:])

    is_dev = df["tday"].isin(dev_days) & (df["in_active_hrs"] == 1)
    is_lkb = df["tday"].isin(lkb_days) & (df["in_active_hrs"] == 1)
    print(f"[Split] Dev: {len(dev_days)} days ({days[0].date()}..{days[split_idx-1].date()}) | "
          f"Lockbox: {len(lkb_days)} days ({days[split_idx].date()}..{days[-1].date()})\n")

    # Reusable condition blocks
    near_1m_ema9_short = (df["high"] >= df["ema9_1m"] - 0.15 * df["atr_14"]) & (df["close"] < df["ema9_1m"])
    near_1m_ema9_long = (df["low"] <= df["ema9_1m"] + 0.15 * df["atr_14"]) & (df["close"] > df["ema9_1m"])
    near_1m_ema20_short = (df["high"] >= df["ema20_1m"] - 0.15 * df["atr_14"]) & (df["close"] < df["ema20_1m"])

    # Room to Daily ATR 100% / 80% exhaustion veto
    not_at_datr100_lo = (df["close"] - df["datr_100_lo"]) > 0.5 * df["atr_14"]
    not_at_datr80_lo = (df["close"] - df["datr_80_lo"]) > 0.5 * df["atr_14"]
    not_at_datr100_hi = (df["datr_100_hi"] - df["close"]) > 0.5 * df["atr_14"]

    # VWAP band width (tight <= 75 pts vs wide > 75 pts)
    vwap_tight = (df["vwap_std"] > 5.0) & (df["vwap_std"] <= 75.0)
    vwap_wide = df["vwap_std"] > 75.0

    # Above ETH PDH/PWH support check (blocking shorts sitting right above ETH PDH/PWH)
    above_pwh_support = (df["close"] >= df["eth_pwh"]) & ((df["close"] - df["eth_pwh"]) <= 1.0 * df["atr_14"])
    above_pdh_support = (df["close"] >= df["eth_pdh"]) & ((df["close"] - df["eth_pdh"]) <= 1.0 * df["atr_14"])
    no_eth_floor_block = ~(above_pwh_support | above_pdh_support)

    tests: list[tuple[str, pd.Series, int, float, float]] = [
        # --- CANDIDATE #1: MTF EMA Pullback (Shorts & Longs) ---
        ("C1a: Short 1m EMA9 PB (bear_stack)", (df["bear_stack"] == 1) & near_1m_ema9_short, -1, 1.0, 1.5),
        ("C1b: Short 1m EMA9 PB (bear_1m2m)", (df["bear_1m2m"] == 1) & near_1m_ema9_short, -1, 1.0, 1.5),
        ("C1c: Short 1m EMA20 PB (bear_stack)", (df["bear_stack"] == 1) & near_1m_ema20_short, -1, 1.0, 1.5),
        ("C1d: C1a + No ATR100 Lo Exhaustion", (df["bear_stack"] == 1) & near_1m_ema9_short & not_at_datr100_lo, -1, 1.0, 1.5),
        ("C1e: C1a + No ATR80 Lo Exhaustion", (df["bear_stack"] == 1) & near_1m_ema9_short & not_at_datr80_lo, -1, 1.0, 1.5),
        ("C1f: C1a + No 5m SMA54 Chop Zone", (df["bear_stack"] == 1) & near_1m_ema9_short & (df["in_5m_sma54_chop"] == 0), -1, 1.0, 1.5),
        ("C1g: C1a + Outside Open Buffer", (df["bear_stack"] == 1) & near_1m_ema9_short & (df["is_open_buffer"] == 0), -1, 1.0, 1.5),
        ("C1h: C1a + No ETH PDH/PWH Floor", (df["bear_stack"] == 1) & near_1m_ema9_short & no_eth_floor_block, -1, 1.0, 1.5),
        ("C1i: C1a + NO Bull RSI Div", (df["bear_stack"] == 1) & near_1m_ema9_short & (df["bull_rsi_div_recent"] == 0), -1, 1.0, 1.5),
        ("C1j: C1a + WITH Bull RSI Div (check)", (df["bear_stack"] == 1) & near_1m_ema9_short & (df["bull_rsi_div_recent"] == 1), -1, 1.0, 1.5),
        ("C1k: C1a in Tight VWAP (<75pt)", (df["bear_stack"] == 1) & near_1m_ema9_short & vwap_tight, -1, 1.0, 1.5),
        ("C1l: C1a in Wide VWAP (>75pt)", (df["bear_stack"] == 1) & near_1m_ema9_short & vwap_wide, -1, 1.0, 1.5),
        ("C1m: Long 1m EMA9 PB (bull_stack)", (df["bull_stack"] == 1) & near_1m_ema9_long, 1, 1.0, 1.5),
        ("C1n: Long 1m EMA9 PB + No ATR100 Hi", (df["bull_stack"] == 1) & near_1m_ema9_long & not_at_datr100_hi, 1, 1.0, 1.5),

        # --- CANDIDATE #2: Daily ATR 100% & 80% Wick Reversals ---
        ("C2a: Long Wick Reject ATR 100% Lo", (df["low"] <= df["datr_100_lo"] + 0.15 * df["atr_14"]) & (df["close"] > df["datr_100_lo"]), 1, 1.5, 2.0),
        ("C2b: Short Wick Reject ATR 100% Hi", (df["high"] >= df["datr_100_hi"] - 0.15 * df["atr_14"]) & (df["close"] < df["datr_100_hi"]), -1, 1.5, 2.0),
        ("C2c: Long Wick Reject ATR 80% Lo", (df["low"] <= df["datr_80_lo"] + 0.15 * df["atr_14"]) & (df["close"] > df["datr_80_lo"]), 1, 1.5, 2.0),
        ("C2d: Short Wick Reject ATR 80% Hi", (df["high"] >= df["datr_80_hi"] - 0.15 * df["atr_14"]) & (df["close"] < df["datr_80_hi"]), -1, 1.5, 2.0),

        # --- CANDIDATE #3: Confluence Density (Chop vs. Trending Regime) ---
        ("C3a: Short Confl>=3 in BEAR Trend", (df["res_confluence"] >= 3) & (df["bear_stack"] == 1) & (df["upper_wick_ratio"] >= 0.35), -1, 1.0, 1.5),
        ("C3b: Short Confl>=3 in CHOP (control)", (df["res_confluence"] >= 3) & (df["bear_stack"] == 0) & (df["bull_stack"] == 0) & (df["upper_wick_ratio"] >= 0.35), -1, 1.0, 1.5),
        ("C3c: Long Confl>=3 in BULL Trend", (df["sup_confluence"] >= 3) & (df["bull_stack"] == 1) & (df["lower_wick_ratio"] >= 0.35), 1, 1.0, 1.5),
        ("C3d: Long Confl>=3 in CHOP (control)", (df["sup_confluence"] >= 3) & (df["bear_stack"] == 0) & (df["bull_stack"] == 0) & (df["lower_wick_ratio"] >= 0.35), 1, 1.0, 1.5),

        # --- CANDIDATE #4: 1m RSI 40/60 & 5m EMA 40 ---
        ("C4a: Long Bounce off RSI 40 (38-42)", (df["rsi_14"].shift(1) <= 42) & (df["rsi_14"].shift(1) >= 36) & (df["rsi_14"] > df["rsi_14"].shift(1)) & (df["bear_stack"] == 0), 1, 1.0, 1.5),
        ("C4b: Short Reject RSI 60 (58-64)", (df["rsi_14"].shift(1) >= 58) & (df["rsi_14"].shift(1) <= 64) & (df["rsi_14"] < df["rsi_14"].shift(1)) & (df["bull_stack"] == 0), -1, 1.0, 1.5),
        ("C4c: Long Bounce off 5m EMA40 (bull5m)", (df["ema9_5m"] > df["ema20_5m"]) & (df["low"] <= df["ema40_5m"] + 0.15 * df["atr_14"]) & (df["close"] > df["ema40_5m"]), 1, 1.5, 2.0),

        # --- VWAP BAND PING-PONG (All 4 Sigmas + VWAP in Tight vs Wide) ---
        ("V1a: Long Reject VWAP -1σ (Tight)", vwap_tight & (df["low"] <= df["vwap_dn1"] + 0.15 * df["atr_14"]) & (df["close"] > df["vwap_dn1"]), 1, 1.0, 1.5),
        ("V1b: Long Reject VWAP -2σ (All)", (df["low"] <= df["vwap_dn2"] + 0.15 * df["atr_14"]) & (df["close"] > df["vwap_dn2"]), 1, 1.5, 2.0),
        ("V1c: Short Reject VWAP +1σ (Tight)", vwap_tight & (df["high"] >= df["vwap_up1"] - 0.15 * df["atr_14"]) & (df["close"] < df["vwap_up1"]), -1, 1.0, 1.5),
        ("V1d: Short Reject VWAP +2σ (All)", (df["high"] >= df["vwap_up2"] - 0.15 * df["atr_14"]) & (df["close"] < df["vwap_up2"]), -1, 1.5, 2.0),

        # --- EMA-STACK VETO CHECK ON LONG MEAN-REVERSION ---
        ("MR1: Long MR (vwap_z<-1.5) ALL", (df["vwap_z"] < -1.5) & (df["close"] > df["open"]), 1, 1.5, 2.0),
        ("MR2: Long MR + Veto bear_stack", (df["vwap_z"] < -1.5) & (df["close"] > df["open"]) & (df["bear_stack"] == 0), 1, 1.5, 2.0),
    ]

    rows = []
    for name, mask, side, stp, tgt in tests:
        dev_res = eval_trigger(df, mask & is_dev, side, stp, tgt)
        lkb_res = eval_trigger(df, mask & is_lkb, side, stp, tgt)
        rows.append({
            "Hypothesis": name,
            "Dev_N": dev_res["n"],
            "Dev_Win%": dev_res["win_pct"],
            "Dev_EV_R": dev_res["ev_r"],
            "Dev_PF": dev_res["pf"],
            "Lkb_N": lkb_res["n"],
            "Lkb_Win%": lkb_res["win_pct"],
            "Lkb_EV_R": lkb_res["ev_r"],
            "Lkb_PF": lkb_res["pf"],
        })

    res_df = pd.DataFrame(rows)
    return res_df


def main():
    parser = argparse.ArgumentParser(description="Validate Feruza voice-journal hypotheses.")
    parser.add_argument("--data", type=Path, default=None, help="Path to historical 1m NQ parquet/csv.")
    args = parser.parse_args()

    df = load_nq_1m(args.data)
    df = build_features(df)
    report = run_suite(df)

    pd.set_option("display.max_rows", 100)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print(report.to_string(index=False))

    out_csv = Path("data/voice_hypotheses_report.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_csv, index=False)
    print(f"\n[Saved] {out_csv}")


if __name__ == "__main__":
    main()