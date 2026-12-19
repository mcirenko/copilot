import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from features.indicators import (
    compute_globex_vwap,
    compute_mtf_emas,
    compute_trading_day,
    compute_wilder_atr,
)

SRC_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\quant4\data")
OUT_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")


def back_adjust_rolls(df: pd.DataFrame) -> pd.DataFrame:
    """Additive back-adjustment across quarterly contract rolls."""
    df = df.copy()
    roll_mask = (df["contract"] != df["contract"].shift(1)) & (df.index > 0)
    df["is_roll_bar"] = roll_mask

    # Gap at roll boundary: new contract open minus prior contract close
    gaps = np.where(roll_mask, df["open"] - df["close"].shift(1), 0.0)
    # Cumulative shift applied backwards so the most recent contract stays at raw prices
    cum_adj = pd.Series(gaps[::-1]).cumsum().values[::-1]
    cum_adj = np.roll(cum_adj, -1)
    cum_adj[-1] = 0.0

    for col in ["open", "high", "low", "close"]:
        df[col] = df[col] + cum_adj

    return df


def add_mtf_emas(df: pd.DataFrame) -> pd.DataFrame:
    r"""Compute 1m, 2m, and 5m EMA 9 & 20 using bar-end timestamps (zero lookahead)."""
    df = df.copy()
    for col, ser in compute_mtf_emas(df, tfs=(1, 2, 5), spans=(9, 20), bfill_htf=False).items():
        df[col] = ser
    return df


def add_globex_vwap_and_atr(df: pd.DataFrame) -> pd.DataFrame:
    r"""Compute session-reset Globex VWAP (18:00 ET) with 1/2/3 std dev bands and ATR(14)."""
    df = df.copy()
    df["trading_day"] = compute_trading_day(df["bar_end_et"])
    for col, ser in compute_globex_vwap(
        df, trading_day=df["trading_day"], bands=(1, 2, 3), fill_zero_vol=True
    ).items():
        df[col] = ser
    df["atr_14"] = compute_wilder_atr(df, period=14)
    return df


def build_stratified_sample(
    df: pd.DataFrame,
    out_csv: Path,
    n_per_bucket: int = 12,
    min_date: str = "2025-12-04",
) -> None:
    """Select 36 balanced days across Low Vol (<30), High Vol (30+), and Mixed regimes."""
    t = df["bar_end_et"].dt.time
    eth_mask = (t >= pd.to_datetime("07:00").time()) & (t <= pd.to_datetime("09:00").time())
    rth_mask = (t >= pd.to_datetime("09:30").time()) & (t <= pd.to_datetime("16:00").time())

    eth_atr = df[eth_mask].groupby("trading_day")["atr_14"].median().rename("eth_atr")
    rth_atr = df[rth_mask].groupby("trading_day")["atr_14"].median().rename("rth_atr")
    rth_bars = df[rth_mask].groupby("trading_day").size().rename("rth_bars")

    summary = pd.concat([eth_atr, rth_atr, rth_bars], axis=1).dropna()
    summary = summary[(summary["rth_bars"] >= 350) & (summary.index >= min_date)].copy()

    summary["bucket"] = np.where(
        summary["rth_atr"] < 30,
        "low_vol",
        np.where(summary["eth_atr"] < 30, "mixed_eth_low_rth_high", "high_vol"),
    )

    picks = []
    for bucket, grp in summary.groupby("bucket"):
        k = min(n_per_bucket, len(grp))
        idx = np.linspace(0, len(grp) - 1, k, dtype=int)
        picks.append(grp.iloc[idx])

    sample_df = pd.concat(picks).sort_index().reset_index()
    sample_df.to_csv(out_csv, index=False)
    print(f"Saved {len(sample_df)} stratified days (from {min_date} onward) to {out_csv}")
    print(sample_df["bucket"].value_counts().to_string())
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="NQ", help="Instrument symbol (NQ, ES, YM)")
    args = parser.parse_args()

    src_file = SRC_DIR / f"{args.symbol}_1min_master.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = OUT_DIR / f"{args.symbol}_1min_features.parquet"

    print(f"Reading {src_file} (read-only)...")
    df = pd.read_csv(src_file)
    df["bar_end_et"] = pd.to_datetime(df["bar_end_et"], utc=True).dt.tz_convert("America/New_York")
    df = df.sort_values("bar_end_et").drop_duplicates(subset=["bar_end_et"]).reset_index(drop=True)

    df = back_adjust_rolls(df)
    df = add_mtf_emas(df)
    df = add_globex_vwap_and_atr(df)

    df.to_parquet(out_parquet, index=False)
    print(f"Wrote {len(df):,} rows to {out_parquet}")

    if args.symbol == "NQ":
        build_stratified_sample(df, OUT_DIR / "suggested_days.csv")


if __name__ == "__main__":
    main()