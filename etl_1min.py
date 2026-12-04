import argparse
from pathlib import Path
import numpy as np
import pandas as pd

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
    """Compute 1m, 2m, and 5m EMA 9 & 20 using bar-end timestamps (zero lookahead)."""
    df = df.set_index("bar_end_et")

    # 1-minute EMAs
    df["ema9_1m"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema20_1m"] = df["close"].ewm(span=20, adjust=False).mean()

    # 2-minute and 5-minute EMAs (closed='right', label='right' matches bar_end_et)
    for tf, label in [("2min", "2m"), ("5min", "5m")]:
        res = df["close"].resample(tf, closed="right", label="right").last().dropna()
        ema9 = res.ewm(span=9, adjust=False).mean()
        ema20 = res.ewm(span=20, adjust=False).mean()
        df[f"ema9_{label}"] = ema9.reindex(df.index, method="ffill")
        df[f"ema20_{label}"] = ema20.reindex(df.index, method="ffill")

    return df.reset_index()


def add_globex_vwap_and_atr(df: pd.DataFrame) -> pd.DataFrame:
    """Compute session-reset Globex VWAP (18:00 ET) with 1/2/3 std dev bands and ATR(14)."""
    # Shift +6h so 18:00 ET belongs to the next calendar day's trading session
    df["trading_day"] = (df["bar_end_et"] + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    pv2 = (tp ** 2) * df["volume"]

    grp = df.groupby("trading_day", sort=False)
    cum_vol = grp["volume"].cumsum().replace(0, np.nan)
    cum_pv = pv.groupby(df["trading_day"], sort=False).cumsum()
    cum_pv2 = pv2.groupby(df["trading_day"], sort=False).cumsum()

    df["vwap"] = cum_pv / cum_vol
    var = (cum_pv2 / cum_vol) - (df["vwap"] ** 2)
    df["vwap_std"] = np.sqrt(np.maximum(var, 0.0))

    for k in (1, 2, 3):
        df[f"vwap_up{k}"] = df["vwap"] + k * df["vwap_std"]
        df[f"vwap_dn{k}"] = df["vwap"] - k * df["vwap_std"]

    # 1-minute Wilder ATR(14)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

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