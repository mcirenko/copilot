"""
Tick-to-1-Second Microstructure ETL (Phase 3)
=============================================

Design Decisions & Summary:
* Read-Only Source: Streams directly from `quant4\data\<SYMBOL>_ticks_master.csv`
  without modifying source files or touching the `raw` subfolder.
* Out-of-Core Processing (DuckDB): Aggregates multi-gigabyte tick CSVs directly
  to ZSTD-compressed Parquet using DuckDB with disk-spill enabled, keeping RAM
  usage low even on a full year of NQ/ES/YM ticks.
* Zero-Lookahead Timestamp Alignment: Truncates `timestamp_utc` to 1-second
  buckets and shifts +1 second to produce `sec_end_utc` / `sec_end_et` (matching
  the bar-end convention used in `etl_1min.py` so 1s bars roll up cleanly into
  1m bars without boundary leakage).
* Deterministic Ordering: Uses `(timestamp_utc, source_line)` inside `arg_min` /
  `arg_max` so open, close, and end-of-second quotes are exact even when multiple
  prints share the same millisecond timestamp.
* Quote-Test Order Flow: Classifies each print as buyer-initiated (`last >= ask`),
  seller-initiated (`last <= bid`), or unknown (inside spread or locked/crossed
  quote) to compute 1-second `buy_v`, `sell_v`, `unk_v`, and `delta`.
* Microstructure Features: Extracts trade intensity (`ntr`), volume (`v`),
  average and max print size (`avg_sz`, `max_sz`), large-print count, and
  inside spread statistics (`spread_mean`, `spread_max`).
* Built-in Quote Health Check: Prints the percentage of valid quotes (`ask > bid`)
  after each run so you can verify whether historical NQ quotes are clean.
"""

import argparse
import time
from pathlib import Path
import duckdb

SRC_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\quant4\data")
OUT_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
TMP_DIR = OUT_DIR / "duckdb_tmp"

# Threshold for counting "large" institutional prints per instrument
LARGE_PRINT_THRESHOLD = {
    "NQ": 5,
    "ES": 25,
    "YM": 10,
}


def process_symbol(symbol: str, memory_limit: str) -> None:
    src_csv = SRC_DIR / f"{symbol}_ticks_master.csv"
    if not src_csv.exists():
        print(f"[SKIP] Source file not found: {src_csv}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = OUT_DIR / f"{symbol}_1s_micro.parquet"

    large_sz = LARGE_PRINT_THRESHOLD.get(symbol.upper(), 10)
    t0 = time.time()
    print(f"\n[{symbol}] Streaming {src_csv.name} -> {out_parquet.name} ...")

    # Use an in-memory DuckDB instance configured with a local spill directory
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET temp_directory = '{TMP_DIR.as_posix()}';")
    con.execute("SET TimeZone = 'America/New_York';")

    # Core streaming aggregation query:
    # 1. Parse CSV with explicit types to avoid type-inference overhead/errors.
    # 2. Bucket each tick into its 1-second bar-end timestamp (UTC).
    # 3. Aggregate OHLC, volume, trade count, quote-test delta, print sizes, and spreads.
    # 4. Write directly to ZSTD-compressed Parquet sorted by time.
    query = f"""
    COPY (
        WITH raw_ticks AS (
            SELECT
                CAST(timestamp_utc AS TIMESTAMPTZ) AS ts_utc,
                CAST(source_line AS BIGINT)        AS source_line,
                CAST(contract AS VARCHAR)          AS contract,
                CAST(last AS DOUBLE)               AS last,
                CAST(bid AS DOUBLE)                AS bid,
                CAST(ask AS DOUBLE)                AS ask,
                CAST(volume AS BIGINT)             AS volume
            FROM read_csv(
                '{src_csv.as_posix()}',
                header = true,
                delim = ',',
                columns = {{
                    'timestamp_et': 'VARCHAR',
                    'timestamp_utc': 'VARCHAR',
                    'contract': 'VARCHAR',
                    'source_line': 'BIGINT',
                    'last': 'DOUBLE',
                    'bid': 'DOUBLE',
                    'ask': 'DOUBLE',
                    'volume': 'BIGINT'
                }}
            )
            WHERE volume > 0
        ),
        bucketed AS (
            SELECT
                -- Bar-end timestamp: e.g. 18:00:00.016 -> 18:00:01
                date_trunc('second', ts_utc) + INTERVAL 1 SECOND AS sec_end_utc,
                ts_utc,
                source_line,
                contract,
                last,
                bid,
                ask,
                volume,
                -- Quote-test aggressor classification (only when quote is uncrossed)
                CASE WHEN ask > bid AND last >= ask THEN volume ELSE 0 END AS buy_v,
                CASE WHEN ask > bid AND last <= bid THEN volume ELSE 0 END AS sell_v,
                CASE WHEN NOT (ask > bid AND (last >= ask OR last <= bid)) THEN volume ELSE 0 END AS unk_v,
                CASE WHEN ask > bid THEN 1 ELSE 0 END AS valid_quote,
                CASE WHEN ask >= bid THEN (ask - bid) ELSE NULL END AS spread
            FROM raw_ticks
        )
        SELECT
            sec_end_utc,
            -- Convert bar-end to Eastern Time for human readability and session grouping
            (sec_end_utc AT TIME ZONE 'America/New_York') AS sec_end_et,
            -- Shift +6 hours so 18:00 ET Globex open maps to the next calendar trading_day
            strftime((sec_end_utc AT TIME ZONE 'America/New_York') + INTERVAL 6 HOUR, '%Y-%m-%d') AS trading_day,

            -- Active contract at the end of the second
            arg_max(contract, (ts_utc, source_line)) AS contract,

            -- 1-second OHLC ordered deterministically by (timestamp_utc, source_line)
            arg_min(last, (ts_utc, source_line)) AS o,
            max(last)                            AS h,
            min(last)                            AS l,
            arg_max(last, (ts_utc, source_line)) AS c,

            -- Volume and trade intensity
            sum(volume)                          AS v,
            count(*)                             AS ntr,
            sum(volume) * 1.0 / count(*)         AS avg_sz,
            max(volume)                          AS max_sz,
            sum(CASE WHEN volume >= {large_sz} THEN 1 ELSE 0 END) AS large_ntr,

            -- Quote-test order flow
            sum(buy_v)                           AS buy_v,
            sum(sell_v)                          AS sell_v,
            sum(unk_v)                           AS unk_v,
            sum(buy_v) - sum(sell_v)             AS delta,

            -- End-of-second inside quote and spread statistics
            arg_max(bid, (ts_utc, source_line))  AS bid,
            arg_max(ask, (ts_utc, source_line))  AS ask,
            avg(spread)                          AS spread_mean,
            max(spread)                          AS spread_max,

            -- Fraction of prints in this second with a clean (ask > bid) quote
            avg(valid_quote)                     AS valid_quote_ratio
        FROM bucketed
        GROUP BY sec_end_utc
        ORDER BY sec_end_utc
    )
    TO '{out_parquet.as_posix()}'
    (FORMAT PARQUET, COMPRESSION ZSTD);
    """

    con.execute(query)

    # Run a fast metadata & quote-health verification on the written Parquet file
    stats = con.execute(f"""
        SELECT
            count(*)                       AS n_rows,
            count(DISTINCT trading_day)    AS n_days,
            min(trading_day)               AS first_day,
            max(trading_day)               AS last_day,
            round(avg(valid_quote_ratio) * 100, 2) AS pct_valid_quotes
        FROM read_parquet('{out_parquet.as_posix()}')
    """).fetchone()

    con.close()

    elapsed = time.time() - t0
    size_mb = out_parquet.stat().st_size / (1024 * 1024)
    print(f"[{symbol}] Done in {elapsed:.1f}s | Size: {size_mb:.1f} MB")
    print(f"       Rows (1s bars): {stats[0]:,} | Trading Days: {stats[1]} ({stats[2]} -> {stats[3]})")
    print(f"       Valid Quote Ratio (ask > bid): {stats[4]}%")


def main():
    parser = argparse.ArgumentParser(description="Stream-aggregate tick CSVs into 1-second Parquet.")
    parser.add_argument("--symbol", default=None, help="Single symbol to process (NQ, ES, YM)")
    parser.add_argument("--all", action="store_true", help="Process NQ, ES, and YM sequentially")
    parser.add_argument("--mem", default="8GB", help="DuckDB memory limit (default: 8GB)")
    args = parser.parse_args()

    symbols = ["NQ", "ES", "YM"] if args.all else [args.symbol or "NQ"]
    for sym in symbols:
        process_symbol(sym.upper(), memory_limit=args.mem)


if __name__ == "__main__":
    main()