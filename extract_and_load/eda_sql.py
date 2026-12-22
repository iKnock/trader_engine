import argparse
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

import extract_and_load.load_data as ld
import utility.util as util

logger = logging.getLogger(__name__)


def _load_df_into_sqlite(df: pd.DataFrame) -> sqlite3.Connection:
    """Load an OHLCV DataFrame into an in-memory SQLite table `candles` for SQL EDA."""
    conn = sqlite3.connect(":memory:")
    work = df.copy()
    ts = pd.to_datetime(work.index, utc=True)
    ts_ms = ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")).astype("int64")
    sql_df = pd.DataFrame(
        {
            "ts_ms": ts_ms,
            "ts_iso": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "hour_utc": ts.hour,
            "open": work["OPEN"].astype(float).to_numpy(),
            "high": work["HIGH"].astype(float).to_numpy(),
            "low": work["LOW"].astype(float).to_numpy(),
            "close": work["CLOSE"].astype(float).to_numpy(),
            "volume": work["VOLUME"].astype(float).to_numpy(),
        }
    )
    sql_df.to_sql("candles", conn, index=False, if_exists="replace")
    return conn


def run_sql_eda(
    df: pd.DataFrame,
    expected_timeframe: str = "15m",
    outlier_ret_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Run SQL-based exploratory data analysis and data-quality audits on OHLCV candles.

    Uses SQLite window functions (`LAG`), CTEs, and aggregations to report:
      - Row counts, time span, and duplicate timestamp count
      - OHLC integrity violations (`high < low`, non-positive prices, negative volume)
      - Missing candle gaps exceeding the expected timeframe interval
      - Extreme single-bar return outliers (`|ret| >= outlier_ret_threshold`)
      - Hourly UTC volatility & volume profile
    """
    if df.empty:
        return {"row_count": 0, "status": "empty"}

    expected_gap_ms = util.timeframe_to_minutes(expected_timeframe) * 60 * 1000
    conn = _load_df_into_sqlite(df)
    try:
        summary_row = conn.execute(
            """
            SELECT
                COUNT(*) AS row_count,
                COUNT(DISTINCT ts_ms) AS unique_timestamps,
                MIN(ts_iso) AS start_utc,
                MAX(ts_iso) AS end_utc,
                MIN(close) AS min_close,
                MAX(close) AS max_close,
                AVG(close) AS avg_close,
                SUM(volume) AS total_volume,
                AVG(volume) AS avg_volume
            FROM candles
            """
        ).fetchone()

        anomalies_row = conn.execute(
            """
            SELECT
                SUM(CASE WHEN high < low THEN 1 ELSE 0 END) AS high_below_low,
                SUM(CASE WHEN open <= 0 OR high <= 0 OR low <= 0 OR close <= 0 THEN 1 ELSE 0 END) AS non_positive_prices,
                SUM(CASE WHEN volume < 0 THEN 1 ELSE 0 END) AS negative_volume
            FROM candles
            """
        ).fetchone()

        gaps_rows = conn.execute(
            """
            WITH lagged AS (
                SELECT
                    ts_iso,
                    ts_ms,
                    LAG(ts_ms) OVER (ORDER BY ts_ms) AS prev_ts_ms,
                    LAG(ts_iso) OVER (ORDER BY ts_ms) AS prev_ts_iso
                FROM candles
            )
            SELECT prev_ts_iso, ts_iso, (ts_ms - prev_ts_ms) AS gap_ms
            FROM lagged
            WHERE prev_ts_ms IS NOT NULL AND (ts_ms - prev_ts_ms) > ?
            ORDER BY gap_ms DESC
            LIMIT 10
            """,
            (expected_gap_ms,),
        ).fetchall()

        total_gaps = conn.execute(
            """
            WITH lagged AS (
                SELECT ts_ms, LAG(ts_ms) OVER (ORDER BY ts_ms) AS prev_ts_ms
                FROM candles
            )
            SELECT COUNT(*)
            FROM lagged
            WHERE prev_ts_ms IS NOT NULL AND (ts_ms - prev_ts_ms) > ?
            """,
            (expected_gap_ms,),
        ).fetchone()[0]

        outlier_rows = conn.execute(
            """
            WITH rets AS (
                SELECT
                    ts_iso,
                    close,
                    LAG(close) OVER (ORDER BY ts_ms) AS prev_close
                FROM candles
            )
            SELECT
                ts_iso,
                close,
                prev_close,
                (close - prev_close) / prev_close AS bar_ret
            FROM rets
            WHERE prev_close IS NOT NULL AND prev_close > 0
              AND ABS((close - prev_close) / prev_close) >= ?
            ORDER BY ABS((close - prev_close) / prev_close) DESC
            LIMIT 10
            """,
            (float(outlier_ret_threshold),),
        ).fetchall()

        hourly_rows = conn.execute(
            """
            SELECT
                hour_utc,
                COUNT(*) AS bars,
                AVG((high - low) / NULLIF(close, 0)) AS avg_range_pct,
                AVG(volume) AS avg_volume
            FROM candles
            GROUP BY hour_utc
            ORDER BY hour_utc ASC
            """
        ).fetchall()
    finally:
        conn.close()

    return {
        "summary": {
            "row_count": int(summary_row[0]),
            "unique_timestamps": int(summary_row[1]),
            "duplicate_timestamps": int(summary_row[0] - summary_row[1]),
            "start_utc": summary_row[2],
            "end_utc": summary_row[3],
            "min_close": float(summary_row[4]),
            "max_close": float(summary_row[5]),
            "avg_close": float(summary_row[6]),
            "total_volume": float(summary_row[7]),
            "avg_volume": float(summary_row[8]),
        },
        "data_quality": {
            "high_below_low": int(anomalies_row[0] or 0),
            "non_positive_prices": int(anomalies_row[1] or 0),
            "negative_volume": int(anomalies_row[2] or 0),
            "expected_timeframe": expected_timeframe,
            "missing_candle_gaps": int(total_gaps),
            "top_gaps": [
                {"from_utc": r[0], "to_utc": r[1], "gap_minutes": round(r[2] / 60000.0, 2)}
                for r in gaps_rows
            ],
        },
        "return_outliers": [
            {"ts_utc": r[0], "close": float(r[1]), "prev_close": float(r[2]), "bar_ret": float(r[3])}
            for r in outlier_rows
        ],
        "hourly_profile_utc": [
            {
                "hour_utc": int(r[0]),
                "bars": int(r[1]),
                "avg_range_pct": float(r[2] or 0.0),
                "avg_volume": float(r[3] or 0.0),
            }
            for r in hourly_rows
        ],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run SQL-powered exploratory data analysis on OHLCV data")
    parser.add_argument("--source", choices=["csv", "questdb"], default="csv")
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--outlier-threshold", type=float, default=0.05)
    parser.add_argument("--save-json", default=None, help="Optional path to save JSON EDA report")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    df = ld.load_data(source=args.source, csv_path=args.csv_path)
    report = run_sql_eda(df, expected_timeframe=args.timeframe, outlier_ret_threshold=args.outlier_threshold)
    text = json.dumps(report, indent=2)
    if args.save_json:
        out = Path(args.save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        logger.info("Saved SQL EDA report to %s", out)
    print(text)
