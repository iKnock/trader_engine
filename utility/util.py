import json
import logging
from datetime import datetime as dt, timezone as tz
from pathlib import Path

import pandas as pd
import requests

import utility.constants as const

logger = logging.getLogger(__name__)


def resolve_raw_csv_path(exchange, file_name):
    """Resolve raw CSV path under RAW_DATA_DIR, matching exchange folder case-insensitively."""
    exchange_str = str(exchange)
    candidates = [
        const.RAW_DATA_DIR / exchange_str / str(file_name),
        const.RAW_DATA_DIR / exchange_str.capitalize() / str(file_name),
        const.RAW_DATA_DIR / exchange_str.lower() / str(file_name),
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def read_csv_last_date(exchange, file_name):
    full_path = resolve_raw_csv_path(exchange, file_name)
    if not full_path.exists():
        raise FileNotFoundError(f"No CSV file exists at {full_path}")

    df_candle = pd.read_csv(full_path, header=None)
    if df_candle.empty:
        return ""

    formatted_date = pd.to_datetime(df_candle.iloc[-1, 0], unit="ms", utc=True)
    return formatted_date.strftime("%Y-%m-%d %H:%M:%S")


def read_csv_df(csv_path):
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"No CSV file exists at {p}")

    # Peek first row to check whether the file has a header or raw numeric OHLCV rows
    sample = pd.read_csv(p, nrows=1, header=None)
    first_val = sample.iloc[0, 0]
    has_header = isinstance(first_val, str) and not first_val.replace(".", "", 1).isdigit()
    df_candle = pd.read_csv(p, header=0 if has_header else None)
    return format_candle_data(df_candle)


def format_candle_data(df):
    df_candle = df.copy()
    if df_candle.shape[1] < 6:
        raise ValueError(f"Expected at least 6 OHLCV columns, got {df_candle.shape[1]}")

    df_candle = df_candle.iloc[:, :6]
    df_candle.columns = ["TIMESTAMP", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]

    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]:
        df_candle[col] = pd.to_numeric(df_candle[col], errors="coerce")

    timestamps = pd.to_numeric(df_candle["TIMESTAMP"], errors="coerce")
    if timestamps.notna().all():
        df_candle["DATE"] = pd.to_datetime(timestamps, utc=True, unit="ms")
    else:
        df_candle["DATE"] = pd.to_datetime(df_candle["TIMESTAMP"], utc=True)

    df_candle = df_candle.drop(columns=["TIMESTAMP"]).set_index("DATE")
    return df_candle


def convert_df_timezone(data_frame, target_tz=None):
    target_tz = target_tz or const.timezone
    df = data_frame.copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    df.index = idx.tz_convert(target_tz)
    df.index.name = "DATE"
    return df


def run_query(host, sql_query, timeout=15):
    query_params = {"query": sql_query, "fmt": "json"}
    try:
        response = requests.get(f"{host.rstrip('/')}/exec", params=query_params, timeout=timeout)
        response.raise_for_status()
        json_response = response.json()
        logger.debug("QuestDB query response keys: %s", list(json_response.keys()))
        return json_response
    except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
        logger.error("QuestDB query failed: %s", e)
        raise RuntimeError(f"QuestDB query failed: {e}") from e


def timeframe_to_minutes(timeframe):
    """Convert a CCXT-style timeframe string (e.g. '15m', '1h', '1d') to minutes."""
    tf = str(timeframe).strip().lower()
    unit = tf[-1]
    value = int(tf[:-1])
    multipliers = {"m": 1, "h": 60, "d": 1440, "w": 10080}
    if unit not in multipliers:
        raise ValueError(f"Unsupported timeframe unit in '{timeframe}'")
    return value * multipliers[unit]


def periods_per_year(timeframe=None, asset_class=None):
    """Calculate the number of candle periods per year for KPI annualization."""
    tf_minutes = timeframe_to_minutes(timeframe or const.candle_size)
    cls = (asset_class or const.asset_class).lower()
    if cls == "equity":
        # 252 trading days * 6.5 hours (390 minutes) per day
        return (252 * 390) / tf_minutes
    # Default: 24/7 crypto market (365 days * 1440 minutes)
    return (365 * 1440) / tf_minutes


def calc_limit(since, timeframe=None):
    """Calculate the number of candles between `since` (UTC string) and now (UTC)."""
    now = dt.now(tz.utc)
    since_date = dt.strptime(since, "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz.utc)
    duration_minutes = max(0.0, (now - since_date).total_seconds() / 60.0)
    tf_minutes = timeframe_to_minutes(timeframe or const.candle_size)
    limit = max(1, int(duration_minutes / tf_minutes))
    logger.debug("Calculated candle limit=%d for since=%s timeframe=%s", limit, since, timeframe or const.candle_size)
    return limit
