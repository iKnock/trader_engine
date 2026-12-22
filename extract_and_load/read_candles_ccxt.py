import csv
import logging
import os
import time
from datetime import datetime as dt, timedelta as td, timezone as tz
from pathlib import Path

import requests

import utility.constants as const
import utility.util as util

logger = logging.getLogger(__name__)


def retry_fetch_ohlcv(exchange, max_retries, symbol, timeframe, since, limit):
    """Fetch OHLCV candles from CCXT exchange with exponential backoff retries."""
    last_error = None
    for attempt in range(1, max(1, max_retries) + 1):
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since, limit)
            return ohlcv
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Attempt %d/%d failed fetching %s %s OHLCV: %s",
                attempt,
                max_retries,
                symbol,
                timeframe,
                exc,
            )
            if attempt < max_retries:
                time.sleep(min(2 ** (attempt - 1), 10))
    raise RuntimeError(
        f"Failed to fetch {timeframe} {symbol} OHLCV after {max_retries} attempts"
    ) from last_error


def scrape_ohlcv(exchange, max_retries, symbol, timeframe, since, limit):
    """Paginate backward from now until `since` (ms epoch) in chunks of up to 1000 candles."""
    now = dt.now(tz.utc)
    opti_limit = min(1000, max(1, int(limit))) if limit else 1000
    tf_minutes = util.timeframe_to_minutes(timeframe)
    dur_in_days = (opti_limit * tf_minutes) / 1440.0

    fetch_since_dt = now - td(days=dur_in_days)
    fetch_since = int(fetch_since_dt.timestamp() * 1000)

    all_ohlcv = []
    reached_checkpoint = False
    while True:
        ohlcv = retry_fetch_ohlcv(exchange, max_retries, symbol, timeframe, fetch_since, opti_limit)
        if not ohlcv:
            logger.warning("%s returned no market data for since=%s", symbol, fetch_since)
            break

        dur_in_ms = int(dur_in_days * 24 * 60 * 60 * 1000)
        fetch_since = int(fetch_since - dur_in_ms)
        all_ohlcv = ohlcv + all_ohlcv

        logger.info(
            "Fetched %d %s candles (%s -> %s)",
            len(all_ohlcv),
            symbol,
            exchange.iso8601(all_ohlcv[0][0]),
            exchange.iso8601(all_ohlcv[-1][0]),
        )

        if reached_checkpoint:
            break
        if since >= fetch_since:
            fetch_since = since
            reached_checkpoint = True

    return all_ohlcv


def write_to_csv(filename, exchange, data, symbol, append=False):
    """Write or append OHLCV rows to raw CSV under RAW_DATA_DIR/<exchange>/<filename>."""
    full_path = util.resolve_raw_csv_path(exchange, filename)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append and full_path.exists() else "w"

    with Path(full_path).open(mode, newline="") as output_file:
        csv_writer = csv.writer(output_file, delimiter=",", quotechar='"', quoting=csv.QUOTE_MINIMAL)
        csv_writer.writerows(data)

    return full_path


def scrape_candles_to_csv(filename, exchange, max_retries, symbol, timeframe, since, limit, append=False, ingest_questdb=True):
    if isinstance(since, str):
        since = exchange.parse8601(since)

    ohlcv = scrape_ohlcv(exchange, max_retries, symbol, timeframe, since, limit)
    if ohlcv:
        full_path = write_to_csv(filename, exchange, ohlcv, symbol, append)
        if ingest_questdb:
            import_csv_to_quest_db(full_path, drop_existing=not append)
        logger.info(
            "Saved %d candles (%s -> %s) to %s",
            len(ohlcv),
            exchange.iso8601(ohlcv[0][0]),
            exchange.iso8601(ohlcv[-1][0]),
            full_path,
        )
        return ohlcv

    logger.warning("No data found for %s on %s", symbol, exchange)
    return []


def import_csv_to_quest_db(file_path, drop_existing=False):
    """Upload a raw CSV file to QuestDB via HTTP /imp."""
    if drop_existing:
        table_name = os.path.basename(os.path.normpath(file_path))
        query = f"DROP TABLE IF EXISTS '{table_name}'"
        delete_resp = util.run_query(const.host, query)
        logger.info("QuestDB drop table response: %s", delete_resp)

    with open(file_path, "rb") as fh:
        response = requests.post(f"{const.host.rstrip('/')}/imp", files={"data": fh}, timeout=30)
        response.raise_for_status()
        logger.info("QuestDB import status=%d for %s", response.status_code, file_path)
        return response


def get_candles(file_name, exchange, max_retries, symbol, candle_size, since, limit, append=False):
    return scrape_candles_to_csv(
        file_name,
        exchange,
        max_retries,
        symbol,
        candle_size,
        since,
        limit,
        append,
    )
