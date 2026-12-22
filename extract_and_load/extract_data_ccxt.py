import logging

import pandas as pd

import config.ccxt_wrapper as ccxt_wrapper
import extract_and_load.read_candles_ccxt as rd
import utility.constants as const
import utility.util as util

logger = logging.getLogger(__name__)


def read_latest_candles():
    exchange = ccxt_wrapper.init_exchange_market(const.exchange)
    try:
        from_date = util.read_csv_last_date(const.exchange, const.file_name)
        if not (from_date and from_date.strip()):
            since = const.since
            append = False
        else:
            since = from_date
            append = True
    except (FileNotFoundError, ValueError):
        since = const.since
        append = False

    return fetch_candles(exchange, since, append)


def fetch_candles(exchange, since, append):
    return rd.get_candles(
        const.file_name,
        exchange,
        const.max_retries,
        const.symbol,
        const.candle_size,
        since,
        util.calc_limit(since),
        append,
    )


def get_order_book(exchange, ticker):
    orderbook = exchange.fetch_order_book(ticker)
    df_bid = pd.DataFrame(orderbook["bids"], columns=["price", "qty"])
    df_ask = pd.DataFrame(orderbook["asks"], columns=["price", "qty"])
    return {"bid_binance": df_bid, "ask_binance": df_ask}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    read_latest_candles()
