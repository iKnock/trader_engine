import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup


def read_candle_yahoo(ticker, yperiod, interval):
    ohlcv_data = {}
    temp = yf.download(ticker, period=yperiod, interval=interval)
    temp.dropna(axis=0, how="any", inplace=True)
    ohlcv_data[ticker] = temp
    return ohlcv_data


def read_crypto_summary_page(url, headers):
    page = requests.get(url, headers=headers, timeout=15)
    page.raise_for_status()
    return BeautifulSoup(page.content, "html.parser")


def crypto_summary(soup):
    tbl = soup.find_all("table", {"class": "W(100%)"})
    table_vals = {}
    index = 0
    for table in tbl:
        for row in table.find_all("tr"):
            table_vals[index] = row.get_text(separator="|").split("|")
            index += 1
    return table_vals


def format_crypto_summary_df(summary_table):
    crypto_summary_df = pd.DataFrame(summary_table.values())
    if crypto_summary_df.shape[1] >= 2:
        crypto_summary_df.drop(crypto_summary_df.columns[[-1, -2]], axis=1, inplace=True)

    new_header = crypto_summary_df.iloc[0]
    crypto_summary_df = crypto_summary_df[1:].copy()
    crypto_summary_df.columns = new_header
    return crypto_summary_df


def get_yahoo_hourly_candle(tickers=None, period="60d", interval="15m"):
    tickers = tickers or ["GBPJPY=X"]
    yfinance_ohlcv = {}
    for ticker in tickers:
        yfinance_ohlcv[ticker] = read_candle_yahoo(ticker, period, interval)
    return yfinance_ohlcv


# Backward-compatible alias for previous typo
get_yahoo_hourl_candle = get_yahoo_hourly_candle


if __name__ == "__main__":
    get_yahoo_hourly_candle()
