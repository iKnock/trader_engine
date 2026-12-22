import logging
from datetime import datetime as dt, timezone as tz

import numpy as np

import extract_and_load.load_data as ld
import transformer.renko as rnk
import utility.constants as const
from strategy.base import BaseStrategy, fee_rate

logger = logging.getLogger(__name__)


def obv(data_fr):
    """Calculate On-Balance Volume (OBV)."""
    df = data_fr.copy()
    daily_ret = df["CLOSE"].pct_change()
    direction = np.where(daily_ret >= 0, 1, -1)
    if len(direction) > 0:
        direction[0] = 0
    vol_adj = df["VOLUME"].to_numpy(dtype=float) * direction
    return np.cumsum(vol_adj)


def merge_dfs(df_intra_day):
    """Merge Renko brick counts onto the intraday OHLCV DataFrame and compute OBV + slope."""
    df = df_intra_day.copy()
    renko = rnk.renko_dfr(df)
    renko.columns = ["Date", "open", "high", "low", "close", "uptrend", "bar_num"]
    df["Date"] = df.index
    ohlc_renko = df.merge(renko.loc[:, ["Date", "bar_num"]], how="left", on="Date")
    ohlc_renko["bar_num"] = ohlc_renko["bar_num"].ffill().fillna(0)
    ohlc_renko["obv"] = obv(ohlc_renko)
    ohlc_renko["obv_slope"] = rnk.slope(ohlc_renko["obv"], 5)
    return ohlc_renko


def identify_signal_return(df_intra, ohlc_renko, fee_bps=0.0):
    """Identify Renko + OBV signals and calculate per-bar strategy returns."""
    df = ohlc_renko.copy()
    n = len(df)
    if n == 0:
        df["signal"] = np.array([], dtype=object)
        df["ret"] = np.array([], dtype=float)
        return df

    bar_num = df["bar_num"].to_numpy(dtype=float)
    obv_slope = df["obv_slope"].to_numpy(dtype=float)
    closes = df["CLOSE"].to_numpy(dtype=float)

    cost = fee_rate(fee_bps)
    tickers_signal = ""
    tickers_ret = []
    df_signal = []

    for i in range(n):
        if tickers_signal == "":
            bar_ret = 0.0
            if i > 0:
                if bar_num[i] >= 2 and obv_slope[i] > 30:
                    tickers_signal = "Buy"
                    bar_ret = -cost
                elif bar_num[i] <= -2 and obv_slope[i] < -30:
                    tickers_signal = "Sell"
                    bar_ret = -cost
            tickers_ret.append(bar_ret)
            df_signal.append(tickers_signal if tickers_signal in ("Buy", "Sell") else "N/A")

        elif tickers_signal == "Buy":
            bar_ret = (closes[i] / closes[i - 1]) - 1.0 if i > 0 else 0.0
            if bar_num[i] <= -2 and obv_slope[i] < -30:
                tickers_signal = "Sell"
                bar_ret -= 2.0 * cost
            elif bar_num[i] < 2:
                tickers_signal = ""
                bar_ret -= cost
            tickers_ret.append(bar_ret)
            df_signal.append(tickers_signal if tickers_signal in ("Buy", "Sell") else "Exit")

        elif tickers_signal == "Sell":
            bar_ret = (closes[i - 1] / closes[i]) - 1.0 if i > 0 else 0.0
            if bar_num[i] >= 2 and obv_slope[i] > 30:
                tickers_signal = "Buy"
                bar_ret -= 2.0 * cost
            elif bar_num[i] > -2:
                tickers_signal = ""
                bar_ret -= cost
            tickers_ret.append(bar_ret)
            df_signal.append(tickers_signal if tickers_signal in ("Buy", "Sell") else "Exit")

    df["signal"] = np.array(df_signal, dtype=object)
    df["ret"] = np.array(tickers_ret, dtype=float)
    return df


def run(d_frame, fee_bps=0.0):
    candle_with_renko = merge_dfs(d_frame.copy())
    return identify_signal_return(d_frame, candle_with_renko, fee_bps=fee_bps)


class RenkoOBVStrategy(BaseStrategy):
    name = "renko_obv"

    def run(self, df, fee_bps=0.0):
        return run(df, fee_bps=fee_bps)


def main():
    df = ld.load_data()
    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df = ld.filter_df_by_interval(df, const.since, now_str)
    return run(df)


if __name__ == "__main__":
    print(main().tail())
