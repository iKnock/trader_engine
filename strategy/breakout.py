import logging
from datetime import datetime as dt, timezone as tz

import numpy as np

import extract_and_load.load_data as ld
import transformer.transform_data as transform_data
import utility.constants as const
from strategy.base import BaseStrategy, fee_rate

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "OPEN",
    "HIGH",
    "LOW",
    "CLOSE",
    "VOLUME",
    "ATR",
    "roll_max_cp",
    "roll_min_cp",
    "roll_max_vol",
]


def breakout(data_f, fee_bps=0.0):
    """Rolling 20-period high/low + 1.5x volume breakout strategy with 1-ATR stop-loss."""
    missing = [c for c in REQUIRED_COLUMNS if c not in data_f.columns]
    if missing:
        raise ValueError(f"Breakout strategy missing required indicator columns: {missing}")

    ohlc_dict = data_f.loc[:, REQUIRED_COLUMNS].copy()
    ohlc_dict.dropna(inplace=True)

    if ohlc_dict.empty:
        ohlc_dict["signal"] = np.array([], dtype=object)
        ohlc_dict["ret"] = np.array([], dtype=float)
        return ohlc_dict

    highs = ohlc_dict["HIGH"].to_numpy(dtype=float)
    lows = ohlc_dict["LOW"].to_numpy(dtype=float)
    closes = ohlc_dict["CLOSE"].to_numpy(dtype=float)
    volumes = ohlc_dict["VOLUME"].to_numpy(dtype=float)
    atrs = ohlc_dict["ATR"].to_numpy(dtype=float)
    roll_max_cp = ohlc_dict["roll_max_cp"].to_numpy(dtype=float)
    roll_min_cp = ohlc_dict["roll_min_cp"].to_numpy(dtype=float)
    roll_max_vol = ohlc_dict["roll_max_vol"].to_numpy(dtype=float)

    cost = fee_rate(fee_bps)
    tickers_ret = [0.0]
    tickers_signal = ""
    df_signal = ["N/A"]

    logger.debug("Calculating breakout signals and returns for %d bars", len(ohlc_dict))
    for i in range(1, len(ohlc_dict)):
        if tickers_signal == "":
            if highs[i] >= roll_max_cp[i] and volumes[i] > 1.5 * roll_max_vol[i - 1]:
                tickers_signal = "Buy"
                tickers_ret.append(-cost)
                df_signal.append("Buy")
            elif lows[i] <= roll_min_cp[i] and volumes[i] > 1.5 * roll_max_vol[i - 1]:
                tickers_signal = "Sell"
                tickers_ret.append(-cost)
                df_signal.append("Sell")
            else:
                tickers_ret.append(0.0)
                df_signal.append("N/A")

        elif tickers_signal == "Buy":
            stop_price = closes[i - 1] - atrs[i - 1]
            if lows[i] < stop_price:
                tickers_signal = ""
                df_signal.append("Sell/Stop Loss/Stop long")
                tickers_ret.append((stop_price / closes[i - 1]) - 1.0 - cost)
            elif lows[i] <= roll_min_cp[i] and volumes[i] > 1.5 * roll_max_vol[i - 1]:
                tickers_signal = "Sell"
                df_signal.append("Sell")
                tickers_ret.append((closes[i] / closes[i - 1]) - 1.0 - 2.0 * cost)
            else:
                tickers_ret.append((closes[i] / closes[i - 1]) - 1.0)
                df_signal.append("Buy")

        elif tickers_signal == "Sell":
            stop_price = closes[i - 1] + atrs[i - 1]
            if highs[i] > stop_price:
                tickers_signal = ""
                df_signal.append("stop loss/stop shorting")
                tickers_ret.append((closes[i - 1] / stop_price) - 1.0 - cost)
            elif highs[i] >= roll_max_cp[i] and volumes[i] > 1.5 * roll_max_vol[i - 1]:
                tickers_signal = "Buy"
                df_signal.append("Buy")
                tickers_ret.append((closes[i - 1] / closes[i]) - 1.0 - 2.0 * cost)
            else:
                tickers_ret.append((closes[i - 1] / closes[i]) - 1.0)
                df_signal.append("Sell/Continue Shorting")

    ohlc_dict["signal"] = np.array(df_signal, dtype=object)
    ohlc_dict["ret"] = np.array(tickers_ret, dtype=float)
    return ohlc_dict


def run(data_f, fee_bps=0.0):
    return breakout(data_f, fee_bps=fee_bps)


class BreakoutStrategy(BaseStrategy):
    name = "breakout"

    def run(self, df, fee_bps=0.0):
        return breakout(df, fee_bps=fee_bps)


if __name__ == "__main__":
    df = ld.load_data()
    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df = ld.filter_df_by_interval(df, const.since, now_str)
    df = transform_data.cal_indicators(df)
    print(breakout(df).tail())
