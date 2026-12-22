from datetime import datetime as dt, timezone as tz

import numpy as np

import extract_and_load.load_data as ld
import transformer.indicators as indicator
import transformer.renko as rnk
import utility.constants as const
from strategy.base import BaseStrategy


def merge_dfs(df_intra_day):
    """Merge Renko brick counts onto the intraday OHLCV DataFrame and compute MACD + slopes."""
    df = df_intra_day.copy()
    renko = rnk.renko_dfr(df)
    renko.columns = ["Date", "open", "high", "low", "close", "uptrend", "bar_num"]
    df["Date"] = df.index
    ohlc_renko = df.merge(renko.loc[:, ["Date", "bar_num"]], how="left", on="Date")
    ohlc_renko["bar_num"] = ohlc_renko["bar_num"].ffill().fillna(0)
    macd_df = indicator.macd(ohlc_renko, 12, 26, 9)
    ohlc_renko["macd"] = macd_df["macd"]
    ohlc_renko["macd_sig"] = macd_df["signal"]
    ohlc_renko["macd_slope"] = rnk.slope(ohlc_renko["macd"], 5)
    ohlc_renko["macd_sig_slope"] = rnk.slope(ohlc_renko["macd_sig"], 5)
    return ohlc_renko


def generate_signals(df_intra_day):
    """Emit target_position (+1, 0, -1) from Renko brick count and MACD/slope confirmation."""
    df = merge_dfs(df_intra_day)
    n = len(df)
    if n == 0:
        df["target_position"] = np.array([], dtype=int)
        return df

    bar_num = df["bar_num"].to_numpy(dtype=float)
    macd_vals = df["macd"].to_numpy(dtype=float)
    macd_sig = df["macd_sig"].to_numpy(dtype=float)
    macd_slope = df["macd_slope"].to_numpy(dtype=float)
    macd_sig_slope = df["macd_sig_slope"].to_numpy(dtype=float)

    targets = np.zeros(n, dtype=int)
    pos = 0
    for i in range(1, n):
        bull_macd = macd_vals[i] > macd_sig[i] and macd_slope[i] > macd_sig_slope[i]
        bear_macd = macd_vals[i] < macd_sig[i] and macd_slope[i] < macd_sig_slope[i]

        if pos == 0:
            if bar_num[i] >= 2 and bull_macd:
                pos = 1
            elif bar_num[i] <= -2 and bear_macd:
                pos = -1
        elif pos == 1:
            if bar_num[i] <= -2 and bear_macd:
                pos = -1
            elif bear_macd:
                pos = 0
        elif pos == -1:
            if bar_num[i] >= 2 and bull_macd:
                pos = 1
            elif bull_macd:
                pos = 0

        targets[i] = pos

    df["target_position"] = targets
    return df


class RenkoMACDStrategy(BaseStrategy):
    name = "renko_macd"

    def generate_signals(self, df):
        return generate_signals(df)


def run(df, fee_bps=0.0, slippage_bps=0.0):
    return RenkoMACDStrategy().run(df, fee_bps=fee_bps, slippage_bps=slippage_bps)


def main():
    df = ld.load_data()
    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df = ld.filter_df_by_interval(df, const.since, now_str)
    return run(df)


if __name__ == "__main__":
    print(main().tail())
