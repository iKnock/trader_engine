from datetime import datetime as dt, timezone as tz

import matplotlib.pyplot as plt
import numpy as np

import extract_and_load.load_data as ld
import utility.constants as const
from strategy.base import BaseStrategy, fee_rate


def stochastic(df, a=14, b=3, c=3):
    """Calculate Stochastic oscillator (%K, smoothed K, and %D)."""
    out = df.copy()
    low_min = out["LOW"].rolling(a).min()
    high_max = out["HIGH"].rolling(a).max()
    denom = (high_max - low_min).replace(0, np.nan)
    out["k"] = ((out["CLOSE"] - low_min) / denom) * 100.0
    out["K"] = out["k"].rolling(b).mean()
    out["D"] = out["K"].rolling(c).mean()
    return out


def sma(df, a=100, b=200):
    """Calculate fast and slow Simple Moving Averages."""
    out = df.copy()
    out["sma_fast"] = out["CLOSE"].rolling(a).mean()
    out["sma_slow"] = out["CLOSE"].rolling(b).mean()
    return out


def df_trade_signal(df, fee_bps=0.0):
    """Generate SMA Crossover + Stochastic signals and per-bar returns without look-ahead bias."""
    out = df.copy()
    n = len(out)
    if n == 0:
        out["signal"] = np.array([], dtype=object)
        out["ret"] = np.array([], dtype=float)
        return out

    sma_fast = out["sma_fast"].to_numpy(dtype=float)
    sma_slow = out["sma_slow"].to_numpy(dtype=float)
    k_vals = out["K"].to_numpy(dtype=float)
    d_vals = out["D"].to_numpy(dtype=float)
    closes = out["CLOSE"].to_numpy(dtype=float)

    cost = fee_rate(fee_bps)
    upward_sma_dir = False
    dnward_sma_dir = False
    position = ""
    df_signal = ["N/A"]
    returns = [0.0]

    for i in range(1, n):
        # Compute return from holding previous bar's position into bar i
        if position == "Buy":
            bar_ret = (closes[i] / closes[i - 1]) - 1.0
        elif position == "Sell":
            bar_ret = (closes[i - 1] / closes[i]) - 1.0
        else:
            bar_ret = 0.0

        # Update SMA trend direction on crossover
        if not (np.isnan(sma_fast[i]) or np.isnan(sma_slow[i]) or np.isnan(sma_fast[i - 1]) or np.isnan(sma_slow[i - 1])):
            if sma_fast[i] > sma_slow[i] and sma_fast[i - 1] <= sma_slow[i - 1]:
                upward_sma_dir = True
                dnward_sma_dir = False
            elif sma_fast[i] < sma_slow[i] and sma_fast[i - 1] >= sma_slow[i - 1]:
                upward_sma_dir = False
                dnward_sma_dir = True

        # Generate signal using current bar i and previous bar i-1 only (no look-ahead)
        new_position = position
        if not (np.isnan(k_vals[i]) or np.isnan(d_vals[i]) or np.isnan(k_vals[i - 1]) or np.isnan(d_vals[i - 1])):
            if upward_sma_dir and min(k_vals[i], d_vals[i]) > 25 and max(k_vals[i - 1], d_vals[i - 1]) < 25:
                new_position = "Buy"
            elif dnward_sma_dir and min(k_vals[i], d_vals[i]) < 75 and max(k_vals[i - 1], d_vals[i - 1]) > 75:
                new_position = "Sell"

        if new_position != position:
            if position == "":
                bar_ret -= cost
            else:
                bar_ret -= 2.0 * cost
            position = new_position

        df_signal.append(position if position else "N/A")
        returns.append(bar_ret)

    out["signal"] = np.array(df_signal, dtype=object)
    out["ret"] = np.array(returns, dtype=float)
    return out


def trade_signal(df, plot=False):
    """Return the latest scalar signal ('Buy', 'Sell', or 'N/A') for the DataFrame."""
    result = df_trade_signal(df)
    if plot and len(result) > 0:
        fig, (ax1, ax2) = plt.subplots(2, 1)
        tail = result.iloc[-50:]
        ax1.plot(tail[["CLOSE", "sma_fast", "sma_slow"]])
        ax1.set_title("SMA Crossover & Stochastic")
        ax1.legend(("close", "sma_fast", "sma_slow"), loc="upper left")
        ax2.plot(tail[["K", "D"]])
        ax2.axhline(y=25, linestyle="dashed")
        ax2.axhline(y=75, linestyle="dashed")
        plt.show()
    return str(result["signal"].iloc[-1]) if len(result) > 0 else "N/A"


def run(data_f, fee_bps=0.0, fast_sma=100, slow_sma=200):
    ohlc_df = stochastic(data_f.copy(), 14, 3, 3)
    ohlc_df = sma(ohlc_df, fast_sma, slow_sma)
    return df_trade_signal(ohlc_df, fee_bps=fee_bps)


class SMACrossoverStrategy(BaseStrategy):
    name = "sma_crossover"

    def __init__(self, fast_sma=100, slow_sma=200):
        self.fast_sma = fast_sma
        self.slow_sma = slow_sma

    def run(self, df, fee_bps=0.0):
        return run(df, fee_bps=fee_bps, fast_sma=self.fast_sma, slow_sma=self.slow_sma)


def main():
    df = ld.load_data()
    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df = ld.filter_df_by_interval(df, const.since, now_str)
    result = run(df)
    latest_signal = str(result["signal"].iloc[-1]) if not result.empty else "N/A"
    if latest_signal == "Buy":
        print("New long position initiated")
    elif latest_signal == "Sell":
        print("New short position initiated")
    return result


if __name__ == "__main__":
    print(main().tail())
