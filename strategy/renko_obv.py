from datetime import datetime as dt, timezone as tz

import numpy as np

import extract_and_load.load_data as ld
import transformer.renko as rnk
import utility.constants as const
from strategy.base import BaseStrategy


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


def generate_signals(d_frame):
    """Emit target_position (+1, 0, -1) from Renko brick count and OBV slope."""
    df = merge_dfs(d_frame)
    n = len(df)
    if n == 0:
        df["target_position"] = np.array([], dtype=int)
        return df

    bar_num = df["bar_num"].to_numpy(dtype=float)
    obv_slope = df["obv_slope"].to_numpy(dtype=float)

    targets = np.zeros(n, dtype=int)
    pos = 0
    for i in range(1, n):
        if pos == 0:
            if bar_num[i] >= 2 and obv_slope[i] > 30:
                pos = 1
            elif bar_num[i] <= -2 and obv_slope[i] < -30:
                pos = -1
        elif pos == 1:
            if bar_num[i] <= -2 and obv_slope[i] < -30:
                pos = -1
            elif bar_num[i] < 2:
                pos = 0
        elif pos == -1:
            if bar_num[i] >= 2 and obv_slope[i] > 30:
                pos = 1
            elif bar_num[i] > -2:
                pos = 0

        targets[i] = pos

    df["target_position"] = targets
    return df


class RenkoOBVStrategy(BaseStrategy):
    name = "renko_obv"

    def generate_signals(self, df):
        return generate_signals(df)


def run(d_frame, fee_bps=0.0, slippage_bps=0.0):
    return RenkoOBVStrategy().run(d_frame, fee_bps=fee_bps, slippage_bps=slippage_bps)


def main():
    df = ld.load_data()
    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df = ld.filter_df_by_interval(df, const.since, now_str)
    return run(df)


if __name__ == "__main__":
    print(main().tail())
