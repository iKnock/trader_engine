import logging
from datetime import datetime as dt, timezone as tz

import numpy as np

import extract_and_load.load_data as ld
import transformer.transform_data as transform_data
import utility.constants as const
from strategy.base import BaseStrategy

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


def generate_signals(data_f):
    """Emit target_position (+1, 0, -1) for rolling 20-bar high/low + 1.5x volume breakouts."""
    missing = [c for c in REQUIRED_COLUMNS if c not in data_f.columns]
    if missing:
        raise ValueError(f"Breakout strategy missing required indicator columns: {missing}")

    ohlc = data_f.loc[:, REQUIRED_COLUMNS].dropna().copy()
    n = len(ohlc)
    if n == 0:
        ohlc["target_position"] = np.array([], dtype=int)
        return ohlc

    highs = ohlc["HIGH"].to_numpy(dtype=float)
    lows = ohlc["LOW"].to_numpy(dtype=float)
    volumes = ohlc["VOLUME"].to_numpy(dtype=float)
    roll_max_cp = ohlc["roll_max_cp"].to_numpy(dtype=float)
    roll_min_cp = ohlc["roll_min_cp"].to_numpy(dtype=float)
    roll_max_vol = ohlc["roll_max_vol"].to_numpy(dtype=float)

    targets = np.zeros(n, dtype=int)
    current = 0
    for i in range(1, n):
        vol_spike = volumes[i] > 1.5 * roll_max_vol[i - 1]
        if highs[i] >= roll_max_cp[i] and vol_spike:
            current = 1
        elif lows[i] <= roll_min_cp[i] and vol_spike:
            current = -1
        targets[i] = current

    ohlc["target_position"] = targets
    return ohlc


class BreakoutStrategy(BaseStrategy):
    name = "breakout"
    atr_stop_mult = 1.0

    def generate_signals(self, df):
        return generate_signals(df)


def breakout(data_f, fee_bps=0.0, slippage_bps=0.0):
    return BreakoutStrategy().run(data_f, fee_bps=fee_bps, slippage_bps=slippage_bps)


def run(data_f, fee_bps=0.0, slippage_bps=0.0):
    return breakout(data_f, fee_bps=fee_bps, slippage_bps=slippage_bps)


if __name__ == "__main__":
    df = ld.load_data()
    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df = ld.filter_df_by_interval(df, const.since, now_str)
    df = transform_data.cal_indicators(df)
    print(breakout(df).tail())
