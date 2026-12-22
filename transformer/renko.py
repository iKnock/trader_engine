import numpy as np
import pandas as pd
import statsmodels.api as sm
from stocktrends import Renko

import transformer.indicators as indicator


def renko_data(data_f, brick_size=4):
    """Convert OHLC data into Renko bricks with a fixed brick size."""
    df = data_f.copy()
    df.reset_index(inplace=True)
    if "VOLUME" in df.columns:
        df = df.drop(columns=["VOLUME"])
    df = df.iloc[:, :5]
    df.columns = ["date", "open", "high", "low", "close"]
    renko_obj = Renko(df)
    renko_obj.brick_size = brick_size
    return renko_obj.get_ohlc_data()


def renko_dfr(data_f, atr_period=120):
    """Convert OHLCV data into ATR-sized Renko bricks with consecutive `bar_num` counter."""
    df = data_f.copy()
    df.reset_index(inplace=True)
    df = df.iloc[:, :6]
    df.columns = ["date", "open", "high", "low", "close", "volume"]

    atr_series = indicator.atr(data_f, min(atr_period, max(1, len(data_f) - 1))).dropna()
    atr_val = float(atr_series.iloc[-1]) if not atr_series.empty else 1.0
    brick_size = max(0.5, round(atr_val, 0))

    renko_obj = Renko(df)
    renko_obj.brick_size = brick_size
    renko_df = renko_obj.get_ohlc_data()

    raw_dir = np.where(renko_df["uptrend"] == True, 1, np.where(renko_df["uptrend"] == False, -1, 0))
    bar_num = np.zeros(len(raw_dir), dtype=int)
    for i in range(len(raw_dir)):
        if i > 0 and ((raw_dir[i] > 0 and bar_num[i - 1] > 0) or (raw_dir[i] < 0 and bar_num[i - 1] < 0)):
            bar_num[i] = bar_num[i - 1] + raw_dir[i]
        else:
            bar_num[i] = raw_dir[i]

    renko_df["bar_num"] = bar_num
    renko_df.drop_duplicates(subset="date", keep="last", inplace=True)
    return renko_df


def slope(ser, n):
    """Calculate the OLS slope angle (in degrees) over `n` consecutive points."""
    values = np.asarray(ser, dtype=float)
    if len(values) < n or n < 2:
        return np.zeros(len(values), dtype=float)

    slopes = [0.0] * (n - 1)
    x = np.arange(n, dtype=float)
    x_scaled = (x - x.min()) / (x.max() - x.min())
    x_design = sm.add_constant(x_scaled)

    for i in range(n, len(values) + 1):
        y = values[i - n : i]
        if np.isnan(y).any():
            slopes.append(0.0)
            continue
        y_range = y.max() - y.min()
        if y_range == 0.0:
            slopes.append(0.0)
            continue
        y_scaled = (y - y.min()) / y_range
        results = sm.OLS(y_scaled, x_design).fit()
        slopes.append(float(results.params[-1]))

    return np.rad2deg(np.arctan(np.array(slopes, dtype=float)))
