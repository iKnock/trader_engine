import numpy as np
import pandas as pd


def macd(data_f, a=12, b=26, c=9):
    """Calculate MACD and signal line (default fast=12, slow=26, signal=9)."""
    df = data_f.copy()
    ma_fast = df["CLOSE"].ewm(span=a, min_periods=a).mean()
    ma_slow = df["CLOSE"].ewm(span=b, min_periods=b).mean()
    df["macd"] = ma_fast - ma_slow
    df["signal"] = df["macd"].ewm(span=c, min_periods=c).mean()
    return df.loc[:, ["macd", "signal"]]


def atr(data_f, n=20):
    """Calculate True Range and Average True Range."""
    df = data_f.copy()
    h_l = df["HIGH"] - df["LOW"]
    h_pc = (df["HIGH"] - df["CLOSE"].shift(1)).abs()
    l_pc = (df["LOW"] - df["CLOSE"].shift(1)).abs()
    tr = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1, skipna=False)
    return tr.ewm(com=n, min_periods=n).mean().rename("ATR")


def boll_band(data_f, n=14):
    """Calculate Bollinger Bands (MB, UB, LB, BB_Width)."""
    df = data_f.copy()
    rolling_std = df["CLOSE"].rolling(n).std(ddof=0)
    df["MB"] = df["CLOSE"].rolling(n).mean()
    df["UB"] = df["MB"] + 2 * rolling_std
    df["LB"] = df["MB"] - 2 * rolling_std
    df["BB_Width"] = df["UB"] - df["LB"]
    return df[["MB", "UB", "LB", "BB_Width"]]


def adx(data_f, n=20):
    """Calculate Average Directional Index (ADX) with zero-division guards."""
    df = data_f.copy()
    atr_series = atr(df, n).replace(0, np.nan)
    upmove = df["HIGH"] - df["HIGH"].shift(1)
    downmove = df["LOW"].shift(1) - df["LOW"]
    plus_dm = np.where((upmove > downmove) & (upmove > 0), upmove, 0.0)
    minus_dm = np.where((downmove > upmove) & (downmove > 0), downmove, 0.0)

    plus_di = 100.0 * (pd.Series(plus_dm, index=df.index) / atr_series).ewm(alpha=1 / n, min_periods=n).mean()
    minus_di = 100.0 * (pd.Series(minus_dm, index=df.index) / atr_series).ewm(alpha=1 / n, min_periods=n).mean()

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)
    return dx.ewm(alpha=1 / n, min_periods=n).mean().rename("ADX")


def rsi(data_f, n=14):
    """Calculate Relative Strength Index (RSI) with zero-loss guard."""
    change = data_f["CLOSE"].diff()
    gain = change.clip(lower=0.0)
    loss = (-change).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / n, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, min_periods=n).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0, RSI is 100; when both are 0 (flat), RSI is 50
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    only_loss_zero = (avg_loss == 0) & (avg_gain > 0)
    rsi_series = rsi_series.mask(only_loss_zero, 100.0).mask(both_zero, 50.0)
    return rsi_series.rename("rsi")


def calc_append_macd(df_in):
    df = df_in.copy()
    df_macd = macd(df)
    df["MACD"] = df_macd["macd"]
    df["Signal"] = df_macd["signal"]
    return df


def calc_append_atr(df_in, n=14):
    df = df_in.copy()
    df["ATR"] = atr(df, n)
    return df


def calc_append_bb(df_in):
    df = df_in.copy()
    df_bb = boll_band(df)
    df["MB"] = df_bb["MB"]
    df["UB"] = df_bb["UB"]
    df["LB"] = df_bb["LB"]
    df["BB_Width"] = df_bb["BB_Width"]
    return df


def calc_append_adx(df_in):
    df = df_in.copy()
    df["ADX"] = adx(df)
    return df


def calc_append_rsi(df_in):
    df = df_in.copy()
    df["RSI"] = rsi(df)
    return df


def calc_and_add_indicators(df_in):
    df = df_in.copy()
    df = calc_append_macd(df)
    df = calc_append_atr(df)
    df = calc_append_bb(df)
    df = calc_append_adx(df)
    df = calc_append_rsi(df)

    df["roll_max_cp"] = df["HIGH"].rolling(20).max()
    df["roll_min_cp"] = df["LOW"].rolling(20).min()
    df["roll_max_vol"] = df["VOLUME"].rolling(20).max()

    return df
