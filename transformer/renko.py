import numpy as np
import pandas as pd
import statsmodels.api as sm

import transformer.indicators as indicator


def _build_renko_bricks(dates, closes, brick_size):
    """Build standard Renko bricks purely in NumPy/Pandas (no deprecated stocktrends dependency)."""
    brick = float(brick_size)
    if brick <= 0.0:
        raise ValueError("brick_size must be positive")
    if len(closes) == 0:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "uptrend"])

    rows = []
    prev_close = float(closes[0])
    # Seed initial reference brick
    rows.append(
        {
            "date": dates[0],
            "open": prev_close,
            "high": prev_close,
            "low": prev_close,
            "close": prev_close,
            "uptrend": True,
        }
    )

    for dt_val, c_val in zip(dates[1:], closes[1:]):
        price = float(c_val)
        if np.isnan(price):
            continue
        diff = price - prev_close
        if abs(diff) >= brick:
            num_bricks = int(abs(diff) // brick)
            direction = 1 if diff > 0 else -1
            for _ in range(num_bricks):
                b_open = prev_close
                b_close = prev_close + direction * brick
                rows.append(
                    {
                        "date": dt_val,
                        "open": b_open,
                        "high": max(b_open, b_close),
                        "low": min(b_open, b_close),
                        "close": b_close,
                        "uptrend": direction > 0,
                    }
                )
                prev_close = b_close

    return pd.DataFrame(rows)


def renko_data(data_f, brick_size=4):
    """Convert OHLC data into Renko bricks with a fixed brick size."""
    df = data_f.copy()
    dates = df.index.to_numpy()
    closes = df["CLOSE"].to_numpy(dtype=float)
    return _build_renko_bricks(dates, closes, brick_size=brick_size)


def renko_dfr(data_f, atr_period=120):
    """Convert OHLCV data into ATR-sized Renko bricks with consecutive `bar_num` counter."""
    df = data_f.copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "uptrend", "bar_num"])

    atr_series = indicator.atr(df, min(atr_period, max(1, len(df) - 1))).dropna()
    atr_val = float(atr_series.iloc[-1]) if not atr_series.empty else 1.0
    brick_size = max(0.5, round(atr_val, 0))

    renko_df = _build_renko_bricks(df.index.to_numpy(), df["CLOSE"].to_numpy(dtype=float), brick_size=brick_size)

    raw_dir = np.where(renko_df["uptrend"].to_numpy(dtype=bool), 1, -1)
    bar_num = np.zeros(len(raw_dir), dtype=int)
    for i in range(len(raw_dir)):
        if i > 0 and ((raw_dir[i] > 0 and bar_num[i - 1] > 0) or (raw_dir[i] < 0 and bar_num[i - 1] < 0)):
            bar_num[i] = bar_num[i - 1] + raw_dir[i]
        else:
            bar_num[i] = raw_dir[i]

    renko_df["bar_num"] = bar_num
    renko_df.drop_duplicates(subset="date", keep="last", inplace=True)
    renko_df.reset_index(drop=True, inplace=True)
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
