import numpy as np
import pandas as pd

from ml_engine.simple_regression import RidgeForecaster
from strategy.base import BaseStrategy, fee_rate


def run(data_f, fee_bps=0.0, train_ratio=0.7, n_lags=4, alpha=1.0, threshold=0.0):
    """Out-of-sample ML forecast strategy using leak-free RidgeForecaster.

    Fits the forecaster strictly on the initial `train_ratio` slice of `CLOSE` prices,
    then generates long/short signals on the out-of-sample test slice whenever the
    predicted next-bar return exceeds `threshold`.
    """
    df = data_f.copy()
    n = len(df)
    if n < max(20, n_lags + 5):
        df["predicted_close"] = np.nan
        df["signal"] = "N/A"
        df["ret"] = 0.0
        return df

    split = max(n_lags + 5, int(train_ratio * n))
    train_series = df["CLOSE"].iloc[:split]
    forecaster = RidgeForecaster(n_lags=n_lags, alpha=alpha).fit(train_series)

    # Predict next-bar close for every bar (signals are only traded strictly out-of-sample)
    pred_series = forecaster.predict_next(df["CLOSE"])
    df["predicted_close"] = pred_series

    closes = df["CLOSE"].to_numpy(dtype=float)
    preds = df["predicted_close"].to_numpy(dtype=float)
    cost = fee_rate(fee_bps)

    signals = ["N/A"] * n
    returns = np.zeros(n, dtype=float)
    position = ""

    for i in range(split, n):
        # Realize return from holding previous bar's position into bar i
        if position == "Buy":
            bar_ret = (closes[i] / closes[i - 1]) - 1.0
        elif position == "Sell":
            bar_ret = (closes[i - 1] / closes[i]) - 1.0
        else:
            bar_ret = 0.0

        # Decide next bar's position from prediction made at bar i (using only data <= i)
        new_position = position
        if not np.isnan(preds[i]) and closes[i] > 0:
            expected_ret = (preds[i] / closes[i]) - 1.0
            if expected_ret > threshold:
                new_position = "Buy"
            elif expected_ret < -threshold:
                new_position = "Sell"
            else:
                new_position = ""

        if new_position != position:
            if position == "" or new_position == "":
                bar_ret -= cost
            else:
                bar_ret -= 2.0 * cost
            position = new_position

        signals[i] = position if position else "N/A"
        returns[i] = bar_ret

    df["signal"] = np.array(signals, dtype=object)
    df["ret"] = returns
    return df


class MLForecastStrategy(BaseStrategy):
    name = "ml_ridge"

    def __init__(self, train_ratio=0.7, n_lags=4, alpha=1.0, threshold=0.0):
        self.train_ratio = train_ratio
        self.n_lags = n_lags
        self.alpha = alpha
        self.threshold = threshold

    def run(self, df, fee_bps=0.0):
        return run(
            df,
            fee_bps=fee_bps,
            train_ratio=self.train_ratio,
            n_lags=self.n_lags,
            alpha=self.alpha,
            threshold=self.threshold,
        )
