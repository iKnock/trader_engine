from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from ml_engine.base import BaseForecaster
from ml_engine.simple_regression import RidgeForecaster
from ml_engine.walk_forward import walk_forward_predict
from strategy.base import BaseStrategy


def generate_signals(
    data_f: pd.DataFrame,
    train_ratio: float = 0.7,
    n_lags: int = 4,
    alpha: float = 1.0,
    threshold: float = 0.0,
    walk_forward: bool = True,
    step_size: int = 48,
    expanding: bool = True,
    model_path: Optional[Union[str, Path]] = None,
    save_model_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Emit out-of-sample `target_position` (+1, 0, -1) from a leak-free ML forecaster.

    Supports three modes:
      1. `model_path` provided: loads a persisted BaseForecaster and predicts causally.
      2. `walk_forward=True` (default): periodically retrains via `walk_forward_predict`.
      3. `walk_forward=False`: fits once on the initial `train_ratio` slice and predicts on the rest.
    """
    df = data_f.copy()
    n = len(df)
    min_bars = max(20, n_lags + 5)
    if n < min_bars:
        df["predicted_close"] = np.nan
        df["target_position"] = np.zeros(n, dtype=int)
        return df

    close_series = df["CLOSE"].astype(float)
    fitted_model: Optional[BaseForecaster] = None

    if model_path is not None:
        fitted_model = BaseForecaster.load(model_path)
        preds = fitted_model.predict_next(close_series).reindex(df.index)
        eval_start = n_lags
    elif walk_forward:
        initial_train = max(n_lags + 10, int(train_ratio * n))
        initial_train = min(initial_train, n - 1)
        wf_res = walk_forward_predict(
            close_series,
            forecaster_factory=lambda: RidgeForecaster(n_lags=n_lags, alpha=alpha),
            initial_train_size=initial_train,
            step_size=max(1, step_size),
            expanding=expanding,
        )
        preds = wf_res.predictions
        fitted_model = wf_res.last_model
        eval_start = initial_train
    else:
        split = max(n_lags + 5, int(train_ratio * n))
        fitted_model = RidgeForecaster(n_lags=n_lags, alpha=alpha).fit(close_series.iloc[:split])
        preds = fitted_model.predict_next(close_series).reindex(df.index)
        eval_start = split

    if save_model_path is not None and fitted_model is not None:
        fitted_model.save(save_model_path)

    df["predicted_close"] = preds

    closes = close_series.to_numpy(dtype=float)
    pred_arr = preds.to_numpy(dtype=float)
    targets = np.zeros(n, dtype=int)

    for i in range(eval_start, n):
        if not np.isnan(pred_arr[i]) and closes[i] > 0:
            expected_ret = (pred_arr[i] / closes[i]) - 1.0
            if expected_ret > threshold:
                targets[i] = 1
            elif expected_ret < -threshold:
                targets[i] = -1
            else:
                targets[i] = 0

    df["target_position"] = targets
    return df


class MLForecastStrategy(BaseStrategy):
    name = "ml_ridge"

    def __init__(
        self,
        train_ratio: float = 0.7,
        n_lags: int = 4,
        alpha: float = 1.0,
        threshold: float = 0.0,
        walk_forward: bool = True,
        step_size: int = 48,
        expanding: bool = True,
        model_path: Optional[Union[str, Path]] = None,
        save_model_path: Optional[Union[str, Path]] = None,
    ):
        self.train_ratio = train_ratio
        self.n_lags = n_lags
        self.alpha = alpha
        self.threshold = threshold
        self.walk_forward = walk_forward
        self.step_size = step_size
        self.expanding = expanding
        self.model_path = model_path
        self.save_model_path = save_model_path

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return generate_signals(
            df,
            train_ratio=self.train_ratio,
            n_lags=self.n_lags,
            alpha=self.alpha,
            threshold=self.threshold,
            walk_forward=self.walk_forward,
            step_size=self.step_size,
            expanding=self.expanding,
            model_path=self.model_path,
            save_model_path=self.save_model_path,
        )


def run(data_f: pd.DataFrame, fee_bps: float = 0.0, slippage_bps: float = 0.0, **kwargs) -> pd.DataFrame:
    return MLForecastStrategy(**kwargs).run(data_f, fee_bps=fee_bps, slippage_bps=slippage_bps)
