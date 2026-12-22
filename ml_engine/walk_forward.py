from dataclasses import dataclass
from math import sqrt
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from ml_engine.base import BaseForecaster


@dataclass(frozen=True)
class WalkForwardResult:
    """Strictly out-of-sample walk-forward predictions and evaluation metrics."""

    predictions: pd.Series
    mae: float
    rmse: float
    directional_accuracy: float
    n_retrains: int
    last_model: BaseForecaster


def walk_forward_predict(
    series: pd.Series,
    forecaster_factory: Callable[[], BaseForecaster],
    initial_train_size: int = 120,
    step_size: int = 30,
    expanding: bool = True,
) -> WalkForwardResult:
    """Perform leak-free walk-forward training and out-of-sample prediction.

    At each fold starting at index `split`, fits a fresh forecaster on:
      - `series.iloc[:split]` if `expanding=True`
      - `series.iloc[split - initial_train_size : split]` if `expanding=False`
    Then predicts next-bar close prices for bars `[split, split + step_size)` using only
    causal lag features available at each bar.
    """
    n = len(series)
    if n <= initial_train_size:
        raise ValueError(
            f"Series length ({n}) must exceed initial_train_size ({initial_train_size})"
        )
    if step_size <= 0:
        raise ValueError("step_size must be a positive integer")

    preds = pd.Series(np.nan, index=series.index, dtype=float, name="predicted_close")
    n_retrains = 0
    last_model = None

    for split in range(initial_train_size, n, step_size):
        train_start = 0 if expanding else max(0, split - initial_train_size)
        train_slice = series.iloc[train_start:split]

        model = forecaster_factory()
        model.fit(train_slice)
        last_model = model
        n_retrains += 1

        end = min(n, split + step_size)
        # Provide enough preceding context bars for lag features while only taking [split:end]
        context_start = max(0, split - 64)
        context_slice = series.iloc[context_start:end]
        fold_preds = model.predict_next(context_slice)
        eval_index = series.index[split:end]
        aligned = fold_preds.reindex(eval_index)
        preds.loc[eval_index] = aligned.values

    # Evaluate prediction at bar t against actual close at bar t+1
    actual_next = series.shift(-1)
    eval_df = pd.DataFrame(
        {"current": series, "pred": preds, "actual_next": actual_next}
    ).dropna()

    if eval_df.empty:
        mae = 0.0
        rmse = 0.0
        dir_acc = 0.0
    else:
        mae = float(mean_absolute_error(eval_df["actual_next"], eval_df["pred"]))
        rmse = float(sqrt(mean_squared_error(eval_df["actual_next"], eval_df["pred"])))
        pred_dir = np.sign(eval_df["pred"] - eval_df["current"])
        actual_dir = np.sign(eval_df["actual_next"] - eval_df["current"])
        dir_acc = float((pred_dir == actual_dir).mean())

    return WalkForwardResult(
        predictions=preds,
        mae=mae,
        rmse=rmse,
        directional_accuracy=dir_acc,
        n_retrains=n_retrains,
        last_model=last_model,
    )
