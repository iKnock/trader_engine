from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

import joblib
import pandas as pd


class BaseForecaster(ABC):
    """Unified interface for ML price forecasting models with built-in serialization."""

    name: str = "base_forecaster"

    @abstractmethod
    def fit(self, series: pd.Series):
        """Fit model on training close-price series."""
        raise NotImplementedError

    @abstractmethod
    def predict_next(self, series: pd.Series) -> pd.Series:
        """Predict next-bar close prices aligned to input series."""
        raise NotImplementedError

    def save(self, path: Union[str, Path]) -> Path:
        """Persist fitted forecaster (model + scalers + config) to disk via joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BaseForecaster":
        """Load a previously persisted forecaster from disk."""
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected instance of {cls.__name__}, loaded {type(obj).__name__}")
        return obj
