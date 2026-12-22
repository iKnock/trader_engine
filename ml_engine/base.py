from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """Unified interface for ML price forecasting models."""

    name: str = "base_forecaster"

    @abstractmethod
    def fit(self, series: pd.Series):
        """Fit model on training close-price series."""
        raise NotImplementedError

    @abstractmethod
    def predict_next(self, series: pd.Series) -> np.ndarray:
        """Predict next-bar close prices aligned to input series."""
        raise NotImplementedError
