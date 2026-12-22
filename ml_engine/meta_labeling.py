from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class MetaLabelingClassifier:
    """Binary meta-labeling classifier predicting P(primary trade is profitable).

    Wraps a scikit-learn scaler + classifier pipeline so scaling is always fit
    strictly on the training fold.
    """

    def __init__(self, model_type: str = "gboost", random_state: int = 42):
        self.model_type = model_type
        self.random_state = random_state
        if model_type == "logreg":
            clf = LogisticRegression(max_iter=500, random_state=random_state)
        else:
            clf = GradientBoostingClassifier(
                n_estimators=60,
                max_depth=3,
                learning_rate=0.05,
                random_state=random_state,
            )
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        self.is_fitted = False
        self.constant_prob = 0.5

    def fit(self, X: pd.DataFrame, y: pd.Series):
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            # Edge case: all training samples belong to one class
            self.constant_prob = float(unique_classes[0]) if len(unique_classes) == 1 else 0.5
            self.is_fitted = False
            return self
        self.pipeline.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=int))
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            return np.full(len(X), self.constant_prob, dtype=float)
        probs = self.pipeline.predict_proba(X.to_numpy(dtype=float))
        return probs[:, 1].astype(float)

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MetaLabelingClassifier":
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected MetaLabelingClassifier, loaded {type(obj).__name__}")
        return obj
