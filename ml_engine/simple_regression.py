import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

import extract_and_load.load_data as ld
import utility.constants as const
import utility.util as util
import utility.visualization_util as vis
from ml_engine.base import BaseForecaster

logger = logging.getLogger(__name__)


def normalize(df):
    x = df.copy()
    for col in x.columns:
        first_val = x[col].iloc[0]
        if first_val != 0:
            x[col] = x[col] / first_val
    return x


def trading_window(df, n=1):
    """Create 1-feature lag target `Target = CLOSE.shift(-n)`."""
    data = df[["CLOSE"]].copy()
    data["Target"] = data["CLOSE"].shift(-n)
    return data.dropna()


def trading_window_mul_col(df, n_lags=4):
    """Create lag features [CLOSE(t-n_lags+1)..CLOSE(t)] predicting CLOSE(t+1)."""
    data = pd.DataFrame(index=df.index)
    for lag in range(n_lags - 1, -1, -1):
        col_name = "CLOSE" if lag == 0 else f"lag_{lag}"
        data[col_name] = df["CLOSE"].shift(lag)
    data["Target"] = df["CLOSE"].shift(-1)
    return data.dropna()


def split_and_scale_chronological(data_df, train_ratio=0.70, scale=True):
    """Chronologically split features/target BEFORE fitting MinMaxScaler to prevent data leakage."""
    feature_cols = [c for c in data_df.columns if c != "Target"]
    X = data_df[feature_cols].to_numpy(dtype=float)
    y = data_df[["Target"]].to_numpy(dtype=float)

    split = max(1, int(train_ratio * len(X)))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    x_scaler = None
    y_scaler = None
    if scale:
        x_scaler = MinMaxScaler(feature_range=(0, 1))
        y_scaler = MinMaxScaler(feature_range=(0, 1))
        X_train = x_scaler.fit_transform(X_train)
        y_train = y_scaler.fit_transform(y_train)
        if len(X_test) > 0:
            X_test = x_scaler.transform(X_test)
            y_test = y_scaler.transform(y_test)

    return {
        "feature_train": X_train,
        "target_train": y_train,
        "feature_test": X_test,
        "target_test": y_test,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "split_index": split,
    }


def create_model(feature_train, target_train, alpha=1.0):
    model = Ridge(alpha=alpha)
    model.fit(feature_train, target_train)
    return model


def test_model(regression_model, feature_test, target_test):
    score = float(regression_model.score(feature_test, target_test))
    logger.info("Ridge R^2 score: %.6f", score)
    return score


def time_series_cv(X, y, n_splits=5, alpha=1.0):
    """Evaluate Ridge regression with leak-free TimeSeriesSplit cross-validation."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for train_idx, test_idx in tscv.split(X):
        model = create_model(X[train_idx], y[train_idx], alpha=alpha)
        scores.append(float(model.score(X[test_idx], y[test_idx])))
    return scores


def far_prediction(regression_model, last_price, steps=48, start_timestamp=None, freq=None):
    """Recursively forecast `steps` future 1-step prices from `last_price`."""
    freq_str = freq or f"{util.timeframe_to_minutes(const.candle_size)}min"
    start_ts = pd.Timestamp(start_timestamp) if start_timestamp is not None else pd.Timestamp.utcnow()

    pred_values = [float(last_price)]
    current = np.array([[float(last_price)]], dtype=float)
    for _ in range(steps):
        next_val = float(regression_model.predict(current).ravel()[0])
        pred_values.append(next_val)
        current = np.array([[next_val]], dtype=float)

    future_df = pd.DataFrame({"CLOSE": pred_values})
    future_df["date"] = pd.date_range(start=start_ts, periods=len(future_df), freq=freq_str)
    return future_df


class RidgeForecaster(BaseForecaster):
    """Leak-free lagged Ridge regression forecaster."""

    name = "ridge"

    def __init__(self, n_lags=4, alpha=1.0):
        self.n_lags = n_lags
        self.alpha = alpha
        self.model = None
        self.x_scaler = None
        self.y_scaler = None

    def _build_lag_matrix(self, series: pd.Series) -> pd.DataFrame:
        df = pd.DataFrame({"CLOSE": series.astype(float)}, index=series.index)
        return trading_window_mul_col(df, n_lags=self.n_lags)

    def fit(self, series: pd.Series):
        lag_df = self._build_lag_matrix(series)
        feature_cols = [c for c in lag_df.columns if c != "Target"]
        X = lag_df[feature_cols].to_numpy(dtype=float)
        y = lag_df[["Target"]].to_numpy(dtype=float)

        self.x_scaler = MinMaxScaler(feature_range=(0, 1))
        self.y_scaler = MinMaxScaler(feature_range=(0, 1))
        X_scaled = self.x_scaler.fit_transform(X)
        y_scaled = self.y_scaler.fit_transform(y)

        self.model = create_model(X_scaled, y_scaled, alpha=self.alpha)
        return self

    def predict_next(self, series: pd.Series) -> pd.Series:
        if self.model is None:
            raise RuntimeError("RidgeForecaster must be fit before calling predict_next()")
        df = pd.DataFrame({"CLOSE": series.astype(float)}, index=series.index)
        feats = pd.DataFrame(index=df.index)
        for lag in range(self.n_lags - 1, -1, -1):
            col_name = "CLOSE" if lag == 0 else f"lag_{lag}"
            feats[col_name] = df["CLOSE"].shift(lag)
        valid = feats.dropna()
        X_scaled = self.x_scaler.transform(valid.to_numpy(dtype=float))
        y_pred_scaled = self.model.predict(X_scaled).reshape(-1, 1)
        y_pred = self.y_scaler.inverse_transform(y_pred_scaled).ravel()
        return pd.Series(y_pred, index=valid.index, name="predicted_close")


def run(data_f, steps=48, alpha=1.0):
    """Train a leak-free Ridge model on CLOSE prices and recursively forecast `steps` future bars."""
    window_df = trading_window(data_f, n=1)
    split_data = split_and_scale_chronological(window_df, train_ratio=0.70, scale=False)
    model = create_model(split_data["feature_train"], split_data["target_train"], alpha=alpha)
    test_model(model, split_data["feature_test"], split_data["target_test"])

    last_pred = float(model.predict(split_data["feature_test"][-1:]).ravel()[0])
    last_ts = data_f.index[-1] if isinstance(data_f.index, pd.DatetimeIndex) else None
    return far_prediction(model, last_pred, steps=steps, start_timestamp=last_ts)


def main():
    df = ld.load_data()
    window_df = trading_window(df, n=1)
    split_data = split_and_scale_chronological(window_df, train_ratio=0.70, scale=True)
    model = create_model(split_data["feature_train"], split_data["target_train"])
    score = test_model(model, split_data["feature_test"], split_data["target_test"])
    preds = model.predict(split_data["feature_test"]).ravel()
    actual = split_data["target_test"].ravel()
    vis.plot_data_many([preds, actual], f"Ridge Predicted vs Actual (R2={score:.4f})", "step", "scaled price", ["predicted", "actual"])
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
