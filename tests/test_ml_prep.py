import numpy as np
import pandas as pd

import ml_engine.simple_regression as sr


def test_split_and_scale_chronological_no_leakage():
    # Test set has a huge spike (1000.0); scaler fitted on train [0..69] must NOT see 1000.0
    close = np.concatenate([np.arange(70, dtype=float), np.full(30, 1000.0)])
    df = pd.DataFrame({"CLOSE": close})
    window_df = sr.trading_window(df, n=1)
    bundle = sr.split_and_scale_chronological(window_df, train_ratio=0.70, scale=True)

    # Train max should be 1.0; test values should exceed 1.0 because scaler only saw train
    assert np.isclose(bundle["feature_train"].max(), 1.0)
    assert bundle["feature_test"].max() > 1.0


def test_ridge_forecaster_fit_and_predict(sample_ohlcv):
    forecaster = sr.RidgeForecaster(n_lags=4, alpha=1.0).fit(sample_ohlcv["CLOSE"].iloc[:200])
    preds = forecaster.predict_next(sample_ohlcv["CLOSE"])
    assert len(preds) == len(sample_ohlcv) - 3
    assert not preds.isna().any()


def test_simple_regression_run_dynamic_dates(sample_ohlcv):
    fut = sr.run(sample_ohlcv, steps=10)
    assert len(fut) == 11
    assert "CLOSE" in fut.columns
    assert "date" in fut.columns
    assert fut["date"].iloc[0] == sample_ohlcv.index[-1]
