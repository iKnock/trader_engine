import numpy as np

from ml_engine.base import BaseForecaster
from ml_engine.simple_regression import RidgeForecaster
from ml_engine.walk_forward import walk_forward_predict


def test_walk_forward_predict_strictly_out_of_sample(sample_ohlcv):
    close = sample_ohlcv["CLOSE"]
    res = walk_forward_predict(
        close,
        forecaster_factory=lambda: RidgeForecaster(n_lags=4, alpha=1.0),
        initial_train_size=150,
        step_size=30,
        expanding=True,
    )
    # No predictions during initial warmup/training window
    assert res.predictions.iloc[:150].isna().all()
    # Out-of-sample predictions populated after initial_train_size
    assert res.predictions.iloc[150:].notna().all()
    assert res.n_retrains == 5
    assert res.mae >= 0.0
    assert res.rmse >= 0.0
    assert 0.0 <= res.directional_accuracy <= 1.0


def test_ridge_forecaster_save_and_load_roundtrip(sample_ohlcv, tmp_path):
    close = sample_ohlcv["CLOSE"]
    model = RidgeForecaster(n_lags=4, alpha=1.0).fit(close.iloc[:200])
    orig_preds = model.predict_next(close.iloc[200:])

    artifact = model.save(tmp_path / "ridge_model.joblib")
    loaded = BaseForecaster.load(artifact)
    loaded_preds = loaded.predict_next(close.iloc[200:])

    assert np.allclose(orig_preds.values, loaded_preds.values)
