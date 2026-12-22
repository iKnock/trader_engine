import numpy as np
import pandas as pd

from ml_engine.registry import ModelRegistry, compute_dataset_hash
from ml_engine.simple_regression import RidgeForecaster
from ml_engine.tuning import tune_meta_labeling_walk_forward
from utility.monitoring import check_feature_drift, compute_psi


def test_walk_forward_tuning_and_threshold_selection(sample_ohlcv, tmp_path):
    report_path = tmp_path / "tuning_report.json"
    res = tune_meta_labeling_walk_forward(
        sample_ohlcv,
        model_types=("logreg",),
        thresholds=(0.45, 0.55),
        train_ratio=0.6,
        step_size=40,
        save_report_path=report_path,
    )
    assert report_path.exists()
    assert len(res["leaderboard"]) == 2
    assert res["best_config"]["model_type"] == "logreg"
    assert res["best_model"] is not None


def test_model_registry_versioning_and_best_lookup(sample_ohlcv, tmp_path):
    reg = ModelRegistry(
        registry_path=tmp_path / "registry.json",
        artifacts_dir=tmp_path / "models",
    )
    ds_hash = compute_dataset_hash(sample_ohlcv)
    m1 = RidgeForecaster(n_lags=4, alpha=1.0).fit(sample_ohlcv["CLOSE"].iloc[:200])
    m2 = RidgeForecaster(n_lags=4, alpha=2.0).fit(sample_ohlcv["CLOSE"].iloc[:200])

    e1 = reg.register("ridge_btc", m1, {"alpha": 1.0}, {"sharpe": 0.4}, dataset_hash=ds_hash)
    e2 = reg.register("ridge_btc", m2, {"alpha": 2.0}, {"sharpe": 1.2}, dataset_hash=ds_hash)

    assert e1["version"] == "v1"
    assert e2["version"] == "v2"
    assert reg.get_latest("ridge_btc")["version"] == "v2"
    best = reg.get_best("ridge_btc", metric="sharpe")
    assert best["version"] == "v2"

    loaded = reg.load_model(best)
    preds = loaded.predict_next(sample_ohlcv["CLOSE"].iloc[200:])
    assert not preds.isna().any()


def test_psi_and_feature_drift_detection():
    rng = np.random.default_rng(7)
    ref = pd.DataFrame({"f1": rng.normal(0.0, 1.0, 500), "f2": rng.normal(0.0, 1.0, 500)})
    same = pd.DataFrame({"f1": rng.normal(0.0, 1.0, 500), "f2": rng.normal(0.0, 1.0, 500)})
    shifted = pd.DataFrame({"f1": rng.normal(4.0, 1.0, 500), "f2": rng.normal(0.0, 1.0, 500)})

    assert compute_psi(ref["f1"].values, same["f1"].values) < 0.15
    ok_report = check_feature_drift(ref, same)
    assert ok_report["status"] in ("OK", "WARNING")

    drift_report = check_feature_drift(ref, shifted)
    assert drift_report["status"] == "DRIFT_DETECTED"
    assert "f1" in drift_report["drifted_features"]
