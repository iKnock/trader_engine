import numpy as np

from ml_engine.features import build_stationary_features
from ml_engine.meta_labeling import MetaLabelingClassifier
from strategy.meta_labeled import MetaLabeledStrategy


def test_stationary_features_are_causal(sample_ohlcv):
    df1 = sample_ohlcv.copy()
    df2 = sample_ohlcv.copy()
    df2.iloc[-1, df2.columns.get_loc("CLOSE")] *= 2.0
    df2.iloc[-1, df2.columns.get_loc("HIGH")] *= 2.0

    f1 = build_stationary_features(df1).iloc[:-1].fillna(0.0)
    f2 = build_stationary_features(df2).iloc[:-1].fillna(0.0)
    assert np.allclose(f1.to_numpy(), f2.to_numpy())


def test_meta_labeling_classifier_roundtrip(sample_ohlcv, tmp_path):
    feats = build_stationary_features(sample_ohlcv).dropna()
    y = (feats["log_ret_1"] > 0).astype(int)

    clf = MetaLabelingClassifier(model_type="logreg").fit(feats.iloc[:150], y.iloc[:150])
    p1 = clf.predict_proba(feats.iloc[150:])
    assert ((p1 >= 0.0) & (p1 <= 1.0)).all()

    saved = clf.save(tmp_path / "meta.joblib")
    loaded = MetaLabelingClassifier.load(saved)
    p2 = loaded.predict_proba(feats.iloc[150:])
    assert np.allclose(p1, p2)


def test_meta_labeled_strategy_runs_through_backtest_engine(sample_ohlcv):
    strat = MetaLabeledStrategy(train_ratio=0.6, step_size=40, prob_threshold=0.5)
    sig_df = strat.generate_signals(sample_ohlcv)
    assert "target_position" in sig_df.columns
    assert set(sig_df["target_position"].unique()).issubset({-1, 0, 1})

    res = strat.run(sample_ohlcv, fee_bps=5.0, slippage_bps=2.0)
    assert {"position", "signal", "ret", "turnover"}.issubset(set(res.columns))
    assert not res["ret"].isna().any()
