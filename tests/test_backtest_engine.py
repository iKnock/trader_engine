import numpy as np
import pandas as pd

from backtest.engine import BacktestConfig, BacktestEngine, run_backtest


def test_backtest_engine_long_short_and_fees():
    df = pd.DataFrame(
        {
            "OPEN": [100.0, 110.0, 121.0, 108.9],
            "HIGH": [100.0, 110.0, 121.0, 108.9],
            "LOW": [100.0, 110.0, 121.0, 108.9],
            "CLOSE": [100.0, 110.0, 121.0, 108.9],
            "target_position": [1, 1, -1, 0],
        }
    )
    # 10 bps fee + 5 bps slippage = 0.0015 per unit turnover
    res = run_backtest(df, fee_bps=10.0, slippage_bps=5.0)
    cost = 0.0015

    # Bar 0: enter long (+1) -> turnover 1, ret = -cost
    assert np.isclose(res["ret"].iloc[0], -cost)
    # Bar 1: hold long (+1) from 100 -> 110 (+10%), turnover 0
    assert np.isclose(res["ret"].iloc[1], 0.10)
    # Bar 2: hold long from 110 -> 121 (+10%), then flip to short (-1) -> turnover 2
    assert np.isclose(res["ret"].iloc[2], 0.10 - 2.0 * cost)
    # Bar 3: hold short from 121 -> 108.9 (121/108.9 - 1), then exit to 0 -> turnover 1
    assert np.isclose(res["ret"].iloc[3], (121.0 / 108.9) - 1.0 - cost)
    assert res["signal"].iloc[3] == "Exit"


def test_backtest_engine_atr_stop_loss():
    df = pd.DataFrame(
        {
            "OPEN": [100.0, 100.0, 95.0],
            "HIGH": [101.0, 101.0, 96.0],
            "LOW": [99.0, 92.0, 94.0],  # Bar 1 breaches 100 - 1*5 = 95 stop
            "CLOSE": [100.0, 93.0, 95.0],
            "ATR": [5.0, 5.0, 5.0],
            "target_position": [1, 1, 0],
        }
    )
    engine = BacktestEngine(BacktestConfig(fee_bps=0.0, slippage_bps=0.0, atr_stop_mult=1.0))
    res = engine.run(df)

    # Stopped out at 95.0 (-5%) instead of close 93.0 (-7%)
    assert np.isclose(res["ret"].iloc[1], -0.05)
    assert res["position"].iloc[1] == 0
    assert res["signal"].iloc[1] == "Stop Loss"


def test_backtest_engine_flat_stays_zero():
    df = pd.DataFrame(
        {
            "CLOSE": [100.0, 150.0, 80.0],
            "target_position": [0, 0, 0],
        }
    )
    res = run_backtest(df, fee_bps=10.0)
    assert np.allclose(res["ret"].values, 0.0)
    assert (res["position"].values == 0).all()
