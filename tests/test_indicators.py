import numpy as np
import pandas as pd

import transformer.indicators as ind


def test_calc_and_add_indicators_columns(sample_ohlcv):
    out = ind.calc_and_add_indicators(sample_ohlcv)
    expected = {
        "MACD",
        "Signal",
        "ATR",
        "MB",
        "UB",
        "LB",
        "BB_Width",
        "ADX",
        "RSI",
        "roll_max_cp",
        "roll_min_cp",
        "roll_max_vol",
    }
    assert expected.issubset(set(out.columns))
    assert len(out) == len(sample_ohlcv)
    assert (out["UB"].dropna() >= out["LB"].dropna()).all()


def test_rsi_zero_loss_and_flat_series():
    dates = pd.date_range("2022-06-01", periods=30, freq="15min", tz="UTC")
    # Strictly increasing -> avg_loss == 0 -> RSI should be 100.0 (no inf/NaN)
    up_df = pd.DataFrame({"CLOSE": np.linspace(100.0, 200.0, 30)}, index=dates)
    rsi_up = ind.rsi(up_df, n=14).dropna()
    assert not rsi_up.empty
    assert np.allclose(rsi_up.values, 100.0)

    # Completely flat -> RSI should be 50.0 (no NaN)
    flat_df = pd.DataFrame({"CLOSE": np.full(30, 100.0)}, index=dates)
    rsi_flat = ind.rsi(flat_df, n=14).dropna()
    assert not rsi_flat.empty
    assert np.allclose(rsi_flat.values, 50.0)


def test_adx_flat_series_no_crash():
    dates = pd.date_range("2022-06-01", periods=40, freq="15min", tz="UTC")
    flat_df = pd.DataFrame(
        {
            "OPEN": np.full(40, 100.0),
            "HIGH": np.full(40, 100.0),
            "LOW": np.full(40, 100.0),
            "CLOSE": np.full(40, 100.0),
            "VOLUME": np.full(40, 10.0),
        },
        index=dates,
    )
    adx_vals = ind.adx(flat_df, n=14)
    assert len(adx_vals) == 40
    assert not np.isinf(adx_vals.fillna(0.0)).any()
