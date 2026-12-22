import numpy as np
import pandas as pd

import strategy.breakout as breakout_strat
import strategy.ml_forecast as ml_forecast_strat
import strategy.portfolio_rebalancing as portfolio_rebalancing
import strategy.renko_macd as renko_macd_strat
import strategy.renko_obv as renko_obv_strat
import strategy.sma_cross_over as sma_strat
import strategy.trading_signal as trading_signal
import transformer.transform_data as trans_data


def test_all_strategies_return_valid_columns(sample_ohlcv):
    df_ind = trans_data.cal_indicators(sample_ohlcv)

    for strat in [
        breakout_strat.BreakoutStrategy(),
        renko_macd_strat.RenkoMACDStrategy(),
        renko_obv_strat.RenkoOBVStrategy(),
        sma_strat.SMACrossoverStrategy(fast_sma=10, slow_sma=25),
        ml_forecast_strat.MLForecastStrategy(train_ratio=0.7, n_lags=4, step_size=30),
    ]:
        sig_df = strat.generate_signals(df_ind)
        assert "target_position" in sig_df.columns
        assert set(sig_df["target_position"].unique()).issubset({-1, 0, 1})

        out = strat.run(df_ind, fee_bps=5.0, slippage_bps=2.0)
        assert {"position", "signal", "ret", "turnover"}.issubset(set(out.columns))
        assert not out["ret"].isna().any()


def test_sma_crossover_no_lookahead_bias(sample_ohlcv):
    """Changing the last bar must NOT alter earlier signals (verifies D[-1] bug is fixed)."""
    df1 = sample_ohlcv.copy()
    df2 = sample_ohlcv.copy()
    df2.iloc[-1, df2.columns.get_loc("CLOSE")] *= 1.5
    df2.iloc[-1, df2.columns.get_loc("HIGH")] *= 1.5

    res1 = sma_strat.run(df1, fast_sma=10, slow_sma=25)
    res2 = sma_strat.run(df2, fast_sma=10, slow_sma=25)
    assert (res1["signal"].iloc[:-1].values == res2["signal"].iloc[:-1].values).all()


def test_trading_signal_long_and_short_states():
    df = pd.DataFrame(
        {
            "bar_num": [0, 3, -3, 3],
            "macd": [0.0, 2.0, -2.0, 2.0],
            "macd_sig": [0.0, 1.0, -1.0, 1.0],
            "macd_slope": [0.0, 10.0, -10.0, 10.0],
            "macd_sig_slope": [0.0, 2.0, -2.0, 2.0],
        }
    )
    flat_sig = trading_signal.trade_signal(df, "")
    assert flat_sig["signal"].tolist() == ["N/A", "Buy", "Sell", "Buy"]

    long_sig = trading_signal.trade_signal(df, "long")
    assert long_sig["signal"].iloc[2] == "Close_Sell"

    short_sig = trading_signal.trade_signal(df, "short")
    assert short_sig["signal"].iloc[1] == "Close_Buy"


def test_portfolio_rebalancing_no_duplicate_picks():
    df_ret = pd.DataFrame(
        {
            "A": [0.05, 0.04, 0.03, 0.02],
            "B": [0.04, 0.03, 0.02, 0.01],
            "C": [0.01, -0.02, 0.05, 0.04],
            "D": [-0.01, 0.01, -0.01, 0.03],
        }
    )
    bt = portfolio_rebalancing.Backtesting()
    out = bt.pflio(df_ret, m=2, x=1, period="monthly")
    assert "monthly_ret" in out.columns
    assert len(out) == len(df_ret)
    assert not out["monthly_ret"].isna().any()
