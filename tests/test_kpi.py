import numpy as np
import pandas as pd

import performance_evaluation.performance_kpi as kpi


def test_kpi_constant_positive_returns():
    # 10 periods/year, 10% per period for 10 periods => CAGR = (1.1^10) - 1
    df = pd.DataFrame({"ret": np.full(10, 0.10), "CLOSE": np.linspace(100, 200, 10)})
    expected_cagr = (1.10 ** 10) - 1.0
    assert np.isclose(kpi.CAGR(df, ret="ret", periods_per_year=10), expected_cagr, rtol=1e-6)
    assert kpi.volatility(df, ret="ret", periods_per_year=10) == 0.0
    assert kpi.sharpe(df, rf=0.025, ret="ret", periods_per_year=10) == 0.0
    assert kpi.max_dd(df, return_key="ret") == 0.0


def test_kpi_max_drawdown_exact():
    # Equity path: 1.0 -> 1.2 -> 0.9 -> 1.08 => max drawdown = (1.2 - 0.9) / 1.2 = 0.25
    df = pd.DataFrame({"ret": [0.0, 0.20, -0.25, 0.20]})
    assert np.isclose(kpi.max_dd(df, return_key="ret"), 0.25, atol=1e-9)


def test_kpi_volatility_uses_strategy_ret_not_close():
    # Strategy sits in cash (ret == 0) while CLOSE swings wildly
    df = pd.DataFrame({"CLOSE": [100.0, 200.0, 50.0, 300.0], "ret": [0.0, 0.0, 0.0, 0.0]})
    assert kpi.volatility(df, ret="ret", periods_per_year=252) == 0.0
    assert kpi.sortino(df, rf=0.0, ret="ret", periods_per_year=252) == 0.0
