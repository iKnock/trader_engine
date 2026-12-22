import numpy as np
import pandas as pd

import utility.util as util


def _resolve_periods_per_year(periods_per_year=None):
    if periods_per_year is not None:
        return float(periods_per_year)
    return float(util.periods_per_year())


def _extract_returns(df, ret_col="ret"):
    if ret_col in df.columns:
        return df[ret_col].astype(float).fillna(0.0)
    if "CLOSE" in df.columns:
        return df["CLOSE"].astype(float).pct_change().fillna(0.0)
    raise KeyError(f"Neither '{ret_col}' nor 'CLOSE' found in DataFrame columns")


def CAGR(data_f_with_ret, ret="ret", periods_per_year=None):
    """Calculate Compound Annual Growth Rate of a strategy return series."""
    if data_f_with_ret.empty:
        return 0.0

    returns = _extract_returns(data_f_with_ret, ret)
    cum_return = (1.0 + returns).cumprod()
    final_val = float(cum_return.iloc[-1])
    if final_val <= 0.0:
        return -1.0

    ppy = _resolve_periods_per_year(periods_per_year)
    years = len(returns) / ppy
    if years <= 0.0:
        return 0.0

    return float(final_val ** (1.0 / years) - 1.0)


def volatility(df, ret="ret", periods_per_year=None):
    """Calculate annualized volatility of a strategy return series."""
    if len(df) < 2:
        return 0.0

    returns = _extract_returns(df, ret)
    std = float(returns.std())
    if np.isnan(std) or std == 0.0:
        return 0.0

    ppy = _resolve_periods_per_year(periods_per_year)
    return float(std * np.sqrt(ppy))


def sharpe(df, rf=0.025, ret="ret", periods_per_year=None):
    """Calculate annualized Sharpe Ratio of a strategy return series."""
    vol = volatility(df, ret=ret, periods_per_year=periods_per_year)
    if vol == 0.0:
        return 0.0
    cagr_val = CAGR(df, ret=ret, periods_per_year=periods_per_year)
    return float((cagr_val - rf) / vol)


def sortino(df, rf=0.025, ret="ret", periods_per_year=None):
    """Calculate annualized Sortino Ratio using downside deviation of strategy returns."""
    if len(df) < 2:
        return 0.0

    returns = _extract_returns(df, ret)
    neg_returns = returns[returns < 0.0]
    if len(neg_returns) < 2:
        return 0.0

    ppy = _resolve_periods_per_year(periods_per_year)
    neg_vol = float(neg_returns.std() * np.sqrt(ppy))
    if np.isnan(neg_vol) or neg_vol == 0.0:
        return 0.0

    cagr_val = CAGR(df, ret=ret, periods_per_year=periods_per_year)
    return float((cagr_val - rf) / neg_vol)


def max_dd(df, return_key="ret"):
    """Calculate maximum peak-to-trough drawdown fraction (0.0 to 1.0)."""
    if df.empty:
        return 0.0

    returns = _extract_returns(df, return_key)
    cum_return = (1.0 + returns).cumprod()
    cum_roll_max = cum_return.cummax()
    drawdown = cum_roll_max - cum_return
    drawdown_pct = drawdown / cum_roll_max.replace(0, np.nan)
    max_val = float(drawdown_pct.max())
    return 0.0 if np.isnan(max_val) else max_val


def return_on_period(df, period):
    """Calculate periodic percentage returns from CLOSE prices."""
    ohlc = df.copy()
    col_name = f"{period}_ret"
    ohlc[col_name] = ohlc["CLOSE"].pct_change()
    return ohlc[col_name].dropna()


def summarize_performance(df, rf=0.025, ret="ret", periods_per_year=None):
    """Return a clean summary dictionary of KPIs for a strategy result DataFrame."""
    returns = _extract_returns(df, ret)
    total_return = float((1.0 + returns).cumprod().iloc[-1] - 1.0) if not returns.empty else 0.0
    trade_count = 0
    if "signal" in df.columns and not df.empty:
        sig = df["signal"].astype(str)
        trade_count = int(((sig != sig.shift(1)) & sig.isin(["Buy", "Sell"])).sum())

    return {
        "total_return": total_return,
        "cagr": CAGR(df, ret=ret, periods_per_year=periods_per_year),
        "volatility": volatility(df, ret=ret, periods_per_year=periods_per_year),
        "sharpe": sharpe(df, rf=rf, ret=ret, periods_per_year=periods_per_year),
        "sortino": sortino(df, rf=rf, ret=ret, periods_per_year=periods_per_year),
        "max_dd": max_dd(df, return_key=ret),
        "trades": trade_count,
    }
