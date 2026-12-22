import numpy as np
import pandas as pd

import transformer.indicators as indicators


def build_stationary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build causal, stationary ML features from OHLCV (and indicator) columns.

    All features at bar `t` depend strictly on data at bars `<= t`.
    """
    work = df.copy()
    if "RSI" not in work.columns or "ATR" not in work.columns or "BB_Width" not in work.columns:
        work = indicators.calc_and_add_indicators(work)

    close = work["CLOSE"].astype(float).replace(0, np.nan)
    vol = work["VOLUME"].astype(float)

    feats = pd.DataFrame(index=work.index)
    feats["log_ret_1"] = np.log(close / close.shift(1))
    feats["log_ret_4"] = np.log(close / close.shift(4))
    feats["log_ret_12"] = np.log(close / close.shift(12))
    feats["hl_range_pct"] = (work["HIGH"].astype(float) - work["LOW"].astype(float)) / close
    feats["atr_pct"] = work["ATR"].astype(float) / close
    feats["rsi_centered"] = (work["RSI"].astype(float) - 50.0) / 50.0
    feats["adx_scaled"] = work["ADX"].astype(float) / 100.0
    bb_width = work["BB_Width"].astype(float).replace(0, np.nan)
    feats["bb_pos"] = (close - work["LB"].astype(float)) / bb_width
    feats["macd_hist_pct"] = (work["MACD"].astype(float) - work["Signal"].astype(float)) / close
    vol_ma = vol.rolling(20).mean().replace(0, np.nan)
    feats["vol_ratio"] = vol / vol_ma

    return feats.replace([np.inf, -np.inf], np.nan)
