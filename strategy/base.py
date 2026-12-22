from abc import ABC, abstractmethod

import pandas as pd


def fee_rate(fee_bps: float = 0.0) -> float:
    """Convert basis points (e.g. 10 bps = 0.10%) to a decimal return deduction."""
    return max(0.0, float(fee_bps)) / 10_000.0


class BaseStrategy(ABC):
    """Unified interface for all rule-based and ML-driven backtesting strategies."""

    name: str = "base"

    @abstractmethod
    def run(self, df: pd.DataFrame, fee_bps: float = 0.0) -> pd.DataFrame:
        """Execute strategy on OHLCV/indicator DataFrame and return DataFrame with `signal` and `ret`."""
        raise NotImplementedError
