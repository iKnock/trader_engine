from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd

from backtest.engine import BacktestConfig, BacktestEngine


def fee_rate(fee_bps: float = 0.0) -> float:
    """Convert basis points (e.g. 10 bps = 0.10%) to a decimal return deduction."""
    return max(0.0, float(fee_bps)) / 10_000.0


class BaseStrategy(ABC):
    """Unified interface for all rule-based and ML-driven strategies.

    Subclasses ONLY implement `generate_signals(df)` to produce `target_position` in {-1, 0, +1}.
    Position tracking, ATR stop-loss execution, fees/slippage, and return accounting are
    delegated to `BacktestEngine`.
    """

    name: str = "base"
    atr_stop_mult: Optional[float] = None

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `df` with a `target_position` column containing values in {-1, 0, +1}."""
        raise NotImplementedError

    def run(self, df: pd.DataFrame, fee_bps: float = 0.0, slippage_bps: float = 0.0) -> pd.DataFrame:
        """Generate target positions and execute them through the centralized BacktestEngine."""
        signals_df = self.generate_signals(df)
        config = BacktestConfig(
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            atr_stop_mult=self.atr_stop_mult,
        )
        return BacktestEngine(config=config).run(signals_df, target_col="target_position")
