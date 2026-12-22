from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for centralized position accounting, stops, and execution costs."""

    fee_bps: float = 0.0
    slippage_bps: float = 0.0
    atr_stop_mult: Optional[float] = None
    atr_col: str = "ATR"

    @property
    def total_cost_rate(self) -> float:
        return max(0.0, float(self.fee_bps) + float(self.slippage_bps)) / 10_000.0


def position_to_label(pos: int) -> str:
    if pos > 0:
        return "Buy"
    if pos < 0:
        return "Sell"
    return "N/A"


class BacktestEngine:
    """Centralized bar-by-bar backtest engine.

    Strategies emit desired `target_position` values in {-1, 0, +1} at bar close.
    The engine handles:
      - Position state transitions & turnover
      - Optional intrabar ATR stop-loss execution (using prior bar's close and ATR)
      - Transaction fees and slippage deduction on position changes
      - Per-bar return (`ret`) and executed position (`position`) accounting
    """

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()

    def run(self, df: pd.DataFrame, target_col: str = "target_position") -> pd.DataFrame:
        out = df.copy()
        n = len(out)
        if n == 0:
            out["position"] = np.array([], dtype=int)
            out["signal"] = np.array([], dtype=object)
            out["ret"] = np.array([], dtype=float)
            out["turnover"] = np.array([], dtype=float)
            return out

        if target_col not in out.columns:
            raise ValueError(f"BacktestEngine requires '{target_col}' column in DataFrame")

        targets = np.clip(np.rint(out[target_col].fillna(0).to_numpy(dtype=float)), -1, 1).astype(int)
        closes = out["CLOSE"].to_numpy(dtype=float)
        highs = out["HIGH"].to_numpy(dtype=float) if "HIGH" in out.columns else closes
        lows = out["LOW"].to_numpy(dtype=float) if "LOW" in out.columns else closes

        use_atr_stop = (
            self.config.atr_stop_mult is not None
            and self.config.atr_stop_mult > 0
            and self.config.atr_col in out.columns
        )
        atrs = out[self.config.atr_col].to_numpy(dtype=float) if use_atr_stop else None
        cost_rate = self.config.total_cost_rate

        executed_pos = np.zeros(n, dtype=int)
        returns = np.zeros(n, dtype=float)
        turnover = np.zeros(n, dtype=float)
        signals = ["N/A"] * n

        # Initial bar entry (if any) incurs entry cost, zero holding return on bar 0
        current_pos = int(targets[0])
        if current_pos != 0:
            turnover[0] = abs(current_pos)
            returns[0] = -turnover[0] * cost_rate
        executed_pos[0] = current_pos
        signals[0] = position_to_label(current_pos)

        for i in range(1, n):
            prev_pos = current_pos
            desired_pos = int(targets[i])
            bar_ret = 0.0
            stopped_out = False

            # 1. Realize holding return from bar i-1 -> bar i (with optional intrabar ATR stop-loss)
            if prev_pos == 1:
                if use_atr_stop and not np.isnan(atrs[i - 1]):
                    stop_price = closes[i - 1] - self.config.atr_stop_mult * atrs[i - 1]
                    if lows[i] < stop_price and closes[i - 1] > 0:
                        bar_ret = (stop_price / closes[i - 1]) - 1.0
                        current_pos = 0
                        stopped_out = True
                if not stopped_out and closes[i - 1] > 0:
                    bar_ret = (closes[i] / closes[i - 1]) - 1.0

            elif prev_pos == -1:
                if use_atr_stop and not np.isnan(atrs[i - 1]):
                    stop_price = closes[i - 1] + self.config.atr_stop_mult * atrs[i - 1]
                    if highs[i] > stop_price and stop_price > 0:
                        bar_ret = (closes[i - 1] / stop_price) - 1.0
                        current_pos = 0
                        stopped_out = True
                if not stopped_out and closes[i] > 0:
                    bar_ret = (closes[i - 1] / closes[i]) - 1.0

            # 2. Apply stop-out exit or transition to desired target position at bar i close
            if stopped_out:
                bar_turnover = abs(prev_pos)  # closed position at stop
                if desired_pos != 0 and desired_pos != prev_pos:
                    # Allow immediate reversal if strategy signaled opposite direction on same bar
                    bar_turnover += abs(desired_pos)
                    current_pos = desired_pos
                bar_ret -= bar_turnover * cost_rate
                turnover[i] = bar_turnover
                executed_pos[i] = current_pos
                signals[i] = "Stop Loss" if current_pos == 0 else position_to_label(current_pos)
            else:
                bar_turnover = abs(desired_pos - prev_pos)
                bar_ret -= bar_turnover * cost_rate
                current_pos = desired_pos
                turnover[i] = bar_turnover
                executed_pos[i] = current_pos
                if prev_pos != 0 and current_pos == 0:
                    signals[i] = "Exit"
                else:
                    signals[i] = position_to_label(current_pos)

            returns[i] = bar_ret

        out["position"] = executed_pos
        out["signal"] = np.array(signals, dtype=object)
        out["ret"] = returns
        out["turnover"] = turnover
        return out


def run_backtest(
    df: pd.DataFrame,
    target_col: str = "target_position",
    fee_bps: float = 0.0,
    slippage_bps: float = 0.0,
    atr_stop_mult: Optional[float] = None,
) -> pd.DataFrame:
    """Convenience function to run BacktestEngine on a DataFrame containing target positions."""
    config = BacktestConfig(
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        atr_stop_mult=atr_stop_mult,
    )
    return BacktestEngine(config=config).run(df, target_col=target_col)
