import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class RiskConfig:
    """Hard risk guardrails applied before any paper or live order is submitted."""

    max_order_notional: float = 250.0      # Hard cap in quote currency (e.g. EUR/USDT) per order
    max_position_pct: float = 0.25         # Max fraction of account equity allocated to one position
    risk_per_trade_pct: float = 0.01       # Fraction of equity risked per 1-ATR stop distance
    max_daily_loss_pct: float = 0.03       # Circuit breaker: halt new entries if daily loss >= 3%
    max_drawdown_pct: float = 0.10         # Circuit breaker: halt new entries if drawdown >= 10%
    kill_switch_file: str = ".kill_switch" # Presence of this file immediately halts all trading


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    quantity: float
    notional: float
    reason: str


class RiskManager:
    """Evaluates kill switch, drawdown/daily-loss circuit breakers, and volatility-based sizing."""

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()

    def is_kill_switch_active(self) -> bool:
        env_flag = os.getenv("TRADER_KILL_SWITCH", "").strip().lower()
        if env_flag in ("1", "true", "yes", "on"):
            return True
        if self.config.kill_switch_file and Path(self.config.kill_switch_file).exists():
            return True
        return False

    def compute_position_size(
        self,
        equity: float,
        price: float,
        atr: Optional[float] = None,
    ) -> float:
        """Compute base-asset order quantity bounded by ATR risk, max_position_pct, and max_order_notional."""
        if equity <= 0.0 or price <= 0.0:
            return 0.0

        max_notional_by_equity = equity * max(0.0, self.config.max_position_pct)
        allowed_notional = min(max_notional_by_equity, max(0.0, self.config.max_order_notional))

        if atr is not None and atr > 0.0:
            risk_budget = equity * max(0.0, self.config.risk_per_trade_pct)
            atr_qty = risk_budget / atr
            atr_notional = atr_qty * price
            allowed_notional = min(allowed_notional, atr_notional)

        return float(allowed_notional / price)

    def evaluate_order(
        self,
        side: str,
        price: float,
        equity: float,
        peak_equity: float,
        daily_pnl: float = 0.0,
        atr: Optional[float] = None,
        is_closing: bool = False,
    ) -> RiskDecision:
        """Approve or reject an order and return the risk-capped base-asset quantity."""
        if self.is_kill_switch_active():
            return RiskDecision(False, 0.0, 0.0, "Blocked: kill switch is active")

        if price <= 0.0 or equity <= 0.0:
            return RiskDecision(False, 0.0, 0.0, "Blocked: invalid price or non-positive equity")

        # Always allow closing/reducing positions unless kill switch is triggered
        if not is_closing:
            if peak_equity > 0.0:
                drawdown = (peak_equity - equity) / peak_equity
                if drawdown >= self.config.max_drawdown_pct:
                    return RiskDecision(
                        False,
                        0.0,
                        0.0,
                        f"Blocked: max drawdown circuit breaker triggered ({drawdown:.2%} >= {self.config.max_drawdown_pct:.2%})",
                    )

            if daily_pnl < 0.0 and abs(daily_pnl) / equity >= self.config.max_daily_loss_pct:
                return RiskDecision(
                    False,
                    0.0,
                    0.0,
                    f"Blocked: daily loss limit triggered ({abs(daily_pnl)/equity:.2%} >= {self.config.max_daily_loss_pct:.2%})",
                )

        qty = self.compute_position_size(equity=equity, price=price, atr=atr)
        notional = qty * price
        if qty <= 0.0 or notional <= 0.0:
            return RiskDecision(False, 0.0, 0.0, "Blocked: computed order size is zero")

        return RiskDecision(True, qty, notional, f"Approved {side} order")
