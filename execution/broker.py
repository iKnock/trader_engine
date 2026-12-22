import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime as dt, timezone as tz
from typing import Callable, Optional

from risk.risk_manager import RiskManager

LIVE_ARM_ENV_VAR = "TRADER_ALLOW_LIVE_ORDERS"
LIVE_ARM_PHRASE = "YES_I_UNDERSTAND_REAL_MONEY"


class LiveExecutionBlockedError(PermissionError):
    """Raised whenever a real-money order is attempted without all safety gates satisfied."""


@dataclass(frozen=True)
class OrderRequest:
    symbol: str
    side: str  # "buy" or "sell"
    quantity: float
    reference_price: float
    order_type: str = "market"
    client_order_id: str = field(default_factory=lambda: f"te-{uuid.uuid4().hex[:16]}")
    reason: str = ""


@dataclass(frozen=True)
class OrderFill:
    client_order_id: str
    exchange_order_id: str
    symbol: str
    side: str
    quantity: float
    fill_price: float
    fee: float
    mode: str  # "paper", "dry_run", or "live"
    status: str  # "filled", "simulated", "rejected", "cancelled"
    timestamp: str = field(default_factory=lambda: dt.now(tz.utc).isoformat())
    message: str = ""


def default_console_approval(order: OrderRequest) -> bool:
    """Interactive human-in-the-loop gate requiring explicit confirmation before a real order."""
    notional = order.quantity * order.reference_price
    print("\n" + "=" * 60)
    print("REAL-MONEY ORDER APPROVAL REQUIRED")
    print(f"  Symbol:    {order.symbol}")
    print(f"  Side:      {order.side.upper()}")
    print(f"  Quantity:  {order.quantity:.8f}")
    print(f"  Est Price: {order.reference_price:.2f} (Est Notional: {notional:.2f})")
    print(f"  Order ID:  {order.client_order_id}")
    print(f"  Reason:    {order.reason}")
    print("=" * 60)
    response = input("Type 'EXECUTE' to place this REAL order (anything else cancels): ").strip()
    return response == "EXECUTE"


class LiveExecutionGuard:
    """Multi-gate safety controller ensuring real-money orders only run when explicitly armed.

    All of the following must pass before a real exchange order is allowed:
      1. `live_armed=True` was explicitly passed (e.g. via CLI `--mode live --confirm-live-trading`).
      2. Environment variable `TRADER_ALLOW_LIVE_ORDERS=YES_I_UNDERSTAND_REAL_MONEY` is set.
      3. `RiskManager.is_kill_switch_active()` is False.
      4. If `require_manual_approval=True` (the default), the approval callback returns True.
    """

    def __init__(
        self,
        live_armed: bool = False,
        require_manual_approval: bool = True,
        approval_callback: Optional[Callable[[OrderRequest], bool]] = None,
        risk_manager: Optional[RiskManager] = None,
    ):
        self.live_armed = bool(live_armed)
        self.require_manual_approval = bool(require_manual_approval)
        self.approval_callback = approval_callback or default_console_approval
        self.risk_manager = risk_manager or RiskManager()

    def assert_armed(self) -> None:
        if not self.live_armed:
            raise LiveExecutionBlockedError(
                "Live trading is NOT armed. Pass live_armed=True / --mode live --confirm-live-trading."
            )
        if os.getenv(LIVE_ARM_ENV_VAR, "").strip() != LIVE_ARM_PHRASE:
            raise LiveExecutionBlockedError(
                f"Live trading blocked: set environment variable {LIVE_ARM_ENV_VAR}={LIVE_ARM_PHRASE} to arm real orders."
            )
        if self.risk_manager.is_kill_switch_active():
            raise LiveExecutionBlockedError("Live trading blocked: kill switch is active.")

    def authorize_order(self, order: OrderRequest) -> bool:
        self.assert_armed()
        if self.require_manual_approval:
            return bool(self.approval_callback(order))
        return True


class ExecutionBroker(ABC):
    """Unified broker interface implemented by PaperBroker and CCXTBroker."""

    @abstractmethod
    def get_position(self, symbol: str) -> float:
        """Return current base-asset position (+long, -short, 0 flat)."""
        raise NotImplementedError

    @abstractmethod
    def get_equity(self, symbol: str, mark_price: float) -> float:
        """Return current total account equity marked at `mark_price`."""
        raise NotImplementedError

    @abstractmethod
    def place_order(self, order: OrderRequest) -> OrderFill:
        """Submit an order and return an OrderFill."""
        raise NotImplementedError
