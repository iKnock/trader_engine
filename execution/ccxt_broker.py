import logging
import os
import sqlite3
from pathlib import Path
from typing import Optional, Union

import ccxt

from execution.broker import (
    ExecutionBroker,
    LiveExecutionGuard,
    OrderFill,
    OrderRequest,
)

logger = logging.getLogger(__name__)


class CCXTBroker(ExecutionBroker):
    """Real-money CCXT exchange broker protected by LiveExecutionGuard and optional dry-run mode.

    API credentials are read strictly from environment variables:
      - EXCHANGE_API_KEY
      - EXCHANGE_API_SECRET
    """

    def __init__(
        self,
        exchange_id: str = "binance",
        guard: Optional[LiveExecutionGuard] = None,
        dry_run: bool = True,
        sandbox: bool = False,
        audit_db_path: Union[str, Path] = "artifacts/live_orders_audit.db",
        exchange_client=None,
    ):
        self.exchange_id = exchange_id
        self.guard = guard or LiveExecutionGuard(live_armed=False, require_manual_approval=True)
        self.dry_run = bool(dry_run)
        self.sandbox = bool(sandbox)
        self.audit_db_path = Path(audit_db_path)
        self.audit_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._exchange = exchange_client
        self._init_audit_db()

    def _init_audit_db(self) -> None:
        with sqlite3.connect(self.audit_db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS live_orders (
                    client_order_id TEXT PRIMARY KEY,
                    exchange_order_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    fee REAL NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    message TEXT
                )
                """
            )

    def _record_audit(self, fill: OrderFill) -> None:
        with sqlite3.connect(self.audit_db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO live_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    fill.client_order_id,
                    fill.exchange_order_id,
                    fill.symbol,
                    fill.side,
                    fill.quantity,
                    fill.fill_price,
                    fill.fee,
                    fill.mode,
                    fill.status,
                    fill.timestamp,
                    fill.message,
                ),
            )

    def _get_exchange(self):
        if self._exchange is not None:
            return self._exchange

        api_key = os.getenv("EXCHANGE_API_KEY", "").strip()
        api_secret = os.getenv("EXCHANGE_API_SECRET", "").strip()
        if not api_key or not api_secret:
            raise RuntimeError(
                "Missing EXCHANGE_API_KEY or EXCHANGE_API_SECRET environment variables for CCXTBroker."
            )

        exchange_cls = getattr(ccxt, self.exchange_id)
        exchange = exchange_cls(
            {
                "apiKey": api_key,
                "secret": api_secret,
                "enableRateLimit": True,
            }
        )
        if self.sandbox and hasattr(exchange, "set_sandbox_mode"):
            exchange.set_sandbox_mode(True)
        exchange.load_markets()
        self._exchange = exchange
        return self._exchange

    def get_position(self, symbol: str) -> float:
        base_asset = symbol.split("/")[0]
        balance = self._get_exchange().fetch_balance()
        return float(balance.get("total", {}).get(base_asset, 0.0))

    def get_equity(self, symbol: str, mark_price: float) -> float:
        base_asset, quote_asset = symbol.split("/")
        balance = self._get_exchange().fetch_balance()
        totals = balance.get("total", {})
        base_qty = float(totals.get(base_asset, 0.0))
        quote_qty = float(totals.get(quote_asset, 0.0))
        return quote_qty + base_qty * float(mark_price)

    def place_order(self, order: OrderRequest) -> OrderFill:
        side = order.side.lower()
        if side not in ("buy", "sell"):
            raise ValueError(f"Unsupported order side: {order.side}")
        if order.quantity <= 0.0:
            raise ValueError("Order quantity must be positive")

        if self.dry_run:
            fill = OrderFill(
                client_order_id=order.client_order_id,
                exchange_order_id=f"dryrun-{order.client_order_id}",
                symbol=order.symbol,
                side=side,
                quantity=float(order.quantity),
                fill_price=float(order.reference_price),
                fee=0.0,
                mode="dry_run",
                status="simulated",
                message=f"Dry-run only (no real order sent): {order.reason}",
            )
            self._record_audit(fill)
            logger.info("DRY-RUN order logged (not sent): %s", fill)
            return fill

        # Enforce all multi-gate live-trading safety checks + optional human approval
        approved = self.guard.authorize_order(order)
        if not approved:
            fill = OrderFill(
                client_order_id=order.client_order_id,
                exchange_order_id="cancelled-by-operator",
                symbol=order.symbol,
                side=side,
                quantity=float(order.quantity),
                fill_price=float(order.reference_price),
                fee=0.0,
                mode="live",
                status="cancelled",
                message="Order cancelled at manual approval prompt",
            )
            self._record_audit(fill)
            logger.warning("Live order cancelled by operator: %s", order.client_order_id)
            return fill

        exchange = self._get_exchange()
        params = {"clientOrderId": order.client_order_id}
        resp = exchange.create_order(
            symbol=order.symbol,
            type=order.order_type,
            side=side,
            amount=order.quantity,
            params=params,
        )
        fill_price = float(resp.get("average") or resp.get("price") or order.reference_price)
        fee_info = resp.get("fee") or {}
        fee_cost = float(fee_info.get("cost") or 0.0)

        fill = OrderFill(
            client_order_id=order.client_order_id,
            exchange_order_id=str(resp.get("id", "")),
            symbol=order.symbol,
            side=side,
            quantity=float(resp.get("filled") or order.quantity),
            fill_price=fill_price,
            fee=fee_cost,
            mode="live",
            status=str(resp.get("status") or "filled"),
            message=order.reason,
        )
        self._record_audit(fill)
        logger.info("LIVE order executed on %s: %s", self.exchange_id, fill)
        return fill
