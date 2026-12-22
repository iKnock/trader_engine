import sqlite3
from pathlib import Path
from typing import List, Union

from execution.broker import ExecutionBroker, OrderFill, OrderRequest


class PaperBroker(ExecutionBroker):
    """SQLite-persisted paper trading broker with realistic fee and slippage simulation."""

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        fee_bps: float = 5.0,
        slippage_bps: float = 2.0,
        db_path: Union[str, Path] = "artifacts/paper_trading.db",
    ):
        self.initial_capital = float(initial_capital)
        self.fee_rate = max(0.0, float(fee_bps)) / 10_000.0
        self.slippage_rate = max(0.0, float(slippage_bps)) / 10_000.0
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS account_state (
                    key TEXT PRIMARY KEY,
                    value REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    quantity REAL NOT NULL,
                    avg_entry_price REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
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
            conn.execute(
                "INSERT OR IGNORE INTO account_state (key, value) VALUES ('cash', ?)",
                (self.initial_capital,),
            )
            conn.execute(
                "INSERT OR IGNORE INTO account_state (key, value) VALUES ('peak_equity', ?)",
                (self.initial_capital,),
            )

    def _get_state(self, key: str, default: float) -> float:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM account_state WHERE key = ?", (key,)).fetchone()
            return float(row[0]) if row else default

    def _set_state(self, key: str, value: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO account_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, float(value)),
            )

    def get_cash(self) -> float:
        return self._get_state("cash", self.initial_capital)

    def get_peak_equity(self) -> float:
        return self._get_state("peak_equity", self.initial_capital)

    def get_position(self, symbol: str) -> float:
        with self._connect() as conn:
            row = conn.execute("SELECT quantity FROM positions WHERE symbol = ?", (symbol,)).fetchone()
            return float(row[0]) if row else 0.0

    def get_equity(self, symbol: str, mark_price: float) -> float:
        equity = self.get_cash() + self.get_position(symbol) * float(mark_price)
        if equity > self.get_peak_equity():
            self._set_state("peak_equity", equity)
        return equity

    def list_orders(self) -> List[OrderFill]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT client_order_id, exchange_order_id, symbol, side, quantity, fill_price, fee, mode, status, timestamp, message "
                "FROM orders ORDER BY rowid ASC"
            ).fetchall()
        return [OrderFill(*row) for row in rows]

    def place_order(self, order: OrderRequest) -> OrderFill:
        side = order.side.lower()
        if side not in ("buy", "sell"):
            raise ValueError(f"Unsupported order side: {order.side}")
        if order.quantity <= 0.0 or order.reference_price <= 0.0:
            raise ValueError("Order quantity and reference_price must be positive")

        # Apply adverse slippage
        if side == "buy":
            fill_price = order.reference_price * (1.0 + self.slippage_rate)
            delta_qty = order.quantity
        else:
            fill_price = order.reference_price * (1.0 - self.slippage_rate)
            delta_qty = -order.quantity

        notional = abs(delta_qty) * fill_price
        fee = notional * self.fee_rate

        cash = self.get_cash()
        old_qty = self.get_position(order.symbol)
        new_qty = old_qty + delta_qty

        if side == "buy":
            cash -= notional + fee
        else:
            cash += notional - fee

        fill = OrderFill(
            client_order_id=order.client_order_id,
            exchange_order_id=f"paper-{order.client_order_id}",
            symbol=order.symbol,
            side=side,
            quantity=float(order.quantity),
            fill_price=float(fill_price),
            fee=float(fee),
            mode="paper",
            status="filled",
            message=order.reason,
        )

        with self._connect() as conn:
            conn.execute(
                "INSERT INTO account_state (key, value) VALUES ('cash', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (cash,),
            )
            conn.execute(
                "INSERT INTO positions (symbol, quantity, avg_entry_price) VALUES (?, ?, ?) "
                "ON CONFLICT(symbol) DO UPDATE SET quantity = excluded.quantity, avg_entry_price = excluded.avg_entry_price",
                (order.symbol, new_qty, fill_price),
            )
            conn.execute(
                "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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

        self.get_equity(order.symbol, fill_price)
        return fill
