import numpy as np
import pytest

from execution.broker import (
    LIVE_ARM_ENV_VAR,
    LIVE_ARM_PHRASE,
    LiveExecutionBlockedError,
    LiveExecutionGuard,
    OrderRequest,
)
from execution.ccxt_broker import CCXTBroker
from execution.paper_broker import PaperBroker
from execution.runner import execute_latest_signal
from risk.risk_manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy


class _MockExchange:
    def __init__(self):
        self.created_orders = []

    def create_order(self, symbol, type, side, amount, params=None):
        self.created_orders.append((symbol, type, side, amount, params))
        return {"id": "ex-123", "average": 20000.0, "filled": amount, "status": "closed", "fee": {"cost": 0.1}}


class _AlwaysBuyStrategy(BaseStrategy):
    name = "always_buy"

    def generate_signals(self, df):
        out = df.copy()
        out["target_position"] = 1
        return out


def test_risk_manager_caps_and_circuit_breakers(tmp_path):
    kill_file = tmp_path / ".kill_switch"
    rm = RiskManager(
        RiskConfig(
            max_order_notional=250.0,
            max_position_pct=0.25,
            risk_per_trade_pct=0.01,
            max_daily_loss_pct=0.03,
            max_drawdown_pct=0.10,
            kill_switch_file=str(kill_file),
        )
    )

    # Normal approval capped at max_order_notional (250)
    dec = rm.evaluate_order("buy", price=20000.0, equity=10000.0, peak_equity=10000.0, atr=100.0)
    assert dec.approved
    assert dec.notional <= 250.0 + 1e-6

    # Drawdown circuit breaker (>= 10%)
    dd_dec = rm.evaluate_order("buy", price=20000.0, equity=8900.0, peak_equity=10000.0)
    assert not dd_dec.approved
    assert "drawdown" in dd_dec.reason.lower()

    # Closing order is still allowed during drawdown
    close_dec = rm.evaluate_order("sell", price=20000.0, equity=8900.0, peak_equity=10000.0, is_closing=True)
    assert close_dec.approved

    # Kill switch blocks everything including closes
    kill_file.write_text("halt")
    ks_dec = rm.evaluate_order("sell", price=20000.0, equity=10000.0, peak_equity=10000.0, is_closing=True)
    assert not ks_dec.approved
    assert "kill switch" in ks_dec.reason.lower()


def test_paper_broker_persists_orders_and_positions(tmp_path):
    db = tmp_path / "paper.db"
    broker = PaperBroker(initial_capital=10000.0, fee_bps=10.0, slippage_bps=0.0, db_path=db)
    fill = broker.place_order(OrderRequest(symbol="BTC/EUR", side="buy", quantity=0.01, reference_price=20000.0))

    assert fill.mode == "paper"
    assert fill.status == "filled"
    assert np.isclose(broker.get_position("BTC/EUR"), 0.01)
    assert np.isclose(broker.get_cash(), 10000.0 - 200.0 - 0.2)
    assert len(broker.list_orders()) == 1


def test_live_execution_guard_blocks_unless_all_gates_pass(monkeypatch, tmp_path):
    monkeypatch.delenv(LIVE_ARM_ENV_VAR, raising=False)
    mock_ex = _MockExchange()
    req = OrderRequest(symbol="BTC/EUR", side="buy", quantity=0.01, reference_price=20000.0)

    # Gate 1: Not armed -> raises LiveExecutionBlockedError
    broker_unarmed = CCXTBroker(
        guard=LiveExecutionGuard(live_armed=False, require_manual_approval=False),
        dry_run=False,
        audit_db_path=tmp_path / "audit1.db",
        exchange_client=mock_ex,
    )
    with pytest.raises(LiveExecutionBlockedError):
        broker_unarmed.place_order(req)
    assert len(mock_ex.created_orders) == 0

    # Gate 2: Armed in code, missing env var -> raises LiveExecutionBlockedError
    broker_no_env = CCXTBroker(
        guard=LiveExecutionGuard(live_armed=True, require_manual_approval=False),
        dry_run=False,
        audit_db_path=tmp_path / "audit2.db",
        exchange_client=mock_ex,
    )
    with pytest.raises(LiveExecutionBlockedError):
        broker_no_env.place_order(req)
    assert len(mock_ex.created_orders) == 0

    # Gate 3: Env var set, but manual approval returns False -> cancelled, zero exchange calls
    monkeypatch.setenv(LIVE_ARM_ENV_VAR, LIVE_ARM_PHRASE)
    broker_declined = CCXTBroker(
        guard=LiveExecutionGuard(
            live_armed=True,
            require_manual_approval=True,
            approval_callback=lambda _: False,
        ),
        dry_run=False,
        audit_db_path=tmp_path / "audit3.db",
        exchange_client=mock_ex,
    )
    cancelled = broker_declined.place_order(req)
    assert cancelled.status == "cancelled"
    assert len(mock_ex.created_orders) == 0

    # Gate 4: All gates satisfied + operator approves -> real order executes
    broker_approved = CCXTBroker(
        guard=LiveExecutionGuard(
            live_armed=True,
            require_manual_approval=True,
            approval_callback=lambda _: True,
        ),
        dry_run=False,
        audit_db_path=tmp_path / "audit4.db",
        exchange_client=mock_ex,
    )
    filled = broker_approved.place_order(req)
    assert filled.mode == "live"
    assert filled.exchange_order_id == "ex-123"
    assert len(mock_ex.created_orders) == 1


def test_runner_executes_paper_order(sample_ohlcv, tmp_path):
    broker = PaperBroker(initial_capital=10000.0, db_path=tmp_path / "runner.db")
    rm = RiskManager(RiskConfig(max_order_notional=200.0))
    fill = execute_latest_signal(sample_ohlcv, _AlwaysBuyStrategy(), broker, rm, "BTC/EUR")
    assert fill is not None
    assert fill.side == "buy"
    assert broker.get_position("BTC/EUR") > 0.0
