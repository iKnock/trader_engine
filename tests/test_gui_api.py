from fastapi.testclient import TestClient

from execution.broker import LIVE_ARM_ENV_VAR
from gui.api import api


client = TestClient(api)


def test_gui_serves_index_and_meta():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "trader_engine" in resp.text

    meta = client.get("/api/meta")
    assert meta.status_code == 200
    data = meta.json()
    assert "breakout" in data["strategies"]
    assert "meta_renko_macd" in data["strategies"]
    assert "safety" in data


def test_gui_backtest_eda_drift_and_agents_on_bundled_csv():
    bt = client.post(
        "/api/backtest",
        json={"source": "csv", "strategies": ["breakout", "renko_macd"], "fee_bps": 5.0},
    )
    assert bt.status_code == 200
    bt_data = bt.json()
    assert "buy_and_hold" in bt_data["kpi_summary"]
    assert "breakout" in bt_data["kpi_summary"]
    assert "breakout" in bt_data["equity_curves"]

    eda = client.post("/api/eda", json={"source": "csv", "timeframe": "15m"})
    assert eda.status_code == 200
    assert eda.json()["summary"]["row_count"] > 0

    drift = client.post("/api/drift", json={"source": "csv"})
    assert drift.status_code == 200
    assert drift.json()["status"] in ("OK", "WARNING", "DRIFT_DETECTED")

    agents = client.post("/api/agents/review", json={"source": "csv", "timeframe": "15m"})
    assert agents.status_code == 200
    assert agents.json()["risk_review"]["verdict"] in ("APPROVE_PAPER", "TUNE_FURTHER", "REJECT")


def test_gui_live_execution_is_blocked_without_arming(monkeypatch):
    monkeypatch.delenv(LIVE_ARM_ENV_VAR, raising=False)
    resp = client.post(
        "/api/execution/run",
        json={
            "source": "csv",
            "mode": "live",
            "strategy": "renko_macd",
            "confirm_live_trading": False,
        },
    )
    assert resp.status_code == 403
    assert "not armed" in resp.json()["detail"].lower()


def test_gui_kill_switch_toggle_roundtrip():
    on_resp = client.post("/api/execution/kill-switch", json={"active": True})
    assert on_resp.status_code == 200
    assert on_resp.json()["kill_switch_active"] is True

    off_resp = client.post("/api/execution/kill-switch", json={"active": False})
    assert off_resp.status_code == 200
    assert off_resp.json()["kill_switch_active"] is False
