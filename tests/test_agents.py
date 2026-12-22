import json

from agents.tools import TOOL_SCHEMAS, tool_search_past_experiments
from agents.workflow import run_research_review_workflow


def test_tool_schemas_defined():
    names = {t["function"]["name"] for t in TOOL_SCHEMAS}
    assert {"run_sql_eda", "load_kpi_report", "search_past_experiments", "check_feature_drift"} == names


def test_two_agent_research_review_workflow_offline(sample_ohlcv, tmp_path, monkeypatch):
    # Ensure deterministic offline mode (no external LLM call)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    # Seed a past experiment report for TF-IDF retrieval
    past = tmp_path / "past_report.json"
    past.write_text(
        json.dumps({"notes": "renko_macd sharpe drawdown backtest report on BTC/EUR"}),
        encoding="utf-8",
    )

    retrieved = tool_search_past_experiments("renko_macd sharpe drawdown", reports_dir=tmp_path)
    assert len(retrieved) == 1

    kpi_summary = {
        "buy_and_hold": {"sharpe": 0.3, "max_dd": 0.12, "trades": 1},
        "renko_macd": {"sharpe": 1.1, "max_dd": 0.06, "trades": 18},
    }
    out = run_research_review_workflow(
        df=sample_ohlcv,
        kpi_summary=kpi_summary,
        expected_timeframe="15m",
        reports_dir=tmp_path,
    )

    assert out["analyst_brief"]["best_strategy"] == "renko_macd"
    assert out["analyst_brief"]["retrieved_context_count"] == 1
    assert out["risk_review"]["verdict"] in ("APPROVE_PAPER", "TUNE_FURTHER", "REJECT")
    assert "Verdict:" in out["risk_review"]["executive_memo"]
