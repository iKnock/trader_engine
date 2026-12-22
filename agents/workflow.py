import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import requests

from agents.tools import (
    tool_check_feature_drift,
    tool_run_sql_eda,
    tool_search_past_experiments,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalystBrief:
    best_strategy: str
    best_sharpe: float
    buy_and_hold_sharpe: float
    data_quality_issues: int
    missing_candle_gaps: int
    retrieved_context_count: int
    summary: str


@dataclass(frozen=True)
class RiskReviewMemo:
    verdict: str  # "APPROVE_PAPER" | "TUNE_FURTHER" | "REJECT"
    drift_status: str
    max_drawdown: float
    reasons: List[str]
    recommendations: List[str]
    executive_memo: str


class DataAnalystAgent:
    """Agent 1: Runs SQL EDA, evaluates KPIs vs Buy & Hold, and retrieves prior experiment context."""

    def analyze(
        self,
        df: pd.DataFrame,
        kpi_summary: Dict[str, Dict[str, Any]],
        expected_timeframe: str = "15m",
        reports_dir: Union[str, Path] = "artifacts",
    ) -> Dict[str, Any]:
        eda = tool_run_sql_eda(df, expected_timeframe=expected_timeframe)
        dq = eda.get("data_quality", {})
        issues = (
            dq.get("high_below_low", 0)
            + dq.get("non_positive_prices", 0)
            + dq.get("negative_volume", 0)
        )
        gaps = dq.get("missing_candle_gaps", 0)

        bh_sharpe = float(kpi_summary.get("buy_and_hold", {}).get("sharpe", 0.0))
        candidates = {k: v for k, v in kpi_summary.items() if k != "buy_and_hold"}
        if candidates:
            best_name = max(candidates.keys(), key=lambda k: float(candidates[k].get("sharpe", -999.0)))
            best_sharpe = float(candidates[best_name].get("sharpe", 0.0))
        else:
            best_name = "none"
            best_sharpe = 0.0

        retrieved = tool_search_past_experiments(
            query=f"{best_name} sharpe drawdown backtest report",
            reports_dir=reports_dir,
            top_k=3,
        )

        brief = AnalystBrief(
            best_strategy=best_name,
            best_sharpe=best_sharpe,
            buy_and_hold_sharpe=bh_sharpe,
            data_quality_issues=int(issues),
            missing_candle_gaps=int(gaps),
            retrieved_context_count=len(retrieved),
            summary=(
                f"Best strategy is '{best_name}' (Sharpe={best_sharpe:.3f} vs Buy&Hold={bh_sharpe:.3f}). "
                f"SQL audit found {issues} OHLC anomalies and {gaps} missing candle gaps."
            ),
        )
        return {"brief": brief, "eda": eda, "retrieved_experiments": retrieved}


class RiskReviewerAgent:
    """Agent 2: Reviews AnalystBrief + PSI feature drift and produces a stakeholder decision memo."""

    def __init__(self, max_allowed_dd: float = 0.15, min_sharpe_for_paper: float = 0.5):
        self.max_allowed_dd = max_allowed_dd
        self.min_sharpe_for_paper = min_sharpe_for_paper

    def _optional_llm_polish(self, structured_context: Dict[str, Any], fallback_memo: str) -> str:
        """Optionally enhance the memo via an OpenAI-compatible LLM if LLM_API_KEY is configured."""
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            return fallback_memo

        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.2,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a quantitative risk reviewer. Write a concise 4-bullet executive memo strictly grounded in the provided JSON metrics.",
                        },
                        {"role": "user", "content": json.dumps(structured_context)},
                    ],
                },
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            logger.warning("LLM polish unavailable (%s); using deterministic memo", exc)
            return fallback_memo

    def review(
        self,
        df: pd.DataFrame,
        analyst_output: Dict[str, Any],
        kpi_summary: Dict[str, Dict[str, Any]],
    ) -> RiskReviewMemo:
        brief: AnalystBrief = analyst_output["brief"]
        drift = tool_check_feature_drift(df)
        best_metrics = kpi_summary.get(brief.best_strategy, {})
        max_dd = float(best_metrics.get("max_dd", 0.0))
        trades = int(best_metrics.get("trades", 0))

        reasons: List[str] = []
        recommendations: List[str] = []

        if brief.data_quality_issues > 0:
            reasons.append(f"Data quality anomalies detected ({brief.data_quality_issues}).")
            recommendations.append("Clean invalid OHLCV rows before training or paper trading.")
        if max_dd > self.max_allowed_dd:
            reasons.append(f"Max drawdown ({max_dd:.2%}) exceeds threshold ({self.max_allowed_dd:.2%}).")
            recommendations.append("Tighten ATR stop-loss or reduce RiskConfig.max_position_pct.")
        if drift.get("status") == "DRIFT_DETECTED":
            reasons.append(f"Significant feature drift detected (max PSI={drift.get('max_psi', 0.0):.3f}).")
            recommendations.append("Retrain walk-forward models on more recent market regime data.")
        if trades < 5:
            reasons.append(f"Low trade sample size ({trades} trades); KPIs may not be statistically reliable.")
            recommendations.append("Backtest on a longer history or lower the meta-labeling probability threshold.")

        if brief.data_quality_issues > 0 or max_dd > self.max_allowed_dd * 1.5:
            verdict = "REJECT"
        elif (
            brief.best_sharpe >= self.min_sharpe_for_paper
            and max_dd <= self.max_allowed_dd
            and drift.get("status") != "DRIFT_DETECTED"
            and trades >= 5
        ):
            verdict = "APPROVE_PAPER"
            recommendations.append("Promote best strategy to PaperBroker for forward validation before live arming.")
        else:
            verdict = "TUNE_FURTHER"
            if not recommendations:
                recommendations.append("Run walk-forward hyperparameter & threshold tuning across multiple pairs.")

        fallback_memo = (
            f"Verdict: {verdict}\n"
            f"- Summary: {brief.summary}\n"
            f"- Risk & Drift: max_dd={max_dd:.2%}, trades={trades}, drift={drift.get('status')}\n"
            f"- Findings: {'; '.join(reasons) if reasons else 'All baseline risk checks passed.'}\n"
            f"- Next Action: {'; '.join(recommendations)}"
        )

        memo_text = self._optional_llm_polish(
            {"brief": asdict(brief), "drift": drift, "verdict": verdict, "reasons": reasons},
            fallback_memo,
        )

        return RiskReviewMemo(
            verdict=verdict,
            drift_status=str(drift.get("status", "UNKNOWN")),
            max_drawdown=max_dd,
            reasons=reasons,
            recommendations=recommendations,
            executive_memo=memo_text,
        )


def run_research_review_workflow(
    df: pd.DataFrame,
    kpi_summary: Dict[str, Dict[str, Any]],
    expected_timeframe: str = "15m",
    reports_dir: Union[str, Path] = "artifacts",
) -> Dict[str, Any]:
    """Execute the 2-agent Analyst -> Risk Reviewer workflow and return structured findings + memo."""
    analyst = DataAnalystAgent()
    reviewer = RiskReviewerAgent()

    analyst_out = analyst.analyze(
        df=df,
        kpi_summary=kpi_summary,
        expected_timeframe=expected_timeframe,
        reports_dir=reports_dir,
    )
    review_memo = reviewer.review(df=df, analyst_output=analyst_out, kpi_summary=kpi_summary)
    return {
        "analyst_brief": asdict(analyst_out["brief"]),
        "risk_review": asdict(review_memo),
        "retrieved_experiments": analyst_out["retrieved_experiments"],
    }
