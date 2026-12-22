import json
from pathlib import Path
from typing import Any, Dict, List, Union

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from extract_and_load.eda_sql import run_sql_eda
from ml_engine.features import build_stationary_features
from utility.monitoring import check_feature_drift

# OpenAI / Gemini compatible JSON tool definitions for LLM tool-calling
TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_sql_eda",
            "description": "Audit OHLCV candle data quality, missing gaps, return outliers, and hourly volume/volatility via SQL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expected_timeframe": {"type": "string", "default": "15m"},
                    "outlier_ret_threshold": {"type": "number", "default": 0.05},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_kpi_report",
            "description": "Load a JSON KPI backtest report comparing strategies against Buy & Hold.",
            "parameters": {
                "type": "object",
                "properties": {"report_path": {"type": "string"}},
                "required": ["report_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_past_experiments",
            "description": "Retrieve the most relevant historical experiment reports from disk using TF-IDF retrieval.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "reports_dir": {"type": "string", "default": "artifacts"},
                    "top_k": {"type": "integer", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_feature_drift",
            "description": "Check PSI distribution drift between the training half and recent half of stationary features.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def tool_run_sql_eda(df: pd.DataFrame, expected_timeframe: str = "15m", outlier_ret_threshold: float = 0.05) -> Dict[str, Any]:
    return run_sql_eda(df, expected_timeframe=expected_timeframe, outlier_ret_threshold=outlier_ret_threshold)


def tool_load_kpi_report(report_path: Union[str, Path]) -> Dict[str, Any]:
    p = Path(report_path)
    if not p.exists():
        return {"error": f"Report not found: {p}"}
    return json.loads(p.read_text(encoding="utf-8"))


def tool_search_past_experiments(
    query: str,
    reports_dir: Union[str, Path] = "artifacts",
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Lightweight TF-IDF retrieval (RAG) over JSON/Markdown experiment reports."""
    base = Path(reports_dir)
    if not base.exists():
        return []

    files = sorted([p for p in base.rglob("*") if p.is_file() and p.suffix in (".json", ".md")])
    if not files:
        return []

    docs = [p.read_text(encoding="utf-8", errors="ignore") for p in files]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform(docs + [query])
    except ValueError:
        return []

    sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked_idx = sims.argsort()[::-1][: max(1, int(top_k))]
    results = []
    for idx in ranked_idx:
        if sims[idx] > 0.0:
            results.append(
                {
                    "path": str(files[idx]),
                    "score": round(float(sims[idx]), 4),
                    "snippet": docs[idx][:400],
                }
            )
    return results


def tool_check_feature_drift(df: pd.DataFrame, split_ratio: float = 0.7) -> Dict[str, Any]:
    feats = build_stationary_features(df).dropna()
    if len(feats) < 20:
        return {"status": "INSUFFICIENT_DATA", "max_psi": 0.0, "drifted_features": []}
    split = int(len(feats) * split_ratio)
    return check_feature_drift(feats.iloc[:split], feats.iloc[split:])
