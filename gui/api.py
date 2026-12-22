import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents.workflow import run_research_review_workflow
import app as analysis_app
from execution.broker import (
    LIVE_ARM_ENV_VAR,
    LIVE_ARM_PHRASE,
    LiveExecutionBlockedError,
    LiveExecutionGuard,
)
from execution.ccxt_broker import CCXTBroker
from execution.paper_broker import PaperBroker
from execution.runner import RUNNER_STRATEGIES, execute_latest_signal
from extract_and_load.eda_sql import run_sql_eda
import extract_and_load.load_data as ld
from ml_engine.features import build_stationary_features
from ml_engine.registry import ModelRegistry, compute_dataset_hash
from ml_engine.tuning import tune_meta_labeling_walk_forward
from risk.risk_manager import RiskConfig, RiskManager
import utility.constants as const
from utility.monitoring import check_feature_drift
import utility.util as util

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
KILL_SWITCH_PATH = Path(".kill_switch")
DEFAULT_PAPER_DB = Path("artifacts/paper_trading.db")

api = FastAPI(
    title="trader_engine Workstation API",
    version="1.0.0",
    description="Unified REST API for backtesting, SQL EDA, ML tuning, MLOps registry/drift, multi-agent review, and risk-gated execution.",
)

if STATIC_DIR.exists():
    api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _clean_float(val: Any) -> Any:
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 6)
    if isinstance(val, dict):
        return {k: _clean_float(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_float(v) for v in val]
    return val


def _list_available_csvs() -> List[Dict[str, str]]:
    if not const.RAW_DATA_DIR.exists():
        return []
    files = sorted(const.RAW_DATA_DIR.rglob("*.csv"))
    return [
        {
            "name": p.name,
            "path": str(p),
            "exchange": p.parent.name,
        }
        for p in files
    ]


class BacktestRequest(BaseModel):
    source: str = Field(default="csv")
    csv_path: Optional[str] = None
    strategies: List[str] = Field(default_factory=lambda: ["all"])
    fee_bps: float = Field(default=5.0, ge=0.0)
    slippage_bps: float = Field(default=2.0, ge=0.0)
    rf: float = Field(default=0.025)
    timeframe: str = Field(default="15m")
    asset_class: str = Field(default="crypto")
    walk_forward: bool = Field(default=True)


class EDARequest(BaseModel):
    source: str = Field(default="csv")
    csv_path: Optional[str] = None
    timeframe: str = Field(default="15m")
    outlier_threshold: float = Field(default=0.05, gt=0.0)


class TuningRequest(BaseModel):
    source: str = Field(default="csv")
    csv_path: Optional[str] = None
    primary_strategy: str = Field(default="renko_macd")
    model_types: List[str] = Field(default_factory=lambda: ["logreg", "gboost"])
    thresholds: List[float] = Field(default_factory=lambda: [0.45, 0.50, 0.55, 0.60])
    train_ratio: float = Field(default=0.6, gt=0.2, lt=0.9)
    step_size: int = Field(default=48, ge=5)
    fee_bps: float = Field(default=5.0, ge=0.0)
    slippage_bps: float = Field(default=2.0, ge=0.0)
    register_best: bool = Field(default=False)


class DriftRequest(BaseModel):
    source: str = Field(default="csv")
    csv_path: Optional[str] = None
    split_ratio: float = Field(default=0.7, gt=0.2, lt=0.9)


class AgentReviewRequest(BaseModel):
    source: str = Field(default="csv")
    csv_path: Optional[str] = None
    timeframe: str = Field(default="15m")
    fee_bps: float = Field(default=5.0, ge=0.0)
    slippage_bps: float = Field(default=2.0, ge=0.0)


class ExecutionRequest(BaseModel):
    source: str = Field(default="csv")
    csv_path: Optional[str] = None
    symbol: str = Field(default="BTC/EUR")
    exchange: str = Field(default="binance")
    strategy: str = Field(default="renko_macd")
    mode: str = Field(default="paper")  # "paper" | "dry-run" | "live"
    max_order_notional: float = Field(default=250.0, gt=0.0)
    max_position_pct: float = Field(default=0.25, gt=0.0, le=1.0)
    confirm_live_trading: bool = Field(default=False)
    approval_phrase: str = Field(default="")


class KillSwitchRequest(BaseModel):
    active: bool


@api.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="GUI index.html not found")
    return FileResponse(index_file)


@api.get("/api/meta")
def get_meta():
    """Return available strategies, raw CSV datasets, and live-arming safety status."""
    rm = RiskManager(RiskConfig(kill_switch_file=str(KILL_SWITCH_PATH)))
    return {
        "strategies": list(analysis_app.STRATEGY_REGISTRY.keys()),
        "runner_strategies": list(RUNNER_STRATEGIES.keys()),
        "csv_files": _list_available_csvs(),
        "default_symbol": const.symbol,
        "default_timeframe": const.candle_size,
        "safety": {
            "kill_switch_active": rm.is_kill_switch_active(),
            "live_env_armed": os.getenv(LIVE_ARM_ENV_VAR, "").strip() == LIVE_ARM_PHRASE,
            "exchange_keys_configured": bool(
                os.getenv("EXCHANGE_API_KEY", "").strip() and os.getenv("EXCHANGE_API_SECRET", "").strip()
            ),
            "required_env_var": LIVE_ARM_ENV_VAR,
            "required_phrase": "EXECUTE",
        },
    }


@api.post("/api/backtest")
def run_backtest_endpoint(req: BacktestRequest):
    try:
        output = analysis_app.execute_analysis_engine(
            source=req.source,
            csv_path=req.csv_path,
            strategies=req.strategies,
            fee_bps=req.fee_bps,
            slippage_bps=req.slippage_bps,
            rf=req.rf,
            timeframe=req.timeframe,
            asset_class=req.asset_class,
            walk_forward=req.walk_forward,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Build downsampled equity curves (max ~300 points per series) for fast rendering
    curves: Dict[str, List[float]] = {}
    labels: List[str] = []
    for name, res_df in output["results"].items():
        if "ret" in res_df.columns and not res_df.empty:
            cum = (1.0 + res_df["ret"].fillna(0.0)).cumprod()
            step = max(1, len(cum) // 300)
            sampled = cum.iloc[::step]
            curves[name] = [round(float(v), 5) for v in sampled.values]
            if not labels:
                labels = [str(idx)[:16] for idx in sampled.index]

    kpi_dict = output["kpi_summary"].to_dict(orient="index")
    return _clean_float(
        {
            "latest_renko_macd_signal": output["latest_renko_macd_signal"],
            "kpi_summary": kpi_dict,
            "equity_curves": curves,
            "labels": labels,
        }
    )


@api.post("/api/eda")
def run_eda_endpoint(req: EDARequest):
    try:
        df = ld.load_data(source=req.source, csv_path=req.csv_path)
        report = run_sql_eda(
            df,
            expected_timeframe=req.timeframe,
            outlier_ret_threshold=req.outlier_threshold,
        )
        return _clean_float(report)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api.post("/api/tune")
def run_tuning_endpoint(req: TuningRequest):
    try:
        df = ld.load_data(source=req.source, csv_path=req.csv_path)
        df = util.convert_df_timezone(df)
        primary_cls = RUNNER_STRATEGIES.get(req.primary_strategy)
        if primary_cls is None:
            raise ValueError(f"Unknown primary strategy: {req.primary_strategy}")

        res = tune_meta_labeling_walk_forward(
            df,
            primary_strategy=primary_cls(),
            model_types=req.model_types,
            thresholds=req.thresholds,
            train_ratio=req.train_ratio,
            step_size=req.step_size,
            fee_bps=req.fee_bps,
            slippage_bps=req.slippage_bps,
            save_report_path="artifacts/tuning_report.json",
        )

        registered_entry = None
        if req.register_best and res.get("best_model") is not None:
            reg = ModelRegistry()
            best = res["best_config"]
            registered_entry = reg.register(
                model_name=f"meta_{req.primary_strategy}",
                model=res["best_model"],
                hyperparams={
                    "model_type": best["model_type"],
                    "prob_threshold": best["prob_threshold"],
                },
                metrics={
                    "sharpe": best["sharpe"],
                    "f1": best["f1"],
                    "roc_auc": best["roc_auc"],
                    "max_dd": best["max_dd"],
                },
                dataset_hash=compute_dataset_hash(df),
                notes="Registered via GUI walk-forward tuner",
            )

        return _clean_float(
            {
                "primary_strategy": res["primary_strategy"],
                "best_config": res["best_config"],
                "leaderboard": res["leaderboard"],
                "registered_entry": registered_entry,
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api.get("/api/registry")
def get_registry_endpoint():
    reg = ModelRegistry()
    return {"versions": reg.list_versions()}


@api.post("/api/drift")
def run_drift_endpoint(req: DriftRequest):
    try:
        df = ld.load_data(source=req.source, csv_path=req.csv_path)
        feats = build_stationary_features(df).dropna()
        if len(feats) < 20:
            raise ValueError("Insufficient feature rows to compute PSI drift")
        split = int(len(feats) * req.split_ratio)
        report = check_feature_drift(feats.iloc[:split], feats.iloc[split:])
        return _clean_float(report)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api.post("/api/agents/review")
def run_agents_review_endpoint(req: AgentReviewRequest):
    try:
        df = ld.load_data(source=req.source, csv_path=req.csv_path)
        bt_out = analysis_app.execute_analysis_engine(
            source=req.source,
            csv_path=req.csv_path,
            strategies=["all"],
            fee_bps=req.fee_bps,
            slippage_bps=req.slippage_bps,
            timeframe=req.timeframe,
        )
        kpi_dict = bt_out["kpi_summary"].to_dict(orient="index")
        review = run_research_review_workflow(
            df=df,
            kpi_summary=kpi_dict,
            expected_timeframe=req.timeframe,
            reports_dir="artifacts",
        )
        return _clean_float(review)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api.get("/api/execution/state")
def get_execution_state(symbol: str = "BTC/EUR"):
    broker = PaperBroker(db_path=DEFAULT_PAPER_DB)
    rm = RiskManager(RiskConfig(kill_switch_file=str(KILL_SWITCH_PATH)))
    orders = broker.list_orders()
    return _clean_float(
        {
            "symbol": symbol,
            "paper_cash": broker.get_cash(),
            "paper_position": broker.get_position(symbol),
            "paper_peak_equity": broker.get_peak_equity(),
            "orders": [o.__dict__ for o in orders[-50:][::-1]],
            "kill_switch_active": rm.is_kill_switch_active(),
            "live_env_armed": os.getenv(LIVE_ARM_ENV_VAR, "").strip() == LIVE_ARM_PHRASE,
        }
    )


@api.post("/api/execution/kill-switch")
def toggle_kill_switch(req: KillSwitchRequest):
    if req.active:
        KILL_SWITCH_PATH.write_text("HALTED_VIA_GUI\n", encoding="utf-8")
    elif KILL_SWITCH_PATH.exists():
        KILL_SWITCH_PATH.unlink()
    rm = RiskManager(RiskConfig(kill_switch_file=str(KILL_SWITCH_PATH)))
    return {"kill_switch_active": rm.is_kill_switch_active()}


@api.post("/api/execution/run")
def run_execution_endpoint(req: ExecutionRequest):
    rm = RiskManager(
        RiskConfig(
            max_order_notional=req.max_order_notional,
            max_position_pct=req.max_position_pct,
            kill_switch_file=str(KILL_SWITCH_PATH),
        )
    )
    if req.strategy not in RUNNER_STRATEGIES:
        raise HTTPException(status_code=400, detail=f"Unknown strategy: {req.strategy}")

    mode = req.mode.lower()
    if mode == "paper":
        broker = PaperBroker(db_path=DEFAULT_PAPER_DB)
    elif mode == "dry-run":
        broker = CCXTBroker(exchange_id=req.exchange, dry_run=True)
    elif mode == "live":
        guard = LiveExecutionGuard(
            live_armed=req.confirm_live_trading,
            require_manual_approval=True,
            approval_callback=lambda _: req.approval_phrase.strip() == "EXECUTE",
            risk_manager=rm,
        )
        try:
            guard.assert_armed()
        except LiveExecutionBlockedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        broker = CCXTBroker(exchange_id=req.exchange, guard=guard, dry_run=False)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {req.mode}")

    try:
        df = ld.load_data(source=req.source, csv_path=req.csv_path)
        df = util.convert_df_timezone(df)
        strat = RUNNER_STRATEGIES[req.strategy]()
        fill = execute_latest_signal(df, strat, broker, rm, req.symbol)
        return _clean_float(
            {
                "executed": fill is not None,
                "fill": fill.__dict__ if fill else None,
                "message": "Order processed" if fill else "No position change needed or blocked by RiskManager",
            }
        )
    except LiveExecutionBlockedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
