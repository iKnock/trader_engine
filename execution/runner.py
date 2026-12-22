import argparse
import logging
from typing import Optional

import pandas as pd

import extract_and_load.load_data as ld
import transformer.transform_data as trans_data
import utility.constants as const
import utility.util as util
from config.experiment_config import load_experiment_config
from execution.broker import ExecutionBroker, LiveExecutionGuard, OrderFill, OrderRequest
from execution.ccxt_broker import CCXTBroker
from execution.paper_broker import PaperBroker
from risk.risk_manager import RiskConfig, RiskManager
from strategy.base import BaseStrategy
import strategy.breakout as breakout_strat
import strategy.meta_labeled as meta_strat
import strategy.ml_forecast as ml_forecast_strat
import strategy.renko_macd as renko_macd_strat
import strategy.renko_obv as renko_obv_strat
import strategy.sma_cross_over as sma_strat
from utility.alerts import AlertNotifier

logger = logging.getLogger(__name__)

RUNNER_STRATEGIES = {
    "breakout": breakout_strat.BreakoutStrategy,
    "renko_obv": renko_obv_strat.RenkoOBVStrategy,
    "renko_macd": renko_macd_strat.RenkoMACDStrategy,
    "sma_crossover": sma_strat.SMACrossoverStrategy,
    "ml_ridge": ml_forecast_strat.MLForecastStrategy,
    "meta_renko_macd": meta_strat.MetaLabeledStrategy,
}


def execute_latest_signal(
    df: pd.DataFrame,
    strategy: BaseStrategy,
    broker: ExecutionBroker,
    risk_manager: RiskManager,
    symbol: str,
    notifier: Optional[AlertNotifier] = None,
) -> Optional[OrderFill]:
    """Evaluate the latest bar signal, enforce RiskManager guardrails, and place an order if needed."""
    df_ind = trans_data.cal_indicators(df)
    sig_df = strategy.generate_signals(df_ind)
    if sig_df.empty:
        logger.warning("No bars available for signal evaluation")
        return None

    latest = sig_df.iloc[-1]
    target_dir = int(latest["target_position"])
    mark_price = float(latest["CLOSE"])
    atr_val = float(latest["ATR"]) if "ATR" in latest and pd.notna(latest["ATR"]) else None

    current_qty = broker.get_position(symbol)
    current_dir = 1 if current_qty > 1e-12 else (-1 if current_qty < -1e-12 else 0)

    if target_dir == current_dir:
        logger.info("No position change needed for %s (target_dir=%d)", symbol, target_dir)
        return None

    equity = broker.get_equity(symbol, mark_price)
    peak_equity = broker.get_peak_equity() if hasattr(broker, "get_peak_equity") else equity

    # Determine order side and quantity
    if target_dir == 0:
        # Closing existing position
        side = "sell" if current_qty > 0 else "buy"
        decision = risk_manager.evaluate_order(
            side=side,
            price=mark_price,
            equity=equity,
            peak_equity=peak_equity,
            atr=atr_val,
            is_closing=True,
        )
        if not decision.approved:
            logger.warning("Closing order rejected by RiskManager: %s", decision.reason)
            if notifier:
                notifier.notify(f"Order blocked for {symbol}: {decision.reason}")
            return None
        order_qty = abs(current_qty)
    else:
        side = "buy" if target_dir > 0 else "sell"
        decision = risk_manager.evaluate_order(
            side=side,
            price=mark_price,
            equity=equity,
            peak_equity=peak_equity,
            atr=atr_val,
            is_closing=False,
        )
        if not decision.approved:
            logger.warning("Entry order rejected by RiskManager: %s", decision.reason)
            if notifier:
                notifier.notify(f"Order blocked for {symbol}: {decision.reason}")
            return None
        order_qty = decision.quantity + (abs(current_qty) if current_dir != 0 else 0.0)

    req = OrderRequest(
        symbol=symbol,
        side=side,
        quantity=order_qty,
        reference_price=mark_price,
        reason=f"strategy={strategy.name} target={target_dir} prev={current_dir}",
    )
    fill = broker.place_order(req)
    if notifier:
        notifier.notify(
            f"[{fill.mode.upper()}] {fill.status.upper()} {fill.side.upper()} "
            f"{fill.quantity:.6f} {fill.symbol} @ {fill.fill_price:.2f} (fee={fill.fee:.4f})"
        )
    return fill


def build_broker(
    mode: str,
    exchange: str,
    initial_capital: float,
    fee_bps: float,
    slippage_bps: float,
    db_path: str,
    confirm_live_trading: bool,
    auto_approve: bool,
    sandbox: bool,
    risk_manager: RiskManager,
) -> ExecutionBroker:
    mode_norm = mode.lower()
    if mode_norm == "paper":
        return PaperBroker(
            initial_capital=initial_capital,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            db_path=db_path,
        )
    if mode_norm == "dry-run":
        return CCXTBroker(exchange_id=exchange, dry_run=True, sandbox=sandbox)
    if mode_norm == "live":
        guard = LiveExecutionGuard(
            live_armed=confirm_live_trading,
            require_manual_approval=not auto_approve,
            risk_manager=risk_manager,
        )
        # Fail fast before fetching data if live arming gates are not satisfied
        guard.assert_armed()
        return CCXTBroker(exchange_id=exchange, guard=guard, dry_run=False, sandbox=sandbox)
    raise ValueError(f"Unsupported execution mode '{mode}'. Choose paper, dry-run, or live.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Controllable paper/dry-run/live execution runner (defaults safely to PAPER mode)"
    )
    parser.add_argument("--config", default=None, help="Optional YAML experiment config path")
    parser.add_argument("--source", choices=["csv", "questdb"], default="csv")
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--symbol", default=const.symbol)
    parser.add_argument("--exchange", default=const.exchange)
    parser.add_argument("--strategy", choices=list(RUNNER_STRATEGIES.keys()), default="renko_macd")
    parser.add_argument(
        "--mode",
        choices=["paper", "dry-run", "live"],
        default="paper",
        help="Execution mode: paper (default), dry-run (log only), or live (real money, requires arming)",
    )
    parser.add_argument(
        "--confirm-live-trading",
        action="store_true",
        help="Required explicit CLI flag alongside TRADER_ALLOW_LIVE_ORDERS=YES_I_UNDERSTAND_REAL_MONEY for live mode",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip interactive per-order 'EXECUTE' confirmation prompt in live mode (use with caution)",
    )
    parser.add_argument("--sandbox", action="store_true", help="Use exchange testnet/sandbox mode if supported")
    parser.add_argument("--max-order-notional", type=float, default=250.0)
    parser.add_argument("--db-path", default="artifacts/paper_trading.db")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()

    cfg = load_experiment_config(args.config) if args.config else {}
    risk_cfg_dict = cfg.get("risk", {})
    exec_cfg_dict = cfg.get("execution", {})

    risk_cfg = RiskConfig(
        max_order_notional=args.max_order_notional or risk_cfg_dict.get("max_order_notional", 250.0),
        max_position_pct=risk_cfg_dict.get("max_position_pct", 0.25),
        risk_per_trade_pct=risk_cfg_dict.get("risk_per_trade_pct", 0.01),
        max_daily_loss_pct=risk_cfg_dict.get("max_daily_loss_pct", 0.03),
        max_drawdown_pct=risk_cfg_dict.get("max_drawdown_pct", 0.10),
    )
    risk_mgr = RiskManager(risk_cfg)
    broker = build_broker(
        mode=args.mode,
        exchange=args.exchange,
        initial_capital=exec_cfg_dict.get("initial_capital", 10_000.0),
        fee_bps=cfg.get("backtest", {}).get("fee_bps", 5.0),
        slippage_bps=cfg.get("backtest", {}).get("slippage_bps", 2.0),
        db_path=args.db_path,
        confirm_live_trading=args.confirm_live_trading,
        auto_approve=args.auto_approve,
        sandbox=args.sandbox,
        risk_manager=risk_mgr,
    )

    df = ld.load_data(source=args.source, csv_path=args.csv_path)
    df = util.convert_df_timezone(df)
    strat = RUNNER_STRATEGIES[args.strategy]()
    fill = execute_latest_signal(df, strat, broker, risk_mgr, args.symbol, notifier=AlertNotifier())
    print(fill if fill else "No trade executed on latest bar.")
