import argparse
import json
import logging
from datetime import datetime as dt, timezone as tz
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config.experiment_config import load_experiment_config
import extract_and_load.load_data as ld
import performance_evaluation.performance_kpi as kpi
import strategy.breakout as breakout_strat
import strategy.meta_labeled as meta_strat
import strategy.ml_forecast as ml_forecast_strat
import strategy.renko_macd as renko_macd_strat
import strategy.renko_obv as renko_obv_strat
import strategy.sma_cross_over as sma_strat
import strategy.trading_signal as sgl
import transformer.transform_data as trans_data
import utility.constants as const
import utility.util as util

logger = logging.getLogger(__name__)


def build_strategy_registry(model_path=None, save_model_path=None, walk_forward=True):
    return {
        "breakout": breakout_strat.BreakoutStrategy(),
        "renko_obv": renko_obv_strat.RenkoOBVStrategy(),
        "renko_macd": renko_macd_strat.RenkoMACDStrategy(),
        "sma_crossover": sma_strat.SMACrossoverStrategy(),
        "ml_ridge": ml_forecast_strat.MLForecastStrategy(
            walk_forward=walk_forward,
            model_path=model_path,
            save_model_path=save_model_path,
        ),
        "meta_renko_macd": meta_strat.MetaLabeledStrategy(),
    }


STRATEGY_REGISTRY = build_strategy_registry()


def measure_performance(d_frame, rf=0.025, periods_per_year=None):
    """Return a clean summary dictionary of KPIs for a strategy result DataFrame."""
    return kpi.summarize_performance(d_frame, rf=rf, ret="ret", periods_per_year=periods_per_year)


def draw_charts(results_by_strategy, save_path=None, show=False):
    """Plot cumulative equity curves for all evaluated strategies (including Buy & Hold) on one chart."""
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, res_df in results_by_strategy.items():
        if "ret" in res_df.columns and not res_df.empty:
            cum_curve = (1.0 + res_df["ret"].fillna(0.0)).cumprod()
            linestyle = "--" if name == "buy_and_hold" else "-"
            ax.plot(cum_curve.values, label=name, linestyle=linestyle)
    ax.set_title("Strategy Cumulative Return Comparison vs Buy & Hold")
    ax.set_xlabel("Bars")
    ax.set_ylabel("Cumulative Growth (1.0 = start)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        logger.info("Saved strategy comparison chart to %s", save_path)
    if show:
        plt.show()
    plt.close(fig)
    return fig


def execute_analysis_engine(
    source=None,
    csv_path=None,
    strategies=None,
    fee_bps=0.0,
    slippage_bps=0.0,
    rf=0.025,
    timeframe=None,
    asset_class=None,
    walk_forward=True,
    model_path=None,
    save_model_path=None,
    save_chart=None,
    save_report=None,
    show_chart=False,
):
    """Run the full ingestion -> indicator -> strategy -> BacktestEngine -> KPI comparison pipeline."""
    df = ld.load_data(source=source, csv_path=csv_path)

    now_str = dt.now(tz.utc).strftime("%Y-%m-%d %H:%M:%S")
    df_filtered = ld.filter_df_by_interval(df, const.since, now_str)
    df_filtered = util.convert_df_timezone(df_filtered)

    df_with_indicators = trans_data.cal_indicators(df_filtered)

    registry = build_strategy_registry(
        model_path=model_path,
        save_model_path=save_model_path,
        walk_forward=walk_forward,
    )
    selected = list(registry.keys()) if not strategies or "all" in strategies else strategies
    ppy = util.periods_per_year(timeframe=timeframe, asset_class=asset_class)

    results = {}
    kpi_rows = {}

    # Always compute Buy & Hold benchmark
    bh_df, bh_kpis = kpi.buy_and_hold_benchmark(df_with_indicators, rf=rf, periods_per_year=ppy)
    results["buy_and_hold"] = bh_df
    kpi_rows["buy_and_hold"] = bh_kpis

    for name in selected:
        if name not in registry:
            raise ValueError(f"Unknown strategy '{name}'. Available: {list(registry.keys())}")
        strat = registry[name]
        logger.info("Running strategy: %s", name)
        res_df = strat.run(df_with_indicators, fee_bps=fee_bps, slippage_bps=slippage_bps)
        results[name] = res_df
        kpi_rows[name] = measure_performance(res_df, rf=rf, periods_per_year=ppy)

    renko_merged = renko_macd_strat.merge_dfs(df_with_indicators)
    latest_sig = sgl.latest_signal(renko_merged, "")
    logger.info("Latest Renko+MACD signal: %s", latest_sig)

    kpi_summary = pd.DataFrame.from_dict(kpi_rows, orient="index")

    if save_report:
        report_path = Path(save_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at_utc": dt.now(tz.utc).isoformat(),
            "latest_renko_macd_signal": latest_sig,
            "kpi_summary": kpi_rows,
        }
        report_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        logger.info("Saved KPI JSON report to %s", report_path)

    if save_chart or show_chart:
        draw_charts(results, save_path=save_chart, show=show_chart)

    return {
        "results": results,
        "kpi_summary": kpi_summary,
        "latest_renko_macd_signal": latest_sig,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="trader_engine analysis and backtesting CLI")
    parser.add_argument("--config", default=None, help="Optional YAML experiment config (e.g. configs/btc_eur_15m.yaml)")
    parser.add_argument("--source", choices=["csv", "questdb"], default=None, help="Data source backend")
    parser.add_argument("--csv-path", default=None, help="Optional explicit path to OHLCV CSV file")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help=f"Strategies to run (all or subset of {list(STRATEGY_REGISTRY.keys())})",
    )
    parser.add_argument("--fee-bps", type=float, default=None, help="Transaction fee in basis points per side")
    parser.add_argument("--slippage-bps", type=float, default=None, help="Slippage in basis points per side")
    parser.add_argument("--rf", type=float, default=None, help="Annual risk-free rate for Sharpe/Sortino")
    parser.add_argument("--timeframe", default=None, help="Candle timeframe (e.g. 15m, 1h)")
    parser.add_argument("--asset-class", choices=["crypto", "equity"], default=None)
    parser.add_argument("--no-walk-forward", action="store_true", help="Use single train/test split instead of walk-forward")
    parser.add_argument("--model-path", default=None, help="Load a saved forecaster artifact for ml_ridge")
    parser.add_argument("--save-model", default=None, help="Save the fitted ml_ridge forecaster artifact to this path")
    parser.add_argument("--save-chart", default=None, help="Optional path to save cumulative return chart PNG")
    parser.add_argument("--save-report", default=None, help="Optional path to save KPI summary JSON report")
    parser.add_argument("--show-chart", action="store_true", help="Display chart interactively")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_experiment_config(args.config) if args.config else {}
    data_cfg = cfg.get("data", {})
    bt_cfg = cfg.get("backtest", {})

    output = execute_analysis_engine(
        source=args.source or data_cfg.get("source"),
        csv_path=args.csv_path,
        strategies=args.strategies or bt_cfg.get("strategies", ["all"]),
        fee_bps=args.fee_bps if args.fee_bps is not None else bt_cfg.get("fee_bps", 0.0),
        slippage_bps=args.slippage_bps if args.slippage_bps is not None else bt_cfg.get("slippage_bps", 0.0),
        rf=args.rf if args.rf is not None else bt_cfg.get("rf", 0.025),
        timeframe=args.timeframe or data_cfg.get("timeframe", const.candle_size),
        asset_class=args.asset_class or data_cfg.get("asset_class", const.asset_class),
        walk_forward=False if args.no_walk_forward else bt_cfg.get("walk_forward", True),
        model_path=args.model_path,
        save_model_path=args.save_model,
        save_chart=args.save_chart,
        save_report=args.save_report,
        show_chart=args.show_chart,
    )
    print("\n=== Strategy KPI Summary (vs Buy & Hold) ===")
    print(output["kpi_summary"].to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nLatest Renko+MACD signal: {output['latest_renko_macd_signal']}")