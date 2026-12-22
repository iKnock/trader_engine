# trader_engine

[![CI](https://github.com/iKnock/trader_engine/actions/workflows/ci.yml/badge.svg?branch=fix/modernize)](https://github.com/iKnock/trader_engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A modular quantitative research, backtesting, MLOps, and safety-gated execution framework for cryptocurrency and equity markets.

`trader_engine` decouples **data ingestion & SQL auditing**, **causal feature engineering**, **pure signal-emitting strategies**, a **centralized backtest engine**, **purged walk-forward ML & meta-labeling**, **MLOps versioning & drift monitoring**, a **2-agent research/risk analyst**, and **paper/live execution**—all accessible from both CLI and a built-in **FastAPI Web Workstation GUI**.

---

## Architecture

```text
┌──────────────────────────────┐     ┌──────────────────────────────┐
│  Data Sources & SQL Audit    │     │  Config & Experiment Specs   │
│  • CCXT (Binance, etc.)      │◀───▶│  • configs/*.yaml            │
│  • Yahoo Finance (yfinance)  │     │  • utility/constants.py      │
│  • QuestDB + Local CSV       │     └──────────────────────────────┘
│  • SQL EDA (eda_sql.py)      │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Causal Feature Layer        │
│  • MACD, ATR, BB, ADX, RSI   │
│  • Native Renko + OLS Slope  │
│  • Stationary ML Features    │
└──────────────┬───────────────┘
               │
       ┌───────┴─────────────────────────────────┐
       ▼                                         ▼
┌─────────────────────────────┐   ┌─────────────────────────────────┐
│ Pure Signal Strategies      │   │ ML Engine & MLOps               │
│ (emit target_position only) │   │ • Purged Walk-Forward Validation│
│ • Breakout                  │   │ • Hyperparameter & Threshold    │
│ • Renko + MACD / Renko + OBV│   │   Tuning (ml_engine/tuning.py)  │
│ • SMA Crossover + Stoch     │   │ • JSON Model Registry           │
│ • ML Ridge / Meta-Labeling  │   │ • PSI Feature Drift Monitor     │
└──────────────┬──────────────┘   └────────────────┬────────────────┘
               ▼                                   │
┌─────────────────────────────┐                    │
│ Centralized BacktestEngine  │◀───────────────────┘
│ • Positions & Turnover      │
│ • Intrabar ATR Stop-Loss    │
│ • Fees & Slippage (bps)     │
│ • KPIs vs Buy & Hold        │
└──────────────┬──────────────┘
               │
       ┌───────┴─────────────────────────────────┐
       ▼                                         ▼
┌─────────────────────────────┐   ┌─────────────────────────────────┐
│ 2-Agent Research & Risk     │   │ Risk-Gated Execution            │
│ • DataAnalystAgent (SQL+RAG)│   │ • RiskManager (ATR sizing, DD,  │
│ • RiskReviewerAgent (PSI)   │   │   daily loss, kill switch)      │
│ • Verdict + Executive Memo  │   │ • PaperBroker (SQLite, default) │
└─────────────────────────────┘   │ • CCXTBroker (Multi-Gate Live)  │
                                  └─────────────────────────────────┘
                                                   ▲
                                  ┌────────────────┴────────────────┐
                                  │ FastAPI Web Workstation (gui/)  │
                                  └─────────────────────────────────┘
```

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| [`app.py`](app.py) | CLI entry point for backtesting all strategies against Buy & Hold with YAML config & JSON/PNG export. |
| [`backtest/engine.py`](backtest/engine.py) | Centralized `BacktestEngine` handling positions, ATR stop-losses, fees, slippage, turnover, and returns. |
| [`strategy/`](strategy/) | Pure signal-emitting strategies (`breakout`, `renko_macd`, `renko_obv`, `sma_cross_over`, `ml_forecast`, `meta_labeled`, `portfolio_rebalancing`). |
| [`transformer/`](transformer/) | Technical indicators (`indicators.py`) and pandas-2/3-native Renko bricks + OLS slopes (`renko.py`). |
| [`extract_and_load/`](extract_and_load/) | CCXT & Yahoo Finance extractors, QuestDB + CSV loader (`load_data.py`), SQL EDA (`eda_sql.py`), and sample Binance CSVs. |
| [`ml_engine/`](ml_engine/) | Stationary features (`features.py`), walk-forward validation (`walk_forward.py`), meta-labeling (`meta_labeling.py`), hyperparameter & threshold tuning (`tuning.py`), JSON model registry (`registry.py`), plus Prophet/LSTM scripts. |
| [`performance_evaluation/`](performance_evaluation/) | Annualized KPIs (`CAGR`, `volatility`, `sharpe`, `sortino`, `max_dd`), trade stats (`win_rate`, `profit_factor`, `exposure_pct`), and Buy & Hold benchmark. |
| [`risk/risk_manager.py`](risk/risk_manager.py) | ATR position sizing, notional/position caps, daily loss & max drawdown circuit breakers, and emergency kill switch. |
| [`execution/`](execution/) | `PaperBroker` (SQLite-persisted), multi-gate protected `CCXTBroker`, `LiveExecutionGuard`, and `runner.py`. |
| [`agents/`](agents/) | Optional 2-agent research & risk workflow (`DataAnalystAgent` → `RiskReviewerAgent`) with tool calling and TF-IDF report retrieval. |
| [`gui/`](gui/) | FastAPI REST API (`gui/api.py`), CLI launcher (`gui/server.py`), and responsive web workstation UI (`gui/static/`). |
| [`utility/`](utility/) | Configuration (`constants.py`), time/CSV/QuestDB helpers (`util.py`), PSI drift monitor (`monitoring.py`), and webhook alerts (`alerts.py`). |
| [`configs/`](configs/) | YAML experiment configurations (e.g., `configs/btc_eur_15m.yaml`). |
| [`docs/CASE_STUDY.md`](docs/CASE_STUDY.md) | Engineering case study documenting diagnosed failures (look-ahead bias, scaler leakage, dependency rot), trade-offs, and verified fixes. |
| [`tests/`](tests/) | `pytest` unit, anti-leakage, execution safety-gate, and FastAPI `TestClient` suites. |

---

## Quick Start

### 1. Install Dependencies

```bash
# Core engine, backtester, scikit-learn ML, SQL EDA, agents, and Web GUI
pip install -r requirements.txt

# Optional: heavy deep-learning / forecasting extras (TensorFlow, Prophet, NeuralProphet, Plotly)
pip install -r requirements-ml.txt
```

### 2. Launch the Web Workstation GUI

```bash
python -m gui.server --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser for the 5-tab workstation (and `/docs` for interactive OpenAPI/Swagger documentation):
- **Backtest Lab:** Equity curves vs. Buy & Hold, KPI table, latest Renko+MACD signal.
- **SQL Data Audit:** Missing candle gaps, OHLC anomalies, return outliers, UTC hourly volatility.
- **ML Tuning & MLOps:** Purged walk-forward hyperparameter & threshold sweeps, Model Registry, PSI drift monitor.
- **Agent Risk Review:** 2-agent `APPROVE_PAPER | TUNE_FURTHER | REJECT` executive memo.
- **Execution & Kill Switch:** Paper account state, order audit log, 1-click `.kill_switch`, and multi-gate live lock.

### 3. Run via CLI

```bash
# Backtest all strategies vs Buy & Hold using YAML config (works offline with bundled CSVs)
python app.py \
  --config configs/btc_eur_15m.yaml \
  --save-chart artifacts/equity.png \
  --save-report artifacts/report.json

# Run SQL-powered exploratory data analysis & quality audit
python -m extract_and_load.eda_sql --source csv --timeframe 15m --save-json artifacts/eda.json
```

### 4. Run with Docker Compose (GUI + QuestDB)

```bash
docker compose up --build
```

---

## Safe Paper vs. Real-Money Live Execution

`trader_engine` defaults to **Paper Trading** (SQLite-backed simulation). Real-money exchange orders via `CCXTBroker` are **blocked by default** and require **all 5 safety gates** to pass:

1. Explicit execution mode & CLI flag: `--mode live --confirm-live-trading`
2. Explicit environment arming variable: `TRADER_ALLOW_LIVE_ORDERS=YES_I_UNDERSTAND_REAL_MONEY`
3. Exchange API credentials in environment (`EXCHANGE_API_KEY`, `EXCHANGE_API_SECRET`) — never hardcoded
4. Kill switch inactive (`TRADER_KILL_SWITCH` unset and no `.kill_switch` file) + `RiskManager` approval (notional cap, drawdown & daily-loss circuit breakers)
5. Interactive human approval (`Type 'EXECUTE'` confirmation prompt before every real order, unless `--auto-approve` is explicitly passed)

```bash
# 1. Safe PAPER mode (default, persisted to artifacts/paper_trading.db)
python -m execution.runner --config configs/btc_eur_15m.yaml --strategy meta_renko_macd --mode paper

# 2. DRY-RUN mode (validates risk & logs exact order without touching the exchange)
python -m execution.runner --strategy meta_renko_macd --mode dry-run

# 3. LIVE REAL-MONEY mode (only when intentionally armed — prompts for 'EXECUTE')
export TRADER_ALLOW_LIVE_ORDERS=YES_I_UNDERSTAND_REAL_MONEY
export EXCHANGE_API_KEY="your_api_key"
export EXCHANGE_API_SECRET="your_api_secret"
python -m execution.runner \
  --strategy meta_renko_macd \
  --mode live \
  --confirm-live-trading \
  --max-order-notional 50
```

**Emergency Halt:** Create a `.kill_switch` file (or set `TRADER_KILL_SWITCH=1`, or toggle the button in the GUI) to immediately block all orders.

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TRADER_DATA_SOURCE` | `questdb` | Data backend (`csv` or `questdb`; auto-falls back to local CSV if QuestDB is unreachable). |
| `QUESTDB_HOST` | `http://localhost:9000` | QuestDB HTTP REST endpoint. |
| `TRADER_SYMBOL` / `TRADER_CANDLE_SIZE` | `BTC/EUR` / `15m` | Default trading pair and candle interval. |
| `TRADER_ALLOW_LIVE_ORDERS` | *(unset)* | Must equal `YES_I_UNDERSTAND_REAL_MONEY` to unlock live orders. |
| `EXCHANGE_API_KEY` / `EXCHANGE_API_SECRET` | *(unset)* | Exchange credentials for `CCXTBroker`. |
| `TRADER_KILL_SWITCH` | *(unset)* | Set to `1` to halt all trading immediately. |
| `ALERT_WEBHOOK_URL` | *(unset)* | Optional Slack/Discord webhook URL for trade & drift alerts. |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | *(unset)* | Optional Telegram Bot API alert destination. |
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | *(unset)* | Optional OpenAI-compatible LLM endpoint for `RiskReviewerAgent` memo polishing (deterministic offline fallback when unset). |

---

## Testing & Continuous Integration

```bash
python -m pytest -v
```

GitHub Actions (`.github/workflows/ci.yml`) runs the full test suite and offline CSV smoke test on **Python 3.11 and 3.12** on every push and PR, covering:
- Technical indicators, native Renko bricks, and OLS slopes (`test_indicators.py`, `test_renko.py`)
- Centralized `BacktestEngine` fills, ATR stops, fees, and slippage (`test_backtest_engine.py`)
- Anti-leakage & no-look-ahead perturbation invariants (`test_strategies.py`, `test_ml_prep.py`, `test_meta_labeling.py`)
- Walk-forward tuning, `ModelRegistry`, and PSI drift detection (`test_walk_forward.py`, `test_tuning_and_registry.py`)
- SQL EDA gap/anomaly detection (`test_eda_sql.py`), 2-agent review workflow (`test_agents.py`)
- `RiskManager`, `PaperBroker`, multi-gate `LiveExecutionGuard`, and FastAPI GUI endpoints (`test_risk_and_execution.py`, `test_gui_api.py`)

See [`docs/CASE_STUDY.md`](docs/CASE_STUDY.md) for a detailed write-up of architecture decisions and real bugs diagnosed and verified during modernization.

---

## Disclaimer

This software is for educational, quantitative research, and engineering purposes only. It is not financial advice. Always validate strategies extensively in paper trading before risking real capital.
