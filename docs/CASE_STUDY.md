# `trader_engine` — Engineering Case Study

## 1. Problem & Architecture Overview

`trader_engine` started as a loose collection of scripts for crypto/equity ingestion, technical indicators, rule-based backtesting, and standalone ML notebooks. To make it reliable for quantitative research and safe for eventual live deployment, the codebase was re-architected into decoupled layers:

- **Ingestion & SQL EDA (`extract_and_load/`):** CCXT/Yahoo extractors, QuestDB + offline CSV fallback, and SQLite window-function EDA (`eda_sql.py`) auditing candle gaps, OHLC integrity, and return outliers before modeling.
- **Feature & Transformation Layer (`transformer/`, `ml_engine/features.py`):** Causal indicators (MACD, ATR, Bollinger Bands, ADX, RSI), pandas-2/3-native Renko bricks, and stationary ML features.
- **Pure Signal Strategies + Centralized Backtest Engine (`strategy/`, `backtest/engine.py`):** Every strategy emits only `target_position` in `{-1, 0, +1}`; `BacktestEngine` owns fills, ATR stop-losses, fees, slippage, turnover, and return accounting.
- **ML, Tuning & MLOps (`ml_engine/`, `utility/monitoring.py`):** Purged walk-forward validation, hyperparameter + probability-threshold search (`tuning.py`), JSON model registry (`registry.py`), and PSI feature-drift monitoring (`monitoring.py`).
- **Risk-Gated Execution (`risk/`, `execution/`):** `RiskManager` (ATR sizing, drawdown/daily-loss circuit breakers, kill switch), SQLite-backed `PaperBroker` (default), and multi-gate `CCXTBroker` requiring explicit CLI arming, environment opt-in, and interactive per-order approval before any real-money order.
- **Multi-Agent Research & Risk Review (`agents/`):** Optional 2-agent workflow (`DataAnalystAgent` → `RiskReviewerAgent`) using SQL EDA, KPI, PSI drift, and TF-IDF report retrieval tools to produce stakeholder memos.

---

## 2. Key Failures Diagnosed, Root Causes & Verified Fixes

### Failure 1: Silent Look-Ahead Bias in `sma_cross_over.py`
- **Symptom:** Backtest signals on historical bars changed retroactively when future bars were appended.
- **Root Cause:** `df_trade_signal` compared `df['D'][-1]` (the final row of the entire dataset) inside the loop over bar `i`, and indexed `i - 1` at `i = 0` (wrapping to the last row).
- **Fix:** Refactored to purely causal indexing (`i` and `i - 1` starting at `i = 1`), removed mutable module-level globals, and delegated return accounting to `BacktestEngine`.
- **Verification:** Added `test_sma_crossover_no_lookahead_bias` in `tests/test_strategies.py`, which perturbs the final bar by `+50%` and asserts all earlier signals (`0..N-2`) are byte-for-byte identical.

### Failure 2: Train/Test Data Leakage in ML Scaling & Validation
- **Symptom:** Offline ML R² scores looked artificially strong (>0.99) because scalers and raw-price regression leaked future distribution bounds and tracked `CLOSE[t]`.
- **Root Cause:** `MinMaxScaler.fit_transform()` was applied to the entire series before splitting, `neural_prophet_nets.py` assigned `x_test = x[:split]` (identical to train), and `simple_regression.py` used shuffled/standard `KFold`.
- **Fix:** Enforced chronological splitting *before* fitting scalers, implemented purged walk-forward validation (`ml_engine/walk_forward.py`, `ml_engine/tuning.py`), and added stationary-feature meta-labeling (`MetaLabeledStrategy`) with threshold tuning on out-of-sample folds.
- **Verification:** Added `test_split_and_scale_chronological_no_leakage` (injecting a `1000.0` test outlier and asserting the train-fitted scaler never sees it) and `test_stationary_features_are_causal`.

### Failure 3: Broken CI & Dependency Rot (`stocktrends` + `ml_engine/__init__.py`)
- **Symptom:** GitHub Actions CI failed on Python 3.11 and 3.12 with pytest exit code 2 (collection error) and then exit code 1 (runtime `AttributeError`).
- **Root Cause:** (1) `ml_engine/__init__.py` had a leftover top-level `import plotly.express as px` not in core `requirements.txt`, and (2) `stocktrends` 0.1.5 called `DataFrame.append()`, which was removed in `pandas >= 2.0`.
- **Fix:** Cleaned `ml_engine/__init__.py`, added `pytest.ini` (`pythonpath = .`), and replaced `stocktrends` with a pure NumPy/Pandas Renko builder in `transformer/renko.py`.
- **Verification:** GitHub Actions CI (`python -m pytest -v` + offline CSV `app.py` smoke test) passes cleanly across both Python 3.11 and 3.12.

---

## 3. Key Trade-Offs & Recommendations

- **Meta-Labeling over Raw-Price Regression:** Predicting next-bar price tracks a random walk and rarely survives fees; predicting whether a primary strategy's trade is profitable using stationary features + tuned probability thresholds directly aligns ML optimization with risk-adjusted trading returns.
- **Paper-First & Human-in-the-Loop Live Execution:** Defaulting to SQLite-persisted `PaperBroker` and gating `CCXTBroker` behind `LiveExecutionGuard` + `RiskManager` prevents accidental capital loss while keeping the exact same code path ready for live deployment when out-of-sample edge is proven.
