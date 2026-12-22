import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

from backtest.engine import BacktestConfig, BacktestEngine
from ml_engine.features import build_stationary_features
from ml_engine.meta_labeling import MetaLabelingClassifier
import performance_evaluation.performance_kpi as kpi
from strategy.base import BaseStrategy
import strategy.renko_macd as renko_macd_strat


@dataclass(frozen=True)
class TuningCandidateResult:
    model_type: str
    prob_threshold: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    brier: float
    sharpe: float
    profit_factor: float
    max_dd: float
    trades: int
    total_return: float


def tune_meta_labeling_walk_forward(
    df: pd.DataFrame,
    primary_strategy: Optional[BaseStrategy] = None,
    model_types: Sequence[str] = ("logreg", "gboost"),
    thresholds: Sequence[float] = (0.45, 0.50, 0.55, 0.60, 0.65),
    train_ratio: float = 0.6,
    step_size: int = 48,
    horizon: int = 1,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    periods_per_year: Optional[float] = None,
    save_report_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Purged walk-forward hyperparameter tuning & threshold selection for MetaLabelingClassifier.

    Evaluates each (model_type, prob_threshold) strictly out-of-sample on both
    classification metrics (ROC-AUC, precision, recall, F1, Brier) and trading
    metrics (Sharpe, profit factor, max drawdown, trade count).
    """
    primary = primary_strategy or renko_macd_strat.RenkoMACDStrategy()
    primary_df = primary.generate_signals(df)
    n = len(primary_df)
    if n < 60:
        raise ValueError(f"Need at least 60 bars for walk-forward tuning, got {n}")

    feats = build_stationary_features(primary_df)
    primary_pos = primary_df["target_position"].astype(int).to_numpy()
    closes = primary_df["CLOSE"].astype(float)
    fwd_ret = (closes.shift(-horizon) / closes) - 1.0
    labels = ((primary_pos * fwd_ret.to_numpy(dtype=float)) > 0.0).astype(int)

    initial_train = max(40, int(train_ratio * n))
    bt_engine = BacktestEngine(
        BacktestConfig(fee_bps=fee_bps, slippage_bps=slippage_bps, atr_stop_mult=primary.atr_stop_mult)
    )

    leaderboard: List[TuningCandidateResult] = []
    last_fitted_models: Dict[str, MetaLabelingClassifier] = {}

    for model_type in model_types:
        oos_probs = np.full(n, np.nan, dtype=float)
        last_clf = None

        for split in range(initial_train, n, max(1, step_size)):
            train_end = max(0, split - horizon)
            train_feats = feats.iloc[:train_end]
            train_pos = primary_pos[:train_end]
            train_labels = pd.Series(labels[:train_end], index=train_feats.index)

            valid_mask = train_feats.notna().all(axis=1) & (train_pos != 0)
            clf = MetaLabelingClassifier(model_type=model_type)
            if valid_mask.sum() >= 10:
                clf.fit(train_feats.loc[valid_mask], train_labels.loc[valid_mask])
            last_clf = clf

            fold_end = min(n, split + step_size)
            test_feats = feats.iloc[split:fold_end]
            test_valid = test_feats.notna().all(axis=1)
            if test_valid.any():
                probs = clf.predict_proba(test_feats.loc[test_valid])
                for local_idx, prob in zip(np.where(test_valid.to_numpy())[0], probs):
                    oos_probs[split + local_idx] = prob

        if last_clf is not None:
            last_fitted_models[model_type] = last_clf

        # Classification metrics on active OOS primary signals
        eval_mask = (
            (np.arange(n) >= initial_train)
            & (~np.isnan(oos_probs))
            & (~np.isnan(fwd_ret.to_numpy(dtype=float)))
            & (primary_pos != 0)
        )
        y_true = labels[eval_mask]
        y_prob = oos_probs[eval_mask]

        if len(y_true) >= 2 and len(np.unique(y_true)) == 2:
            auc_val = float(roc_auc_score(y_true, y_prob))
            brier_val = float(brier_score_loss(y_true, y_prob))
        else:
            auc_val = 0.5
            brier_val = 0.25

        for thresh in thresholds:
            if len(y_true) > 0:
                y_pred = (y_prob >= thresh).astype(int)
                prec = float(precision_score(y_true, y_pred, zero_division=0))
                rec = float(recall_score(y_true, y_pred, zero_division=0))
                f1 = float(f1_score(y_true, y_pred, zero_division=0))
            else:
                prec = rec = f1 = 0.0

            filtered_pos = np.where(
                (np.arange(n) >= initial_train) & (primary_pos != 0) & (oos_probs >= thresh),
                primary_pos,
                0,
            )
            cand_df = primary_df.copy()
            cand_df["target_position"] = filtered_pos
            bt_df = bt_engine.run(cand_df)
            summary = kpi.summarize_performance(bt_df.iloc[initial_train:], periods_per_year=periods_per_year)

            leaderboard.append(
                TuningCandidateResult(
                    model_type=str(model_type),
                    prob_threshold=float(thresh),
                    roc_auc=auc_val,
                    precision=prec,
                    recall=rec,
                    f1=f1,
                    brier=brier_val,
                    sharpe=float(summary["sharpe"]),
                    profit_factor=float(summary["profit_factor"])
                    if np.isfinite(summary["profit_factor"])
                    else 99.0,
                    max_dd=float(summary["max_dd"]),
                    trades=int(summary["trades"]),
                    total_return=float(summary["total_return"]),
                )
            )

    # Rank candidates by Sharpe first, then F1, then lower max drawdown
    ranked = sorted(leaderboard, key=lambda r: (r.sharpe, r.f1, -r.max_dd), reverse=True)
    best = ranked[0]

    payload = {
        "primary_strategy": primary.name,
        "best_config": asdict(best),
        "leaderboard": [asdict(r) for r in ranked],
    }

    if save_report_path is not None:
        out_path = Path(save_report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        **payload,
        "best_model": last_fitted_models.get(best.model_type),
    }
