from typing import Optional

import numpy as np
import pandas as pd

from ml_engine.features import build_stationary_features
from ml_engine.meta_labeling import MetaLabelingClassifier
from strategy.base import BaseStrategy
import strategy.renko_macd as renko_macd_strat


class MetaLabeledStrategy(BaseStrategy):
    """Hybrid strategy: a rule-based primary strategy filtered by a walk-forward ML meta-labeler.

    On each walk-forward fold:
      1. Builds stationary features strictly from past bars.
      2. Labels past primary-strategy active bars as 1 if `primary_pos * forward_ret > 0`, else 0.
      3. Fits `MetaLabelingClassifier` strictly on bars `< split - horizon` (purged gap prevents leakage).
      4. Filters out-of-sample primary entries where `P(profitable) < prob_threshold`.
    """

    name = "meta_renko_macd"

    def __init__(
        self,
        primary_strategy: Optional[BaseStrategy] = None,
        train_ratio: float = 0.6,
        step_size: int = 48,
        horizon: int = 1,
        prob_threshold: float = 0.52,
        model_type: str = "logreg",
    ):
        self.primary_strategy = primary_strategy or renko_macd_strat.RenkoMACDStrategy()
        self.name = f"meta_{self.primary_strategy.name}"
        self.atr_stop_mult = self.primary_strategy.atr_stop_mult
        self.train_ratio = train_ratio
        self.step_size = step_size
        self.horizon = max(1, int(horizon))
        self.prob_threshold = prob_threshold
        self.model_type = model_type

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        primary_df = self.primary_strategy.generate_signals(df)
        n = len(primary_df)
        if n < 60:
            out = primary_df.copy()
            out["meta_prob"] = np.nan
            out["target_position"] = np.zeros(n, dtype=int)
            return out

        feats = build_stationary_features(primary_df)
        primary_pos = primary_df["target_position"].astype(int).to_numpy()
        closes = primary_df["CLOSE"].astype(float)
        fwd_ret = (closes.shift(-self.horizon) / closes) - 1.0
        labels = ((primary_pos * fwd_ret.to_numpy(dtype=float)) > 0.0).astype(int)

        initial_train = max(40, int(self.train_ratio * n))
        meta_probs = np.full(n, np.nan, dtype=float)
        filtered_pos = np.zeros(n, dtype=int)

        for split in range(initial_train, n, max(1, self.step_size)):
            # Purge last `horizon` bars from training to prevent label overlap leakage
            train_end = max(0, split - self.horizon)
            train_feats = feats.iloc[:train_end]
            train_pos = primary_pos[:train_end]
            train_labels = pd.Series(labels[:train_end], index=train_feats.index)

            valid_mask = train_feats.notna().all(axis=1) & (train_pos != 0)
            X_train = train_feats.loc[valid_mask]
            y_train = train_labels.loc[valid_mask]

            clf = MetaLabelingClassifier(model_type=self.model_type)
            if len(X_train) >= 10:
                clf.fit(X_train, y_train)

            fold_end = min(n, split + self.step_size)
            test_feats = feats.iloc[split:fold_end]
            test_valid = test_feats.notna().all(axis=1)
            if test_valid.any():
                probs = clf.predict_proba(test_feats.loc[test_valid])
                valid_positions = np.where(test_valid.to_numpy())[0]
                for local_idx, prob in zip(valid_positions, probs):
                    abs_idx = split + local_idx
                    meta_probs[abs_idx] = prob
                    if primary_pos[abs_idx] != 0 and prob >= self.prob_threshold:
                        filtered_pos[abs_idx] = primary_pos[abs_idx]

        out = primary_df.copy()
        out["primary_target_position"] = primary_pos
        out["meta_prob"] = meta_probs
        out["target_position"] = filtered_pos
        return out
