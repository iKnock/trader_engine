import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from utility.alerts import AlertNotifier

logger = logging.getLogger(__name__)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference (`expected`) and live (`actual`) arrays.

    Rule of thumb:
      - PSI < 0.10: no significant shift
      - 0.10 <= PSI < 0.25: moderate shift (warning)
      - PSI >= 0.25: significant distribution drift
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) < 2 or len(act) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / len(exp), eps, 1.0)
    act_pct = np.clip(act_counts / len(act), eps, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


def check_feature_drift(
    reference_features: pd.DataFrame,
    current_features: pd.DataFrame,
    warning_threshold: float = 0.10,
    drift_threshold: float = 0.25,
    notifier: Optional[AlertNotifier] = None,
) -> Dict[str, Any]:
    """Evaluate feature distribution drift across all shared numeric columns using PSI."""
    shared_cols = [c for c in reference_features.columns if c in current_features.columns]
    psi_by_feature: Dict[str, float] = {}
    warning_features = []
    drifted_features = []

    for col in shared_cols:
        psi_val = compute_psi(
            reference_features[col].to_numpy(dtype=float),
            current_features[col].to_numpy(dtype=float),
        )
        psi_by_feature[col] = round(psi_val, 6)
        if psi_val >= drift_threshold:
            drifted_features.append(col)
        elif psi_val >= warning_threshold:
            warning_features.append(col)

    if drifted_features:
        status = "DRIFT_DETECTED"
    elif warning_features:
        status = "WARNING"
    else:
        status = "OK"

    report = {
        "status": status,
        "psi_by_feature": psi_by_feature,
        "warning_features": warning_features,
        "drifted_features": drifted_features,
        "max_psi": max(psi_by_feature.values()) if psi_by_feature else 0.0,
    }

    if status == "DRIFT_DETECTED" and notifier is not None:
        notifier.notify(
            f"Feature drift detected (max PSI={report['max_psi']:.3f}) on columns: {drifted_features}"
        )

    return report
