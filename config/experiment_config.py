from pathlib import Path
from typing import Any, Dict, Union

import yaml


def load_experiment_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML experiment configuration file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(data).__name__}")
    return data
