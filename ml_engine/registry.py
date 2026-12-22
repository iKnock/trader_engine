import hashlib
import json
import subprocess
from datetime import datetime as dt, timezone as tz
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import pandas as pd


def compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint of an OHLCV DataFrame."""
    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class ModelRegistry:
    """Lightweight JSON-backed MLOps model registry for versioning artifacts, params, and metrics."""

    def __init__(
        self,
        registry_path: Union[str, Path] = "artifacts/model_registry.json",
        artifacts_dir: Union[str, Path] = "artifacts/models",
    ):
        self.registry_path = Path(registry_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def _read(self) -> List[Dict[str, Any]]:
        if not self.registry_path.exists():
            return []
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _write(self, entries: List[Dict[str, Any]]) -> None:
        self.registry_path.write_text(json.dumps(entries, indent=2, default=str), encoding="utf-8")

    def register(
        self,
        model_name: str,
        model: Any,
        hyperparams: Dict[str, Any],
        metrics: Dict[str, float],
        dataset_hash: str = "",
        notes: str = "",
    ) -> Dict[str, Any]:
        entries = self._read()
        existing_for_name = [e for e in entries if e["model_name"] == model_name]
        version_num = len(existing_for_name) + 1
        version = f"v{version_num}"

        artifact_path = self.artifacts_dir / f"{model_name}_{version}.joblib"
        if hasattr(model, "save"):
            model.save(artifact_path)
        else:
            joblib.dump(model, artifact_path)

        entry = {
            "model_name": model_name,
            "version": version,
            "created_at_utc": dt.now(tz.utc).isoformat(),
            "git_commit": _current_git_commit(),
            "dataset_hash": dataset_hash,
            "hyperparams": hyperparams,
            "metrics": metrics,
            "artifact_path": str(artifact_path),
            "notes": notes,
        }
        entries.append(entry)
        self._write(entries)
        return entry

    def list_versions(self, model_name: Optional[str] = None) -> List[Dict[str, Any]]:
        entries = self._read()
        if model_name is None:
            return entries
        return [e for e in entries if e["model_name"] == model_name]

    def get_latest(self, model_name: str) -> Optional[Dict[str, Any]]:
        versions = self.list_versions(model_name)
        return versions[-1] if versions else None

    def get_best(self, model_name: str, metric: str = "sharpe", higher_is_better: bool = True) -> Optional[Dict[str, Any]]:
        versions = [e for e in self.list_versions(model_name) if metric in e.get("metrics", {})]
        if not versions:
            return None
        return max(versions, key=lambda e: e["metrics"][metric]) if higher_is_better else min(
            versions, key=lambda e: e["metrics"][metric]
        )

    def load_model(self, entry: Dict[str, Any]) -> Any:
        return joblib.load(Path(entry["artifact_path"]))
