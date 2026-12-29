"""Save and load trained AI Network Doctor model bundles."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib


def save_model_bundle(bundle: dict[str, Any], file_path: str | Path) -> Path:
    if not isinstance(bundle, dict) or bundle.get("task") not in {
        "classification", "anomaly_detection"
    }:
        raise ValueError("bundle must be a supported trained model dictionary")
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(file_path: str | Path) -> dict[str, Any]:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("task") not in {
        "classification", "anomaly_detection"
    }:
        raise ValueError("File does not contain a supported model bundle")
    return bundle
