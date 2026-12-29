"""Unsupervised anomaly detection for datasets without labels."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.ml.preprocessing import prepare_numeric_features


def train_anomaly_detector(
    X_train: pd.DataFrame,
    contamination: float | str = "auto",
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Isolation Forest using feature data only; no label column is needed."""
    if not isinstance(X_train, pd.DataFrame) or X_train.empty:
        raise ValueError("X_train must be a non-empty pandas DataFrame")
    if isinstance(contamination, float) and not 0 < contamination <= 0.5:
        raise ValueError("contamination must be in the interval (0, 0.5]")
    X_ready, _, preprocessor, feature_names = prepare_numeric_features(X_train)
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100,
        n_jobs=-1,
    )
    model.fit(X_ready)
    return {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "task": "anomaly_detection",
    }


def detect_anomalies(bundle: dict[str, Any], X: pd.DataFrame) -> pd.DataFrame:
    """
    Return a result table.
    anomaly_score: larger values indicate more unusual observations.
    predicted_label: Normal or Anomaly.
    """
    if bundle.get("task") != "anomaly_detection":
        raise ValueError("The supplied bundle is not an anomaly-detection model")
    missing = [name for name in bundle["feature_names"] if name not in X.columns]
    if missing:
        raise ValueError(f"Prediction data is missing features: {missing}")
    data = X[bundle["feature_names"]].copy().replace([np.inf, -np.inf], np.nan)
    transformed = bundle["preprocessor"].transform(data)
    raw_prediction = bundle["model"].predict(transformed)
    scores = -bundle["model"].decision_function(transformed)
    return pd.DataFrame({
        "predicted_label": np.where(raw_prediction == -1, "Anomaly", "Normal"),
        "anomaly_score": scores.astype(float),
    }, index=X.index)
