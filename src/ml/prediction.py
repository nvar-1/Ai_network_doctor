"""Common prediction entry point for saved supervised/unsupervised models."""
from __future__ import annotations

from typing import Any
import pandas as pd

from src.ml.training import predict_classifier
from src.ml.anomaly_detection import detect_anomalies


def predict_with_bundle(bundle: dict[str, Any], dataframe: pd.DataFrame):
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError("dataframe must be a non-empty pandas DataFrame")

    task = bundle.get("task")
    if task == "classification":
        predictions = predict_classifier(bundle, dataframe)
        return pd.DataFrame(
            {"predicted_label": predictions},
            index=dataframe.index,
        )
    if task == "anomaly_detection":
        return detect_anomalies(bundle, dataframe)
    raise ValueError(f"Unsupported model task: {task!r}")
