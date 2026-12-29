"""Evaluation helpers for trained supervised classifiers."""
from __future__ import annotations

from typing import Any
import pandas as pd

from src.ml.training import predict_classifier
from src.ml.metrics import classification_metrics


def evaluate_classifier(
    bundle: dict[str, Any],
    X_test: pd.DataFrame,
    y_test,
) -> dict:
    """Evaluate a fitted classifier on a separate test set."""
    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test must have the same number of rows")
    predictions = predict_classifier(bundle, X_test)
    return classification_metrics(y_test, predictions)
