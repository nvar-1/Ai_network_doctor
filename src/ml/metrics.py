"""Evaluation metrics for supervised classification and anomaly detection."""
from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(y_true: Any, y_pred: Any) -> dict:
    """Return useful classification metrics without assuming balanced classes."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same non-zero length")
    labels = sorted(set(y_true) | set(y_pred), key=str)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
        "labels": [str(label) for label in labels],
    }


def anomaly_metrics(y_true: Any, y_pred: Any) -> dict:
    """
    Evaluate anomaly predictions when trusted ground-truth labels exist.
    Convert inputs to binary values: 0=normal, 1=anomaly.
    """
    true_values = np.asarray(y_true)
    pred_values = np.asarray(y_pred)
    if true_values.size == 0 or true_values.size != pred_values.size:
        raise ValueError("y_true and y_pred must have the same non-zero length")
    true_binary = (true_values != 0).astype(int)
    pred_binary = (pred_values != 0).astype(int)
    return {
        "precision": float(precision_score(true_binary, pred_binary, zero_division=0)),
        "recall": float(recall_score(true_binary, pred_binary, zero_division=0)),
        "f1": float(f1_score(true_binary, pred_binary, zero_division=0)),
        "confusion_matrix": confusion_matrix(true_binary, pred_binary, labels=[0, 1]).tolist(),
    }
