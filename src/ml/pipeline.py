"""End-to-end ML pipeline for labeled and unlabeled tabular datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.ml.dataset_splitter import (
    split_labeled_dataset,
    split_unlabeled_dataset,
)
from src.ml.training import train_classifier
from src.ml.evaluation import evaluate_classifier
from src.ml.anomaly_detection import (
    train_anomaly_detector,
    detect_anomalies,
)
from src.ml.model_manager import save_model_bundle
from src.ml.data_cleaning import get_constant_feature_columns


def _remove_training_constant_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Detect constant features using training data only.
    Remove the same columns from both training and test data.
    """

    constant_columns = get_constant_feature_columns(X_train)

    X_train = X_train.drop(columns=constant_columns, errors="ignore")
    X_test = X_test.drop(columns=constant_columns, errors="ignore")

    if X_train.shape[1] == 0:
        raise ValueError(
            "No usable feature columns remain after removing constant features."
        )

    return X_train, X_test, constant_columns


def run_ml_pipeline(
    dataframe: pd.DataFrame,
    label_column: str | None = None,
    model_output: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Run supervised classification for labeled data,
    or unsupervised anomaly detection for unlabeled data.
    """

    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError("dataframe must be a non-empty pandas DataFrame")

    data = dataframe.copy()
    data.columns = [str(column).strip() for column in data.columns]

    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {duplicates}")

    if label_column is not None:
        label_column = str(label_column).strip()

        if label_column not in data.columns:
            raise ValueError(f"Label column not found: {label_column}")

        X_train, X_test, y_train, y_test = split_labeled_dataset(
            data,
            label_column,
            test_size=test_size,
            random_state=random_state,
        )

        X_train, X_test, constant_columns = (
            _remove_training_constant_features(X_train, X_test)
        )

        bundle = train_classifier(
            X_train,
            y_train,
            random_state=random_state,
        )

        metrics = evaluate_classifier(bundle, X_test, y_test)

        result: dict[str, Any] = {
            "task": "classification",
            "bundle": bundle,
            "metrics": metrics,
            "test_rows": len(X_test),
            "feature_columns": bundle["feature_names"],
            "constant_features_removed": constant_columns,
            "constant_features_removed_count": len(constant_columns),
        }

    else:
        X_train, X_test = split_unlabeled_dataset(
            data,
            test_size=test_size,
            random_state=random_state,
        )

        X_train, X_test, constant_columns = (
            _remove_training_constant_features(X_train, X_test)
        )

        bundle = train_anomaly_detector(
            X_train,
            random_state=random_state,
        )

        predictions = detect_anomalies(bundle, X_test)

        result = {
            "task": "anomaly_detection",
            "bundle": bundle,
            "test_predictions": predictions,
            "test_rows": len(X_test),
            "feature_columns": bundle["feature_names"],
            "constant_features_removed": constant_columns,
            "constant_features_removed_count": len(constant_columns),
        }

    if model_output is not None:
        result["model_path"] = str(
            save_model_bundle(bundle, model_output)
        )
    return result
