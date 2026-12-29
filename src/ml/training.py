"""Supervised model training helpers for labeled network datasets."""
from __future__ import annotations

from typing import Any
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.ml.preprocessing import prepare_numeric_features


def train_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: int | None = 20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit preprocessing on training data, then train a Random Forest classifier."""
    if not isinstance(X_train, pd.DataFrame) or X_train.empty:
        raise ValueError("X_train must be a non-empty pandas DataFrame")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same number of rows")
    if len(pd.Series(y_train).dropna()) != len(y_train):
        raise ValueError("y_train contains missing labels")
    if pd.Series(y_train).nunique() < 2:
        raise ValueError("Classification requires at least two label classes")

    X_ready, _, preprocessor, feature_names = prepare_numeric_features(X_train)
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_ready, y_train)
    return {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "task": "classification",
    }


def predict_classifier(bundle: dict[str, Any], X: pd.DataFrame):
    """Predict labels using the fitted training preprocessor and model."""
    if bundle.get("task") != "classification":
        raise ValueError("The supplied bundle is not a classification model")
    missing = [name for name in bundle["feature_names"] if name not in X.columns]
    if missing:
        raise ValueError(f"Prediction data is missing features: {missing}")
    data = X[bundle["feature_names"]].copy()
    import numpy as np
    data = data.replace([np.inf, -np.inf], np.nan)
    transformed = bundle["preprocessor"].transform(data)
    return bundle["model"].predict(transformed)
