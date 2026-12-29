"""Numeric preprocessing for network-traffic machine-learning features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def build_preprocessor() -> Pipeline:
    """Create a preprocessing pipeline; fit it on training data only."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def prepare_numeric_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray | None, Pipeline, list[str]]:
    """
    Keep numeric columns, replace +/- infinity with missing values,
    remove columns that are entirely missing in training, then fit only on X_train.
    Returns transformed train/test arrays, fitted pipeline, and used column names.
    """
    if not isinstance(X_train, pd.DataFrame) or X_train.empty:
        raise ValueError("X_train must be a non-empty pandas DataFrame")

    train = X_train.select_dtypes(include=["number"]).copy()
    if train.shape[1] == 0:
        raise ValueError("No numeric feature columns were found")

    train = train.replace([np.inf, -np.inf], np.nan)
    usable_columns = train.columns[train.notna().any()].tolist()
    if not usable_columns:
        raise ValueError("All numeric feature columns are empty or non-finite")
    train = train[usable_columns]

    test = None
    if X_test is not None:
        if not isinstance(X_test, pd.DataFrame):
            raise TypeError("X_test must be a pandas DataFrame")
        missing = [column for column in usable_columns if column not in X_test.columns]
        if missing:
            raise ValueError(f"X_test is missing training feature columns: {missing}")
        test = X_test[usable_columns].copy().replace([np.inf, -np.inf], np.nan)

    pipeline = build_preprocessor()
    train_array = pipeline.fit_transform(train)
    test_array = pipeline.transform(test) if test is not None else None
    return train_array, test_array, pipeline, usable_columns
