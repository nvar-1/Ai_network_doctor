"""Dataset splitting helpers for labeled and unlabeled network datasets."""
from __future__ import annotations

from typing import Any
import pandas as pd
from sklearn.model_selection import train_test_split


def split_labeled_dataset(
    dataframe: pd.DataFrame,
    label_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split labeled data into X_train, X_test, y_train, y_test."""
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError("dataframe must be a non-empty pandas DataFrame")
    if label_column not in dataframe.columns:
        raise ValueError(f"Label column not found: {label_column}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    data = dataframe.dropna(subset=[label_column]).copy()
    if data.empty:
        raise ValueError("No rows remain after removing missing labels")

    X = data.drop(columns=[label_column])
    y = data[label_column].astype(str).str.strip()
    if X.shape[1] == 0:
        raise ValueError("Dataset has no feature columns")

    # Stratify only when every class has at least two rows and the test split
    # can contain every class.
    counts = y.value_counts()
    test_count = max(1, int(round(len(y) * test_size)))
    train_count = len(y) - test_count
    stratify: Any = y if len(counts) > 1 and counts.min() >= 2 and test_count >= len(counts) and train_count >= len(counts) else None

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )


def split_unlabeled_dataset(
    dataframe: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split unlabeled data for unsupervised training/testing workflows."""
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError("dataframe must be a non-empty pandas DataFrame")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if dataframe.shape[1] == 0:
        raise ValueError("Dataset has no feature columns")
    return train_test_split(dataframe.copy(), test_size=test_size, random_state=random_state)
