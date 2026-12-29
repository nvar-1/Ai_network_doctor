"""
Feature selection utilities for AI Network Doctor.

Uses mutual information to rank input features for a labeled dataset.
The label column is never included among the selected features.

This module expects a pandas DataFrame containing feature columns and a
separate target Series (or a target column name).
"""

from __future__ import annotations

from typing import Optional, Sequence

import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    top_n: int = 30,
    task: str = "classification",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Rank features and return a table sorted by importance.

    Args:
        X: Feature DataFrame. Do not include the target/Label column.
        y: Target values.
        top_n: Maximum number of features to return.
        task: "classification" or "regression".
        random_state: Reproducible random seed.

    Returns:
        DataFrame with columns: feature, score, rank.

    Notes:
        This function selects features; it does not train or evaluate a model.
        Fit feature selection only on the training split to avoid data leakage.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(y, (pd.Series, pd.DataFrame)):
        raise TypeError("y must be a pandas Series or one-column DataFrame.")

    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y DataFrame must contain exactly one column.")
        y = y.iloc[:, 0]

    if X.empty or X.shape[1] == 0:
        raise ValueError("X has no feature columns.")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows.")

    if not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    if task not in {"classification", "regression"}:
        raise ValueError("task must be 'classification' or 'regression'.")

    # Work on copies so the caller's data is not modified.
    features = X.copy()
    target = y.copy()

    # Drop columns that contain no useful values.
    features = features.dropna(axis=1, how="all")
    if features.empty:
        raise ValueError("All feature columns are empty.")

    # Convert feature columns to numeric. Non-numeric values become NaN.
    for column in features.columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    # Replace infinities and fill missing values using each column's median.
    features = features.replace([float("inf"), float("-inf")], pd.NA)
    features = features.dropna(axis=1, how="all")

    if features.empty:
        raise ValueError("No numeric feature columns remain after conversion.")

    features = features.fillna(features.median(numeric_only=True))

    # Remove constant columns; they cannot help distinguish classes.
    non_constant = features.nunique(dropna=False) > 1
    features = features.loc[:, non_constant]

    if features.empty:
        raise ValueError("All feature columns are constant.")

    valid_rows = target.notna()
    features = features.loc[valid_rows]
    target = target.loc[valid_rows]

    if len(features) < 2:
        raise ValueError("At least two rows with non-missing targets are required.")

    if task == "classification":
        if target.nunique() < 2:
            raise ValueError("Classification requires at least two target classes.")
        # Encode text labels as integer class IDs.
        target_encoded, _ = pd.factorize(target.astype(str), sort=True)
        scores = mutual_info_classif(
            features,
            target_encoded,
            discrete_features="auto",
            random_state=random_state,
        )
    else:
        target_numeric = pd.to_numeric(target, errors="coerce")
        valid_target = target_numeric.notna()
        features = features.loc[valid_target]
        target_numeric = target_numeric.loc[valid_target]
        if len(features) < 2:
            raise ValueError("Not enough numeric target rows for regression.")
        scores = mutual_info_regression(
            features,
            target_numeric,
            discrete_features="auto",
            random_state=random_state,
        )

    result = pd.DataFrame({
        "feature": features.columns,
        "score": scores,
    })
    result = result.sort_values("score", ascending=False, kind="stable")
    result = result.head(min(top_n, len(result))).reset_index(drop=True)
    result.insert(0, "rank", range(1, len(result) + 1))
    return result


def get_selected_feature_names(ranking: pd.DataFrame) -> list[str]:
    """Return the selected feature names from a select_features() result."""
    if "feature" not in ranking.columns:
        raise ValueError("ranking must contain a 'feature' column.")
    return ranking["feature"].astype(str).tolist()


def select_features_from_dataframe(
    dataframe: pd.DataFrame,
    label_column: str,
    top_n: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Convenience wrapper for a labeled DataFrame.

    Separates the requested label column from the features, then ranks features.
    """
    if label_column not in dataframe.columns:
        raise ValueError(f"Label column '{label_column}' was not found.")

    X = dataframe.drop(columns=[label_column])
    y = dataframe[label_column]

    return select_features(
        X=X,
        y=y,
        top_n=top_n,
        task="classification",
        random_state=random_state,
    )
