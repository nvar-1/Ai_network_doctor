"""Safe data cleaning utilities for AI Network Doctor."""

from __future__ import annotations

import numpy as np
import pandas as pd


LABEL_NAMES = {
    "label",
    "class",
    "target",
    "attack",
    "attack_type",
    "attack type",
    "category",
}


def detect_label_column(dataframe: pd.DataFrame) -> str | None:
    """Find a likely label column without changing its values."""
    for column in dataframe.columns:
        if str(column).strip().lower() in LABEL_NAMES:
            return column
    return None


def get_constant_feature_columns(
    dataframe: pd.DataFrame,
    label_column: str | None = None,
) -> list[str]:
    """
    Return feature columns containing only one distinct value.

    The label column is never considered a feature.
    Missing values are counted as distinct values.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame")

    if label_column is None:
        label_column = detect_label_column(dataframe)

    constant_columns = []

    for column in dataframe.columns:
        if column == label_column:
            continue

        if dataframe[column].nunique(dropna=False) <= 1:
            constant_columns.append(column)

    return constant_columns


def drop_constant_feature_columns(
    dataframe: pd.DataFrame,
    label_column: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Remove constant feature columns from an ML copy.

    Returns:
        cleaned_dataframe, removed_column_names

    The original dataframe is never modified.
    """
    constant_columns = get_constant_feature_columns(
        dataframe,
        label_column=label_column,
    )

    result = dataframe.drop(columns=constant_columns).copy()

    return result, constant_columns


def clean_dataframe(
    dataframe: pd.DataFrame,
    drop_duplicates: bool = True,
    drop_empty_columns: bool = True,
    drop_constant_features: bool = False,
    label_column: str | None = None,
) -> pd.DataFrame:
    """
    Return a cleaned copy of a dataset.

    - Preserves the original dataframe.
    - Trims column names and text values.
    - Detects duplicate column names after trimming.
    - Replaces positive and negative infinity with NaN.
    - Removes completely empty rows.
    - Optionally removes completely empty columns.
    - Optionally removes duplicate rows.
    - Converts numeric-looking feature columns safely.
    - Preserves label values as text.
    - Keeps constant features by default.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame")

    cleaned = dataframe.copy()

    # Normalize column names.
    cleaned.columns = [str(column).strip() for column in cleaned.columns]

    # Never silently lose data because of duplicate column names.
    duplicated = cleaned.columns[cleaned.columns.duplicated()].tolist()

    if duplicated:
        raise ValueError(
            "Duplicate column names found after trimming: "
            + ", ".join(map(str, duplicated))
        )

    # Find label column.
    if label_column is not None:
        label_column = str(label_column).strip()
        if label_column not in cleaned.columns:
            raise ValueError(
                f"Label column '{label_column}' was not found."
            )
    else:
        label_column = detect_label_column(cleaned)

    # Normalize text values.
    text_columns = cleaned.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip()
            if isinstance(value, str)
            else value
        )
        cleaned[column] = cleaned[column].replace("", np.nan)

    # Replace infinite numeric values with missing values.
    numeric_columns = cleaned.select_dtypes(include=[np.number]).columns

    for column in numeric_columns:
        cleaned[column] = cleaned[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )
# Remove completely empty rows.
    cleaned = cleaned.dropna(how="all")

    # Optionally remove completely empty columns.
    if drop_empty_columns:
        empty_columns = cleaned.columns[
            cleaned.isna().all()
        ].tolist()

        # Preserve the label column even if it is empty.
        empty_columns = [
            column for column in empty_columns
            if column != label_column
        ]

        cleaned = cleaned.drop(columns=empty_columns)

    # Convert numeric-looking feature columns.
    for column in cleaned.columns:
        if column == label_column:
            continue

        if (
            cleaned[column].dtype == "object"
            or str(cleaned[column].dtype) == "string"
        ):
            non_missing = cleaned[column].dropna()

            if non_missing.empty:
                continue

            converted = pd.to_numeric(
                cleaned[column],
                errors="coerce",
            )

            if converted.notna().sum() == cleaned[column].notna().sum():
                cleaned[column] = converted

    # Optional removal of constant features.
    if drop_constant_features:
        cleaned, _ = drop_constant_feature_columns(
            cleaned,
            label_column=label_column,
        )

    # Preserve existing duplicate-removal behavior.
    if drop_duplicates:
        cleaned = cleaned.drop_duplicates()

    return cleaned.reset_index(drop=True)


def cleaning_summary(
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> dict:
    """Create a concise before/after summary."""

    return {
        "rows_before": int(len(before)),
        "rows_after": int(len(after)),
        "columns_before": int(len(before.columns)),
        "columns_after": int(len(after.columns)),
        "rows_removed": int(len(before) - len(after)),
        "columns_removed": int(len(before.columns) - len(after.columns)),
        "missing_cells_after": int(after.isna().sum().sum()),
        "constant_feature_columns": get_constant_feature_columns(after),
    }




