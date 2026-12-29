"""File-based workflow for dataset-driven ML analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import pandas as pd

from src.ml.data_loader import load_dataset, detect_label_column
from src.ml.pipeline import run_ml_pipeline


MAX_CORRELATION_COLUMNS = 20


def _safe_float(value: Any) -> float | None:
    """Convert a value to a finite Python float."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not pd.notna(number) or number in (float("inf"), float("-inf")):
        return None

    return number


def _numeric_series(series: pd.Series) -> pd.Series:
    """Convert a series to finite numeric values."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.replace(
        [float("inf"), float("-inf")],
        float("nan"),
    ).dropna()


def _is_numeric_column(series: pd.Series) -> bool:
    """Identify numeric columns, including numeric text columns."""
    non_null = series.dropna()

    if non_null.empty:
        return False

    numeric = pd.to_numeric(non_null, errors="coerce")
    return numeric.notna().sum() / len(non_null) >= 0.8


def _build_distribution(series: pd.Series) -> dict[str, Any]:
    """Build a categorical distribution using actual values."""
    counts = series.value_counts(dropna=False)

    labels = [
        "(Missing)" if pd.isna(value) else str(value)
        for value in counts.index
    ]

    values = [int(value) for value in counts.values]

    return {
        "labels": labels,
        "values": values,
        "total": int(sum(values)),
    }


def _build_numeric_distribution(series: pd.Series) -> dict[str, Any]:
    """Build a histogram from actual numeric values."""
    numeric = _numeric_series(series)

    if numeric.empty:
        return {"labels": [], "values": [], "total": 0}

    if numeric.nunique() == 1:
        return {
            "labels": [str(numeric.iloc[0])],
            "values": [int(len(numeric))],
            "total": int(len(numeric)),
        }

    bins = min(10, max(2, int(numeric.nunique())))
    grouped = pd.cut(numeric, bins=bins)
    counts = grouped.value_counts(sort=False)

    return {
        "labels": [str(interval) for interval in counts.index],
        "values": [int(value) for value in counts.values],
        "total": int(len(numeric)),
    }


def _build_column_profiles(
    dataframe: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Build chart data and basic statistics for every column."""
    profiles: list[dict[str, Any]] = []

    for column in dataframe.columns:
        series = dataframe[column]
        non_null = series.dropna()
        is_numeric = _is_numeric_column(series)

        profile: dict[str, Any] = {
            "name": str(column),
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_percentage": (
                round(float(series.isna().mean() * 100), 2)
                if len(series)
                else 0.0
            ),
            "unique_count": int(series.nunique(dropna=True)),
            "kind": "numeric" if is_numeric else "categorical",
            "chart_labels": [],
            "chart_values": [],
        }

        if is_numeric:
            values = _numeric_series(series)

            profile["chart_labels"] = _build_numeric_distribution(
                values
            )["labels"]
            profile["chart_values"] = _build_numeric_distribution(
                values
            )["values"]

            profile["statistics"] = {
                "count": int(len(values)),
                "minimum": _safe_float(values.min()) if not values.empty else None,
                "maximum": _safe_float(values.max()) if not values.empty else None,
                "mean": _safe_float(values.mean()) if not values.empty else None,
                "median": _safe_float(values.median()) if not values.empty else None,
                "standard_deviation": (
                    _safe_float(values.std())
                    if len(values) > 1
                    else 0.0 if len(values) == 1 else None
                ),
            }
        else:
            counts = non_null.astype(str).value_counts()
            top = counts.head(12)

            labels = [str(value) for value in top.index]
            chart_values = [int(value) for value in top.values]

            remaining = int(counts.iloc[12:].sum())

            if remaining:
                labels.append("Other")
                chart_values.append(remaining)

            if series.isna().any():
                labels.append("(Missing)")
                chart_values.append(int(series.isna().sum()))

            profile["chart_labels"] = labels
            profile["chart_values"] = chart_values

        profiles.append(profile)

    return profiles


def _build_dataset_overview(
    dataframe: pd.DataFrame,
    profiles: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create an overall summary of the selected dataset."""
    numeric_columns = [
        item["name"] for item in profiles
        if item["kind"] == "numeric"
    ]
    categorical_columns = [
        item["name"] for item in profiles
        if item["kind"] == "categorical"
    ]

    total_cells = int(dataframe.shape[0] * dataframe.shape[1])
    missing_cells = int(dataframe.isna().sum().sum())

    return {
        "total_rows": int(dataframe.shape[0]),
        "total_columns": int(dataframe.shape[1]),
        "numeric_columns": int(len(numeric_columns)),
        "categorical_columns": int(len(categorical_columns)),
        "missing_cells": missing_cells,
        "missing_percentage": (
            round(missing_cells / total_cells * 100, 2)
            if total_cells
            else 0.0
        ),
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "numeric_column_names": numeric_columns,
        "categorical_column_names": categorical_columns,
    }


def _build_numeric_summary(
    dataframe: pd.DataFrame,
    profiles: list[dict[str, Any]],
) -> dict[str, Any]:
    """Collect numeric statistics for all detected numeric columns."""
    summary: dict[str, Any] = {}

    for profile in profiles:
        if profile["kind"] != "numeric":
            continue

        summary[profile["name"]] = profile.get("statistics", {})

    return {
        "available": bool(summary),
        "columns": summary,
    }


def _build_correlation(
    dataframe: pd.DataFrame,
    profiles: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a real Pearson correlation matrix for numeric columns."""
    numeric_names = [
        profile["name"]
        for profile in profiles
        if profile["kind"] == "numeric"
    ]

    if len(numeric_names) < 2:
        return {
            "available": False,
            "reason": "At least two numeric columns are required.",
            "labels": [],
            "values": [],
            "omitted_columns": [],
        }

    numeric_frame = pd.DataFrame({
        name: _numeric_series(dataframe[name]).reindex(dataframe.index)
        for name in numeric_names
    })

    variances = numeric_frame.var().fillna(0).sort_values(
        ascending=False
    )
    selected_names = list(variances.index[:MAX_CORRELATION_COLUMNS])
    omitted_names = [
        name for name in numeric_names if name not in selected_names
    ]

    correlation = numeric_frame[selected_names].corr(
        method="pearson"
    ).fillna(0)

    return {
        "available": True,
        "method": "pearson",
        "labels": [str(name) for name in correlation.columns],
        "values": [
            [
                round(float(value), 4)
                for value in row
            ]
            for row in correlation.to_numpy()
        ],
        "omitted_columns": [str(name) for name in omitted_names],
        "note": (
            "Correlation shows statistical relationships, "
            "not proof of cause and effect."
        ),
    }


def _build_feature_importance(
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Return real feature importance when supported by the model."""
    model = bundle.get("model")
    feature_names = bundle.get("feature_names", [])

    importances = getattr(model, "feature_importances_", None)

    if importances is None:
        return {
            "available": False,
            "reason": (
                "This model does not provide standard feature importance."
            ),
            "items": [],
        }

    if len(feature_names) != len(importances):
        return {
            "available": False,
            "reason": "Feature names and importance values do not match.",
            "items": [],
        }

    items = [
        {
            "feature": str(name),
            "importance": float(value),
        }
        for name, value in zip(feature_names, importances)
    ]

    items.sort(
        key=lambda item: item["importance"],
        reverse=True,
    )

    return {
        "available": True,
        "reason": None,
        "items": items[:15],
    }


def analyze_dataset_file(
    file_path: str | Path,
    label_column: str | None = None,
    model_output: str | Path | None = None,
    report_output: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Load a dataset and run classification or anomaly detection.

    Labeled datasets receive classification analytics.
    Unlabeled datasets receive anomaly detection analytics.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file does not exist: {path}"
        )

    dataframe = load_dataset(path)

    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError(
            "The selected dataset is empty or could not be loaded"
        )

    dataframe.columns = [
        str(column).strip() for column in dataframe.columns
    ]

    chosen_label = (
        label_column.strip()
        if isinstance(label_column, str) and label_column.strip()
        else None
    )

    if chosen_label:
        if chosen_label not in dataframe.columns:
            raise ValueError(
                f"Requested label column '{chosen_label}' was not found. "
                f"Available columns: {list(dataframe.columns)}"
            )
    else:
        detected = detect_label_column(dataframe)

        if detected in dataframe.columns:
            chosen_label = detected

    result = run_ml_pipeline(
        dataframe=dataframe,
        label_column=chosen_label,
        model_output=model_output,
        test_size=test_size,
        random_state=random_state,
    )

    bundle = result["bundle"]

    column_profiles = _build_column_profiles(dataframe)

    summary: dict[str, Any] = {
        "source_file": str(path.resolve()),
        "dataset_name": path.name,
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "column_names": [
            str(column) for column in dataframe.columns
        ],
        "task": result["task"],
        "label_column": chosen_label,
        "feature_columns": list(result["feature_columns"]),
        "test_rows": int(result["test_rows"]),
        "constant_features_removed": result.get(
            "constant_features_removed", []
        ),
        "constant_features_removed_count": result.get(
        "constant_features_removed_count", 0
        ),
        "dataset_overview": _build_dataset_overview(
            dataframe, column_profiles
        ),
        "column_profiles": column_profiles,
        "numeric_summary": _build_numeric_summary(
            dataframe, column_profiles
        ),
        "correlation": _build_correlation(
            dataframe, column_profiles
        ),
        "feature_importance": _build_feature_importance(bundle),
    }

    if result["task"] == "classification":
        summary["class_distribution"] = _build_distribution(
            dataframe[chosen_label]
        )
        summary["metrics"] = result["metrics"]

    else:
        predictions = result["test_predictions"]

        summary["anomaly_counts"] = {
            str(key): int(value)
            for key, value in predictions["predicted_label"]
            .value_counts()
            .items()
        }

        summary["anomaly_distribution"] = _build_distribution(
            predictions["predicted_label"]
        )

        summary["anomaly_score_distribution"] = (
            _build_numeric_distribution(
                predictions["anomaly_score"]
            )
        )

        summary["anomaly_note"] = (
            "These are model predictions, not confirmed attacks. "
            "Ground-truth labels are not available."
        )

    if report_output is not None:
        report_path = Path(report_output)
        report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path.write_text(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        summary["report_path"] = str(report_path)

    result["summary"] = summary

    return result