from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import pandas as pd


LABEL_CANDIDATES = {
    "label", "class", "target", "attack", "attack_type",
    "category", "traffic_label", " Label "
}


@dataclass
class ValidationReport:
    rows: int
    columns: int
    duplicate_rows: int
    total_missing_cells: int
    missing_by_column: dict[str, int]
    numeric_columns: list[str]
    categorical_columns: list[str]
    label_column: str | None
    label_classes: dict[str, int]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_label_column(columns) -> str | None:
    normalized = {str(col).strip().lower(): str(col) for col in columns}
    for candidate in LABEL_CANDIDATES:
        key = candidate.strip().lower()
        if key in normalized:
            return normalized[key]
    return None


def validate_dataframe(dataframe: pd.DataFrame) -> ValidationReport:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if dataframe.empty:
        raise ValueError("Dataset is empty.")
    if len(dataframe.columns) == 0:
        raise ValueError("Dataset has no columns.")

    df = dataframe.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if len(set(df.columns)) != len(df.columns):
        raise ValueError("Duplicate column names found after trimming spaces.")

    missing = df.isna().sum()
    label_column = detect_label_column(df.columns)
    numeric_columns = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [c for c in df.columns if c not in numeric_columns]

    label_classes = {}
    if label_column:
        label_classes = {
            str(k): int(v)
            for k, v in df[label_column].astype("string").fillna("<MISSING>").value_counts().items()
        }

    warnings = []
    if label_column is None:
        warnings.append(
            "No label column detected. Use an unsupervised anomaly-detection workflow; "
            "do not report classification accuracy without ground-truth labels."
        )
    if int(missing.sum()) > 0:
        warnings.append("Missing values exist. Apply imputation or a documented cleaning policy.")
    if int(df.duplicated().sum()) > 0:
        warnings.append("Duplicate rows exist. Review them before training.")
    if not numeric_columns:
        warnings.append("No numeric columns found. Check whether numeric values were imported as text.")

    return ValidationReport(
        rows=int(len(df)),
        columns=int(len(df.columns)),
        duplicate_rows=int(df.duplicated().sum()),
        total_missing_cells=int(missing.sum()),
        missing_by_column={str(k): int(v) for k, v in missing.items() if int(v) > 0},
        numeric_columns=[str(x) for x in numeric_columns],
        categorical_columns=[str(x) for x in categorical_columns],
        label_column=label_column,
        label_classes=label_classes,
        warnings=warnings,
    )


def validate_file(file_path: str, chunksize: int = 100_000) -> dict[str, Any]:
    """Validate a CSV file incrementally without loading the entire file at once.

    Excel and JSON are loaded with pandas and may require more memory.
    """
    from pathlib import Path

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".csv":
        if path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        elif path.suffix.lower() == ".json":
            try:
                df = pd.read_json(path, lines=True)
            except ValueError:
                df = pd.read_json(path)
        else:
            raise ValueError("Supported formats: CSV, XLSX, XLS, JSON.")
        return validate_dataframe(df).to_dict()

    total_rows = 0
    duplicate_rows = 0
    missing_counts = None
    numeric_columns = None
    categorical_columns = None
    label_column = None
    label_counts: dict[str, int] = {}

    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        chunk.columns = [str(c).strip() for c in chunk.columns]
        total_rows += len(chunk)
        duplicate_rows += int(chunk.duplicated().sum())
        current_missing = chunk.isna().sum()
        if missing_counts is None:
            missing_counts = current_missing
            numeric_columns = chunk.select_dtypes(include=["number", "bool"]).columns.tolist()
            categorical_columns = [c for c in chunk.columns if c not in numeric_columns]
            label_column = detect_label_column(chunk.columns)
        else:
            missing_counts = missing_counts.add(current_missing, fill_value=0)
        if label_column:
            counts = chunk[label_column].astype("string").fillna("<MISSING>").value_counts()
            for key, value in counts.items():
                label_counts[str(key)] = label_counts.get(str(key), 0) + int(value)

    if total_rows == 0:
        raise ValueError("Dataset is empty.")

    missing_counts = missing_counts.fillna(0).astype(int)
    warnings = []
    if label_column is None:
        warnings.append("No label column detected; use unsupervised analysis.")
    if int(missing_counts.sum()) > 0:
        warnings.append("Missing values exist; review the missing-value report.")
    if duplicate_rows > 0:
        warnings.append("Duplicate rows were found within individual chunks; cross-chunk duplicates are not counted.")

    return {
        "rows": total_rows,
        "columns": len(missing_counts),
        "duplicate_rows_within_chunks": duplicate_rows,
        "total_missing_cells": int(missing_counts.sum()),
        "missing_by_column": {str(k): int(v) for k, v in missing_counts.items() if int(v) > 0},
        "numeric_columns": [str(x) for x in (numeric_columns or [])],
        "categorical_columns": [str(x) for x in (categorical_columns or [])],
        "label_column": label_column,
        "label_classes": label_counts,
        "warnings": warnings,
    }
