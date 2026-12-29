"""Dataset loading, validation, label detection and chunk iteration."""

from pathlib import Path
from typing import Iterator, Any

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}

LABEL_CANDIDATES = [
    "label",
    "class",
    "target",
    "attack",
    "attack_type",
    "category",
]


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names without changing dataset values."""
    df = df.copy()

    df.columns = [
        str(column).replace("\ufeff", "").strip()
        for column in df.columns
    ]

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names found: {duplicates}")

    return df


def validate_dataset_path(file_path: str | Path) -> Path:
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {path.suffix}. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    return path


def _detect_csv_encoding(path: Path) -> str:
    """Detect a compatible CSV encoding."""
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1"]

    with path.open("rb") as file:
        sample = file.read(200_000)

    for encoding in encodings:
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue

    return "latin1"


def _is_json_lines(path: Path) -> bool:
    """Check whether JSON appears to contain one object per line."""
    with path.open("r", encoding="utf-8-sig") as file:
        for line in file:
            line = line.strip()

            if line:
                return line.startswith("{")

    return False


def load_dataset(
    file_path: str | Path,
    nrows: int | None = None,
) -> pd.DataFrame:
    """
    Load CSV, Excel or JSON into a DataFrame.

    CSV supports nrows directly.
    JSON Lines supports nrows directly.
    Excel and regular JSON are loaded into memory.
    """

    path = validate_dataset_path(file_path)
    extension = path.suffix.lower()

    if nrows is not None and nrows < 0:
        raise ValueError("nrows cannot be negative")

    if extension == ".csv":
        encoding = _detect_csv_encoding(path)

        df = pd.read_csv(
            path,
            encoding=encoding,
            nrows=nrows,
            low_memory=False,
        )

    elif extension in {".xlsx", ".xls"}:
        df = pd.read_excel(path, nrows=nrows)

    elif extension == ".json":
        if _is_json_lines(path):
            df = pd.read_json(
                path,
                lines=True,
                nrows=nrows,
                encoding="utf-8",
            )
        else:
            df = pd.read_json(path)

            if nrows is not None:
                df = df.head(nrows)

    else:
        raise ValueError(f"Unsupported file type: {extension}")

    return clean_column_names(df)


def iter_dataset_chunks(
    file_path: str | Path,
    chunksize: int = 20_000,
) -> Iterator[pd.DataFrame]:
    """
    Iterate over dataset chunks.

    CSV and JSON Lines are streamed.
    Excel and regular JSON are loaded before chunking.
    """

    path = validate_dataset_path(file_path)

    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")

    extension = path.suffix.lower()

    if extension == ".csv":
        encoding = _detect_csv_encoding(path)

        reader = pd.read_csv(
            path,
            encoding=encoding,
            chunksize=chunksize,
            low_memory=False,
        )

        for chunk in reader:
            yield clean_column_names(chunk)

    elif extension == ".json" and _is_json_lines(path):
        reader = pd.read_json(
            path,
            lines=True,
            chunksize=chunksize,
            encoding="utf-8",
        )
        for chunk in reader:
            yield clean_column_names(chunk)

    else:
        dataframe = load_dataset(path)

        for start in range(0, len(dataframe), chunksize):
            chunk = dataframe.iloc[start:start + chunksize]
            yield clean_column_names(chunk)


def detect_label_column(
    df: pd.DataFrame,
    preferred_column: str | None = None,
) -> str | None:
    """Detect a likely label column using column names."""

    if df is None or len(df.columns) == 0:
        return None

    columns = list(df.columns)

    if preferred_column:
        preferred = str(preferred_column).strip().casefold()

        for column in columns:
            if str(column).strip().casefold() == preferred:
                return str(column)

    normalized = {
        str(column).strip().casefold().replace("-", "_"): str(column)
        for column in columns
    }

    for candidate in LABEL_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]

    compact = {
        str(column).strip().casefold().replace(" ", "_"): str(column)
        for column in columns
    }

    for candidate in LABEL_CANDIDATES:
        if candidate in compact:
            return compact[candidate]

    return None


def get_dataset_info(
    file_path: str | Path,
) -> dict[str, Any]:
    """
    Inspect a complete dataset using chunks where supported.

    Returns:
        File information
        Total row count
        Column names
        Label information
        First five rows
    """

    path = validate_dataset_path(file_path)

    total_rows = 0
    column_names: list[str] = []
    preview_frames: list[pd.DataFrame] = []
    preview_rows = 0

    for chunk in iter_dataset_chunks(path, chunksize=20_000):

        if not column_names:
            column_names = [str(column) for column in chunk.columns]

        total_rows += len(chunk)

        if preview_rows < 5:
            remaining = 5 - preview_rows
            preview_part = chunk.head(remaining)

            if not preview_part.empty:
                preview_frames.append(preview_part)
                preview_rows += len(preview_part)

    if preview_frames:
        preview = pd.concat(
            preview_frames,
            ignore_index=True,
        ).head(5)
    else:
        preview = pd.DataFrame(columns=column_names)

    # Detect the label using all column names, not only preview rows.
    columns_dataframe = pd.DataFrame(columns=column_names)
    label_column = detect_label_column(columns_dataframe)

    return {
        "file_path": str(path.resolve()),
        "file_name": path.name,
        "rows": total_rows,
        "columns": len(column_names),
        "column_names": column_names,
        "label_column": label_column,
        "has_label": label_column is not None,
        "preview": preview,
        "first_rows": preview,
    }
