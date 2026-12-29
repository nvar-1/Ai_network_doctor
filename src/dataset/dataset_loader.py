from pathlib import Path
import pandas as pd

SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".json"}


def inspect_dataset(file_path, chunksize=50000):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    if path.suffix.lower() == ".csv":
        chunks = pd.read_csv(path, chunksize=chunksize)
        total_rows = 0
        columns = None
        preview = None

        for chunk in chunks:
            total_rows += len(chunk)
            if columns is None:
                columns = chunk.columns.tolist()
                preview = chunk.head(5)

        return {
            "file_name": path.name,
            "rows": total_rows,
            "columns": columns or [],
            "preview": preview,
        }

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_json(path)

    return {
        "file_name": path.name,
        "rows": len(df),
        "columns": df.columns.tolist(),
        "preview": df.head(5),
    }
    