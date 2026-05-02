"""Utilities for loading raw datasets from CSV files."""

from pathlib import Path

import pandas as pd


def load_raw_dataset(
    path: str | Path,
    text_column: str = "text",
    label_column: str = "category",
) -> pd.DataFrame:
    """Load a raw CSV dataset and validate required columns.

    Args:
        path: Path to the source CSV file.
        text_column: Name of the text column expected in the dataset.
        label_column: Name of the label/category column expected in the dataset.

    Returns:
        A pandas DataFrame with raw data as loaded from the CSV file.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If the CSV cannot be read, is empty, or required columns are missing.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset file was not found: '{csv_path}'.")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Path exists but is not a file: '{csv_path}'.")

    try:
        dataframe = pd.read_csv(csv_path)
    except Exception as error:  # noqa: BLE001
        raise ValueError(f"Failed to read CSV file '{csv_path}': {error}") from error

    if dataframe.empty:
        raise ValueError(f"CSV file '{csv_path}' is empty.")

    required_columns = {text_column, label_column}
    available_columns = list(dataframe.columns)
    missing_columns = sorted(required_columns - set(available_columns))

    if missing_columns:
        raise ValueError(
            "Missing required columns in dataset. "
            f"Missing: {missing_columns}. "
            f"Available: {available_columns}."
        )

    if bool(dataframe[text_column].isna().all()):
        raise ValueError(f"Column '{text_column}' contains only NaN values.")

    if bool(dataframe[label_column].isna().all()):
        raise ValueError(f"Column '{label_column}' contains only NaN values.")

    return dataframe
