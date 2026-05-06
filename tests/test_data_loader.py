"""Unit tests for raw dataset loader."""

from pathlib import Path

import pandas as pd
import pytest

from transferlab.data.loader import load_raw_dataset


def test_load_raw_dataset_success(tmp_path: Path) -> None:
    csv_path = tmp_path / "dataset.csv"
    csv_path.write_text(
        "category,text\nbalance,What is my checking account balance?\n"
        "card_arrival,When will my new debit card be delivered?\n"
    )

    dataframe = load_raw_dataset(csv_path)

    assert isinstance(dataframe, pd.DataFrame)
    assert dataframe.shape == (2, 2)
    assert {"category", "text"}.issubset(dataframe.columns)


def test_load_raw_dataset_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_raw_dataset(missing_path)


def test_load_raw_dataset_empty_csv(tmp_path: Path) -> None:
    empty_csv_path = tmp_path / "empty.csv"
    empty_csv_path.write_text("")

    with pytest.raises(ValueError):
        load_raw_dataset(empty_csv_path)


def test_load_raw_dataset_missing_required_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "wrong_columns.csv"
    csv_path.write_text("title,body\nA,B\n")

    with pytest.raises(ValueError, match="Missing required columns"):
        load_raw_dataset(csv_path)


def test_load_raw_dataset_directory_instead_of_file(tmp_path: Path) -> None:
    with pytest.raises((FileNotFoundError, ValueError)):
        load_raw_dataset(tmp_path)


def test_load_raw_dataset_text_column_contains_only_nan(tmp_path: Path) -> None:
    csv_path = tmp_path / "text_nan.csv"
    csv_path.write_text("category,text\nbalance,\ncard_arrival,\n")

    with pytest.raises(ValueError, match="contains only NaN values"):
        load_raw_dataset(csv_path)


def test_load_raw_dataset_label_column_contains_only_nan(tmp_path: Path) -> None:
    csv_path = tmp_path / "label_nan.csv"
    csv_path.write_text("category,text\n,Customer query one\n,Customer query two\n")

    with pytest.raises(ValueError, match="contains only NaN values"):
        load_raw_dataset(csv_path)
