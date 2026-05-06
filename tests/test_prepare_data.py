"""Integration-style tests for data preparation script orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from scripts.prepare_data import load_yaml_config, run_prepare_data


def _make_base_config(tmp_path: Path, raw_path: Path) -> dict[str, Any]:
    processed_dir = tmp_path / "data" / "processed"
    return {
        "project": {"random_seed": 42},
        "data": {
            "raw_path": str(raw_path),
            "text_column": "text",
            "label_column": "category",
            "label_mapping_path": str(processed_dir / "label_mapping.json"),
        },
        "output": {
            "train_path": str(processed_dir / "train.csv"),
            "val_path": str(processed_dir / "val.csv"),
            "test_path": str(processed_dir / "test.csv"),
        },
        "split": {
            "train_size": 0.6,
            "val_size": 0.2,
            "test_size": 0.2,
            "stratify": True,
            "random_seed": 42,
        },
        "preprocessing": {
            "drop_duplicates": True,
            "lowercase_labels": True,
        },
    }


def _write_banking77_like_csv(csv_path: Path) -> None:
    rows: list[dict[str, str]] = []
    categories = ("balance", "card_arrival", "transfer_fee")
    for category in categories:
        for idx in range(10):
            rows.append(
                {
                    "category": category,
                    "text": (
                        f"{category} customer query {idx}: this example sentence is long "
                        "enough for cleaning thresholds."
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def test_load_yaml_config_success(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    expected = {
        "project": {"random_seed": 7},
        "data": {"raw_path": "data/raw/banking77-text.csv"},
    }
    config_path.write_text(yaml.safe_dump(expected), encoding="utf-8")

    loaded = load_yaml_config(config_path)

    assert isinstance(loaded, dict)
    assert loaded["project"]["random_seed"] == 7
    assert loaded["data"]["raw_path"] == "data/raw/banking77-text.csv"


def test_load_yaml_config_missing_file(tmp_path: Path) -> None:
    missing_config = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_yaml_config(missing_config)


def test_load_yaml_config_empty_yaml(tmp_path: Path) -> None:
    empty_config = tmp_path / "empty.yaml"
    empty_config.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="is empty"):
        load_yaml_config(empty_config)


def test_run_prepare_data_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = raw_dir / "banking77-text.csv"
    _write_banking77_like_csv(raw_csv)

    config = _make_base_config(tmp_path=tmp_path, raw_path=raw_csv)
    run_prepare_data(config)

    train_path = Path(config["output"]["train_path"])
    val_path = Path(config["output"]["val_path"])
    test_path = Path(config["output"]["test_path"])
    label_mapping_path = Path(config["data"]["label_mapping_path"])

    assert train_path.exists()
    assert val_path.exists()
    assert test_path.exists()
    assert label_mapping_path.exists()

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    assert not train_df.empty
    assert not val_df.empty
    assert not test_df.empty

    required_columns = {"text", "category", "label_id"}
    assert required_columns.issubset(train_df.columns)
    assert required_columns.issubset(val_df.columns)
    assert required_columns.issubset(test_df.columns)

    with label_mapping_path.open("r", encoding="utf-8") as mapping_file:
        label_mapping = json.load(mapping_file)
    assert set(label_mapping.keys()) == {"balance", "card_arrival", "transfer_fee"}

    assert "Unnamed: 0" not in train_df.columns
    assert "Unnamed: 0" not in val_df.columns
    assert "Unnamed: 0" not in test_df.columns


def test_run_prepare_data_applies_cleaning(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = raw_dir / "banking77-text.csv"

    duplicate_text = "Urgent &amp; balance <b>ALERT</b> at https://example.com now."
    rows = [
        {"category": "BALANCE", "text": duplicate_text},
        {"category": "BALANCE", "text": duplicate_text},
        {
            "category": "BALANCE",
            "text": "Balance <div>updated</div> after transfer at https://bank.example/status page.",
        },
        {
            "category": "BALANCE",
            "text": "Statement export shows    pending charges across linked accounts today.",
        },
        {
            "category": "CARD_ARRIVAL",
            "text": " Team   ships \x00replacement   card\twith tracking details and SMS alerts. ",
        },
        {
            "category": "CARD_ARRIVAL",
            "text": "Agent says <b>signature</b> is required when the courier delivers the envelope.",
        },
        {
            "category": "CARD_ARRIVAL",
            "text": ("Customers queue at www.bank.example before branch closing on Friday."),
        },
        {
            "category": "TRANSFER_FEE",
            "text": "International wires <i>post</i> with fees listed at www.example.org this week.",
        },
        {
            "category": "TRANSFER_FEE",
            "text": "Fee schedules update after policy changes for overseas transfers today.",
        },
        {
            "category": "TRANSFER_FEE",
            "text": "Currency desks publish spreads after the central bank announcement.",
        },
    ]
    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    config = _make_base_config(tmp_path=tmp_path, raw_path=raw_csv)
    config["split"] = {
        "train_size": 0.5,
        "val_size": 0.25,
        "test_size": 0.25,
        "stratify": False,
        "random_seed": 42,
    }

    run_prepare_data(config)

    train_df = pd.read_csv(Path(config["output"]["train_path"]))
    val_df = pd.read_csv(Path(config["output"]["val_path"]))
    test_df = pd.read_csv(Path(config["output"]["test_path"]))
    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)

    assert set(combined["category"].unique()) == {"balance", "card_arrival", "transfer_fee"}

    all_text = " ".join(combined["text"].tolist())
    assert "http://" not in all_text
    assert "https://" not in all_text
    assert "www." not in all_text
    assert "<" not in all_text
    assert ">" not in all_text
    assert "\x00" not in all_text

    assert combined["text"].nunique() == len(combined)


def test_run_prepare_data_missing_required_config_key(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = raw_dir / "banking77-text.csv"
    _write_banking77_like_csv(raw_csv)

    config = _make_base_config(tmp_path=tmp_path, raw_path=raw_csv)
    del config["data"]["raw_path"]

    with pytest.raises((KeyError, ValueError)):
        run_prepare_data(config)


def test_run_prepare_data_missing_raw_file(tmp_path: Path) -> None:
    missing_raw = tmp_path / "data" / "raw" / "does-not-exist.csv"
    config = _make_base_config(tmp_path=tmp_path, raw_path=missing_raw)

    with pytest.raises(FileNotFoundError):
        run_prepare_data(config)
