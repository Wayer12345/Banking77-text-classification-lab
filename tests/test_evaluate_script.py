"""Tests for scripts/evaluate.py orchestration logic.

Covers load_label_mapping, save_evaluation_artifacts, and run_evaluation.
No real model downloads or HF Trainer runs are performed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate import load_label_mapping, run_evaluation, save_evaluation_artifacts

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(tmp_path: Path) -> dict[str, Any]:
    """Build a minimal valid config dict pointing at tmp_path files."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    test_csv = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "text": [
                "What is my savings account balance?",
                "When will my replacement card arrive?",
                "Why was I charged this international transfer fee?",
            ],
            "category": ["balance", "card_arrival", "transfer_fee"],
            "label_id": [0, 1, 2],
        }
    ).to_csv(test_csv, index=False)

    label_mapping = tmp_path / "label_mapping.json"
    label_mapping.write_text(
        json.dumps({"balance": 0, "card_arrival": 1, "transfer_fee": 2}), encoding="utf-8"
    )

    report_dir = tmp_path / "reports"

    return {
        "project": {"random_seed": 42},
        "model": {"name": "distilbert-base-uncased", "max_length": 128},
        "training": {"output_dir": str(model_dir)},
        "data": {
            "test_path": str(test_csv),
            "label_mapping_path": str(label_mapping),
            "text_column": "text",
            "label_id_column": "label_id",
        },
        "evaluation": {
            "model_dir": str(model_dir),
            "report_dir": str(report_dir),
            "per_device_eval_batch_size": 8,
        },
    }


# ---------------------------------------------------------------------------
# load_label_mapping
# ---------------------------------------------------------------------------


def test_load_label_mapping_success(tmp_path: Path) -> None:
    mapping_file = tmp_path / "label_mapping.json"
    mapping_file.write_text(
        json.dumps({"balance": 0, "card_arrival": 1, "transfer_fee": 2}), encoding="utf-8"
    )

    result = load_label_mapping(mapping_file)

    assert result == {"balance": 0, "card_arrival": 1, "transfer_fee": 2}


def test_load_label_mapping_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_label_mapping(tmp_path / "nonexistent.json")


def test_load_label_mapping_empty_mapping(tmp_path: Path) -> None:
    mapping_file = tmp_path / "label_mapping.json"
    mapping_file.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        load_label_mapping(mapping_file)


def test_load_label_mapping_non_contiguous_ids(tmp_path: Path) -> None:
    mapping_file = tmp_path / "label_mapping.json"
    mapping_file.write_text(json.dumps({"balance": 0, "card_arrival": 2}), encoding="utf-8")

    with pytest.raises(ValueError, match="contiguous"):
        load_label_mapping(mapping_file)


# ---------------------------------------------------------------------------
# save_evaluation_artifacts
# ---------------------------------------------------------------------------


def test_save_evaluation_artifacts(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"

    metrics = {"accuracy": 0.95, "f1_macro": 0.94, "f1_weighted": 0.95}
    predictions_df = pd.DataFrame(
        {
            "text": ["text 1", "text 2"],
            "true_label_id": [0, 1],
            "true_label": ["balance", "card_arrival"],
            "predicted_label_id": [0, 1],
            "predicted_label": ["balance", "card_arrival"],
            "confidence": [0.9, 0.8],
            "correct": [True, True],
        }
    )
    classification_report = {
        "balance": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 1},
        "card_arrival": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 1},
        "accuracy": 1.0,
    }

    save_evaluation_artifacts(report_dir, metrics, predictions_df, classification_report)

    assert (report_dir / "metrics.json").exists()
    assert (report_dir / "predictions.csv").exists()
    assert (report_dir / "classification_report.json").exists()

    saved_metrics = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["accuracy"] == pytest.approx(0.95)
    assert saved_metrics["f1_macro"] == pytest.approx(0.94)

    saved_predictions = pd.read_csv(report_dir / "predictions.csv")
    assert list(saved_predictions.columns) == [
        "text",
        "true_label_id",
        "true_label",
        "predicted_label_id",
        "predicted_label",
        "confidence",
        "correct",
    ]
    assert len(saved_predictions) == 2

    saved_report = json.loads(
        (report_dir / "classification_report.json").read_text(encoding="utf-8")
    )
    assert "balance" in saved_report
    assert saved_report["accuracy"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# run_evaluation — path validation
# ---------------------------------------------------------------------------


def test_run_evaluation_missing_model_dir(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config["evaluation"]["model_dir"] = str(tmp_path / "nonexistent_model")

    with pytest.raises(FileNotFoundError, match="Model directory"):
        run_evaluation(config)


def test_run_evaluation_missing_test_file(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config["data"]["test_path"] = str(tmp_path / "nonexistent_test.csv")

    with pytest.raises(FileNotFoundError, match="Test data"):
        run_evaluation(config)


def test_run_evaluation_missing_label_mapping(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config["data"]["label_mapping_path"] = str(tmp_path / "nonexistent_mapping.json")

    with pytest.raises(FileNotFoundError, match="Label mapping"):
        run_evaluation(config)


# ---------------------------------------------------------------------------
# run_evaluation — smoke test with monkeypatch
# ---------------------------------------------------------------------------


def test_run_evaluation_smoke_with_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path)

    # --- Fake tokenizer ---
    fake_tokenizer = MagicMock()

    # --- Fake model ---
    fake_model = MagicMock()

    # --- Fake tokenize_dataframe output ---
    # Needs __len__ so Trainer / our code can call len() on it.
    fake_dataset = MagicMock()
    fake_dataset.__len__ = MagicMock(return_value=3)

    # --- Fake Trainer ---
    fake_prediction_output = MagicMock()
    fake_prediction_output.predictions = np.array(
        [
            [3.0, 1.0, 0.0],  # argmax → 0 (balance), true=0 ✓
            [0.0, 3.0, 1.0],  # argmax → 1 (card_arrival), true=1 ✓
            [0.0, 1.0, 3.0],  # argmax → 2 (transfer_fee), true=2 ✓
        ]
    )
    fake_prediction_output.label_ids = np.array([0, 1, 2])

    class FakeTrainer:
        def __init__(self, model: Any, args: Any, data_collator: Any) -> None:
            pass

        def predict(self, dataset: Any) -> Any:
            return fake_prediction_output

    # HF classes are imported inside transferlab.inference.loader, so patch there.
    monkeypatch.setattr(
        "transferlab.inference.loader.AutoTokenizer.from_pretrained",
        lambda *a, **kw: fake_tokenizer,
    )
    monkeypatch.setattr(
        "transferlab.inference.loader.AutoModelForSequenceClassification.from_pretrained",
        lambda *a, **kw: fake_model,
    )
    monkeypatch.setattr("transferlab.inference.loader.Trainer", FakeTrainer)
    monkeypatch.setattr(
        "scripts.evaluate.tokenize_dataframe",
        lambda **kw: fake_dataset,
    )

    # --- Run ---
    metrics = run_evaluation(config)

    # --- Verify metrics ---
    assert isinstance(metrics, dict)
    assert metrics.get("accuracy") == pytest.approx(1.0)

    # --- Verify artifacts ---
    report_dir = Path(config["evaluation"]["report_dir"])
    assert report_dir.is_dir()
    assert (report_dir / "metrics.json").exists()
    assert (report_dir / "predictions.csv").exists()
    assert (report_dir / "classification_report.json").exists()

    # --- Verify predictions.csv columns and content ---
    preds = pd.read_csv(report_dir / "predictions.csv")
    expected_columns = {
        "text",
        "true_label_id",
        "true_label",
        "predicted_label_id",
        "predicted_label",
        "confidence",
        "correct",
    }
    assert expected_columns.issubset(set(preds.columns))
    assert len(preds) == 3
    assert all(preds["correct"])
