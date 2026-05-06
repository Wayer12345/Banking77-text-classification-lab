"""Tests for scripts/evaluate_robustness.py as an orchestration layer.

Covers evaluate_noise_variant, save_robustness_artifacts, and
run_robustness_evaluation without loading any real model.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from scripts.evaluate_robustness import (
    evaluate_noise_variant,
    run_robustness_evaluation,
    save_robustness_artifacts,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PREDICT_RESULT_CARD_ARRIVAL: dict[str, Any] = {
    "label": "card_arrival",
    "raw_label": "card_arrival",
    "confidence": 0.9,
    "abstained": False,
    "probabilities": {"card_arrival": 0.9, "balance": 0.1},
}

_PREDICT_RESULT_ABSTAINED: dict[str, Any] = {
    "label": "abstained",
    "raw_label": "card_arrival",
    "confidence": 0.3,
    "abstained": True,
    "probabilities": {"card_arrival": 0.3, "balance": 0.7},
}

_EXPECTED_PREDICTIONS_COLUMNS = {
    "text",
    "original_text",
    "true_label",
    "true_label_id",
    "predicted_label",
    "raw_predicted_label",
    "confidence",
    "abstained",
    "correct",
    "noise_type",
}

_REQUIRED_METRICS = {"accuracy_all", "coverage", "abstention_rate"}


def _make_clean_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "When will my replacement card arrive?",
                "I still have not received my new debit card.",
                "Can you confirm delivery tracking for my card?",
            ],
            "category": ["card_arrival", "card_arrival", "card_arrival"],
            "label_id": [1, 1, 1],
        }
    )


class _CardArrivalPredictor:
    """Always predicts 'card_arrival' without abstaining."""

    def predict(self, text: str) -> dict[str, Any]:
        return _PREDICT_RESULT_CARD_ARRIVAL.copy()


class _AbstainPredictor:
    """Always abstains."""

    def predict(self, text: str) -> dict[str, Any]:
        return _PREDICT_RESULT_ABSTAINED.copy()


# ---------------------------------------------------------------------------
# 1. evaluate_noise_variant — success path
# ---------------------------------------------------------------------------


def test_evaluate_noise_variant_success_with_fake_predictor() -> None:
    df = _make_clean_dataframe()
    predictor = _CardArrivalPredictor()

    metrics, predictions_df = evaluate_noise_variant(
        predictor=predictor,  # type: ignore[arg-type]
        dataframe=df,
        noise_type="clean",
        text_column="text",
        label_column="category",
        label_id_column="label_id",
        random_seed=42,
        typo_probability=0.05,
        dropout_probability=0.1,
        max_words=50,
    )

    # Required keys present.
    assert _REQUIRED_METRICS.issubset(metrics.keys()), (
        f"Missing keys: {_REQUIRED_METRICS - metrics.keys()}"
    )

    # Predictions DataFrame columns correct.
    assert _EXPECTED_PREDICTIONS_COLUMNS.issubset(set(predictions_df.columns)), (
        f"Missing columns: {_EXPECTED_PREDICTIONS_COLUMNS - set(predictions_df.columns)}"
    )
    assert len(predictions_df) == len(df)

    # All rows predicted correctly → accuracy_all == 1.0
    assert metrics["accuracy_all"] == pytest.approx(1.0)

    # No abstentions → full coverage.
    assert metrics["coverage"] == pytest.approx(1.0)
    assert metrics["abstention_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 2. evaluate_noise_variant — all abstentions
# ---------------------------------------------------------------------------


def test_evaluate_noise_variant_handles_abstentions() -> None:
    df = _make_clean_dataframe()
    predictor = _AbstainPredictor()

    metrics, predictions_df = evaluate_noise_variant(
        predictor=predictor,  # type: ignore[arg-type]
        dataframe=df,
        noise_type="clean",
        text_column="text",
        label_column="category",
        label_id_column="label_id",
        random_seed=42,
        typo_probability=0.05,
        dropout_probability=0.1,
        max_words=50,
    )

    assert metrics["coverage"] == pytest.approx(0.0)
    assert metrics["abstention_rate"] == pytest.approx(1.0)
    assert math.isnan(metrics["accuracy_covered"]), (
        "accuracy_covered should be NaN when all predictions are abstained"
    )
    # Must not raise.
    assert len(predictions_df) == len(df)


# ---------------------------------------------------------------------------
# 3. save_robustness_artifacts
# ---------------------------------------------------------------------------


def test_save_robustness_artifacts(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports"

    report: dict[str, Any] = {
        "noise_types": ["clean"],
        "metrics_by_noise": {
            "clean": {"accuracy_all": 1.0, "coverage": 1.0, "abstention_rate": 0.0}
        },
        "relative_drop_vs_clean": {},
    }

    predictions_df = pd.DataFrame(
        {
            "text": ["When will my replacement card arrive?"],
            "true_label": ["card_arrival"],
            "predicted_label": ["card_arrival"],
            "correct": [True],
        }
    )
    predictions_by_noise: dict[str, pd.DataFrame] = {"clean": predictions_df}

    save_robustness_artifacts(
        report_dir=report_dir,
        report=report,
        predictions_by_noise=predictions_by_noise,
    )

    assert (report_dir / "robustness_report.json").exists()
    assert (report_dir / "predictions_clean.csv").exists()

    saved_report = json.loads((report_dir / "robustness_report.json").read_text())
    assert saved_report["metrics_by_noise"]["clean"]["accuracy_all"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. run_robustness_evaluation — missing test file
# ---------------------------------------------------------------------------


def test_run_robustness_evaluation_missing_test_file(tmp_path: Path) -> None:
    config: dict[str, Any] = {
        "data": {
            "test_path": str(tmp_path / "nonexistent.csv"),
            "text_column": "text",
            "label_column": "category",
            "label_id_column": "label_id",
        },
        "inference": {
            "model_dir": str(tmp_path / "model_dir"),
            "label_mapping_path": str(tmp_path / "label_mapping.json"),
            "abstention_threshold": 0.5,
            "max_length": 512,
        },
        "robustness": {
            "report_dir": str(tmp_path / "reports"),
            "noise_types": ["clean"],
            "random_seed": 42,
        },
    }

    with pytest.raises(FileNotFoundError):
        run_robustness_evaluation(config)


# ---------------------------------------------------------------------------
# 5. run_robustness_evaluation — smoke test with monkeypatched Predictor
# ---------------------------------------------------------------------------


class _FakePredictor:
    """Drop-in replacement for Predictor; requires no real model artefacts."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def predict(self, text: str) -> dict[str, Any]:
        return {
            "label": "card_arrival",
            "raw_label": "card_arrival",
            "confidence": 0.9,
            "abstained": False,
            "probabilities": {"card_arrival": 0.9, "balance": 0.1},
        }


def test_run_robustness_evaluation_smoke_with_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- Filesystem setup ---
    test_csv = tmp_path / "test.csv"
    pd.DataFrame(
        {
            "text": [
                "When will my replacement card arrive?",
                "I still have not received my new debit card.",
                "Why does my balance look wrong after my deposit?",
            ],
            "category": ["card_arrival", "card_arrival", "card_arrival"],
            "label_id": [1, 1, 1],
        }
    ).to_csv(test_csv, index=False)

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()

    label_mapping = tmp_path / "label_mapping.json"
    label_mapping.write_text(json.dumps({"card_arrival": 0, "balance": 1}))

    report_dir = tmp_path / "reports"

    config: dict[str, Any] = {
        "data": {
            "test_path": str(test_csv),
            "text_column": "text",
            "label_column": "category",
            "label_id_column": "label_id",
        },
        "inference": {
            "model_dir": str(model_dir),
            "label_mapping_path": str(label_mapping),
            "abstention_threshold": 0.5,
            "max_length": 512,
        },
        "robustness": {
            "report_dir": str(report_dir),
            "noise_types": ["clean", "typos"],
            "random_seed": 42,
        },
    }

    monkeypatch.setattr("scripts.evaluate_robustness.Predictor", _FakePredictor)

    report = run_robustness_evaluation(config)

    # Return value structure.
    assert "metrics_by_noise" in report
    assert "clean" in report["metrics_by_noise"]
    assert "typos" in report["metrics_by_noise"]

    # Artifacts on disk.
    assert (report_dir / "robustness_report.json").exists()
    assert (report_dir / "predictions_clean.csv").exists()
    assert (report_dir / "predictions_typos.csv").exists()

    # Sanity-check saved JSON matches the returned report.
    saved = json.loads((report_dir / "robustness_report.json").read_text())
    assert saved["metrics_by_noise"]["clean"]["accuracy_all"] == pytest.approx(
        report["metrics_by_noise"]["clean"]["accuracy_all"]
    )
