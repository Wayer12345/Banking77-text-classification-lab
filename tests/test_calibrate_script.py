"""Tests for scripts/calibrate.py — orchestration layer only.

Covers save_calibration_artifacts and the run_calibration pipeline
without loading real models or running a real Trainer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts.calibrate import run_calibration, save_calibration_artifacts

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_config(
    tmp_path: Path,
    *,
    model_dir: Path | None = None,
    val_path: Path | None = None,
    calibrator_dir: Path | None = None,
    report_dir: Path | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    return {
        "model": {"max_length": 512},
        "data": {
            "val_path": str(val_path or tmp_path / "val.csv"),
            "text_column": "text",
            "label_id_column": "label_id",
        },
        "calibration": {
            "model_dir": str(model_dir or tmp_path / "model_dir"),
            "calibrator_dir": str(calibrator_dir or tmp_path / "calibrators"),
            "report_dir": str(report_dir or tmp_path / "reports"),
            "n_bins": n_bins,
            "per_device_eval_batch_size": 2,
        },
        "logging": {"level": "INFO"},
    }


def _write_val_csv(path: Path) -> None:
    df = pd.DataFrame(
        {
            "text": [
                "What is my checking account balance?",
                "When will my replacement card arrive?",
                "Explain this fee on my wire transfer statement.",
            ],
            "category": ["balance", "card_arrival", "transfer_fee"],
            "label_id": [0, 1, 2],
        }
    )
    df.to_csv(path, index=False)


class _FakePredictionOutput:
    predictions = np.array([[3.0, 1.0, 0.0], [0.0, 3.0, 1.0], [0.0, 1.0, 3.0]], dtype=np.float32)
    label_ids = np.array([0, 1, 2], dtype=np.int64)


class _FakeTrainer:
    def __init__(self, **kwargs: Any) -> None:
        pass

    def predict(self, dataset: Any) -> _FakePredictionOutput:
        return _FakePredictionOutput()


def _apply_smoke_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch all heavy dependencies for smoke tests."""
    # HF classes are imported inside transferlab.inference.loader, so patch there.
    monkeypatch.setattr(
        "transferlab.inference.loader.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        "transferlab.inference.loader.AutoModelForSequenceClassification.from_pretrained",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        "scripts.calibrate.tokenize_dataframe",
        lambda **kwargs: [],
    )
    monkeypatch.setattr("transferlab.inference.loader.Trainer", _FakeTrainer)


# ---------------------------------------------------------------------------
# test_save_calibration_artifacts
# ---------------------------------------------------------------------------


def test_save_calibration_artifacts(tmp_path: Path) -> None:
    calibrator_dir = tmp_path / "calibrator_dir"
    report_dir = tmp_path / "report_dir"

    temperature = 1.5
    calibration_report: dict[str, Any] = {
        "temperature": 1.5,
        "before": {"ece": 0.2, "accuracy": 0.8},
        "after": {"ece": 0.1, "accuracy": 0.8},
    }
    bins_before = [
        {
            "bin_lower": 0.0,
            "bin_upper": 0.5,
            "count": 2,
            "accuracy": 0.5,
            "confidence": 0.4,
            "gap": 0.1,
        }
    ]
    bins_after = [
        {
            "bin_lower": 0.0,
            "bin_upper": 0.5,
            "count": 2,
            "accuracy": 0.6,
            "confidence": 0.55,
            "gap": 0.05,
        }
    ]

    save_calibration_artifacts(
        calibrator_dir=calibrator_dir,
        report_dir=report_dir,
        temperature=temperature,
        calibration_report=calibration_report,
        bins_before=bins_before,
        bins_after=bins_after,
    )

    temp_file = calibrator_dir / "temperature.json"
    metrics_file = report_dir / "calibration_metrics.json"
    bins_before_file = report_dir / "calibration_bins_before.json"
    bins_after_file = report_dir / "calibration_bins_after.json"

    assert temp_file.exists(), "temperature.json was not created"
    assert metrics_file.exists(), "calibration_metrics.json was not created"
    assert bins_before_file.exists(), "calibration_bins_before.json was not created"
    assert bins_after_file.exists(), "calibration_bins_after.json was not created"

    assert json.loads(temp_file.read_text()) == {"temperature": 1.5}

    metrics_data = json.loads(metrics_file.read_text())
    assert metrics_data["temperature"] == pytest.approx(1.5)
    assert metrics_data["before"]["ece"] == pytest.approx(0.2)
    assert metrics_data["after"]["ece"] == pytest.approx(0.1)

    loaded_before = json.loads(bins_before_file.read_text())
    assert len(loaded_before) == 1
    assert loaded_before[0]["count"] == 2
    assert loaded_before[0]["gap"] == pytest.approx(0.1)

    loaded_after = json.loads(bins_after_file.read_text())
    assert len(loaded_after) == 1
    assert loaded_after[0]["accuracy"] == pytest.approx(0.6)
    assert loaded_after[0]["gap"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# test_run_calibration_missing_model_dir
# ---------------------------------------------------------------------------


def test_run_calibration_missing_model_dir(tmp_path: Path) -> None:
    val_path = tmp_path / "val.csv"
    _write_val_csv(val_path)

    config = _make_config(
        tmp_path,
        model_dir=tmp_path / "nonexistent_model",
        val_path=val_path,
    )

    with pytest.raises(FileNotFoundError, match="Model directory not found"):
        run_calibration(config)


# ---------------------------------------------------------------------------
# test_run_calibration_missing_val_file
# ---------------------------------------------------------------------------


def test_run_calibration_missing_val_file(tmp_path: Path) -> None:
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()

    config = _make_config(
        tmp_path,
        model_dir=model_dir,
        val_path=tmp_path / "nonexistent.csv",
    )

    with pytest.raises(FileNotFoundError, match="Validation data not found"):
        run_calibration(config)


# ---------------------------------------------------------------------------
# test_run_calibration_invalid_n_bins
# ---------------------------------------------------------------------------


def test_run_calibration_invalid_n_bins(tmp_path: Path) -> None:
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    val_path = tmp_path / "val.csv"
    _write_val_csv(val_path)

    config = _make_config(
        tmp_path,
        model_dir=model_dir,
        val_path=val_path,
        n_bins=0,
    )

    with pytest.raises(ValueError, match="n_bins must be positive"):
        run_calibration(config)


# ---------------------------------------------------------------------------
# test_run_calibration_smoke_with_monkeypatch
# ---------------------------------------------------------------------------


def test_run_calibration_smoke_with_monkeypatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    val_path = tmp_path / "val.csv"
    _write_val_csv(val_path)
    calibrators_dir = tmp_path / "calibrators"
    reports_dir = tmp_path / "reports"

    config = _make_config(
        tmp_path,
        model_dir=model_dir,
        val_path=val_path,
        calibrator_dir=calibrators_dir,
        report_dir=reports_dir,
    )

    _apply_smoke_patches(monkeypatch)

    result = run_calibration(config)

    assert isinstance(result, dict), "run_calibration must return a dict"
    assert "temperature" in result
    assert "before" in result
    assert "after" in result

    assert (calibrators_dir / "temperature.json").exists()
    assert (reports_dir / "calibration_metrics.json").exists()
    assert (reports_dir / "calibration_bins_before.json").exists()
    assert (reports_dir / "calibration_bins_after.json").exists()


# ---------------------------------------------------------------------------
# test_run_calibration_uses_fallback_paths_if_calibration_section_missing
# ---------------------------------------------------------------------------


def test_run_calibration_uses_fallback_paths_if_calibration_section_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that run_calibration resolves model_dir from evaluation/training
    when the calibration section is absent from the config.

    calibrate.py falls back to evaluation.model_dir → training.output_dir.
    The default calibrator_dir is a relative path so we chdir into tmp_path
    to avoid writing outside the workspace.
    """
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    val_path = tmp_path / "val.csv"
    _write_val_csv(val_path)
    reports_dir = tmp_path / "reports"

    config: dict[str, Any] = {
        "model": {"max_length": 512},
        "data": {
            "val_path": str(val_path),
            "text_column": "text",
            "label_id_column": "label_id",
        },
        "training": {
            "output_dir": str(model_dir),
        },
        "evaluation": {
            "model_dir": str(model_dir),
            "report_dir": str(reports_dir),
        },
        "logging": {"level": "INFO"},
    }

    # calibrator_dir defaults to "artifacts/calibrators/default" (relative);
    # chdir ensures that path is created inside tmp_path.
    monkeypatch.chdir(tmp_path)
    _apply_smoke_patches(monkeypatch)

    result = run_calibration(config)

    assert isinstance(result, dict)
    assert "temperature" in result
    assert "before" in result
    assert "after" in result
