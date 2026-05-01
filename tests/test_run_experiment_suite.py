"""Tests for scripts/run_experiment_suite.py orchestration logic.

Covers collect_experiment_summary, run_single_experiment, and
run_experiment_suite. No real training, evaluation, calibration, or
robustness runs are performed — all ML stage functions are monkeypatched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

from scripts.run_experiment_suite import (
    collect_experiment_summary,
    run_experiment_suite,
    run_single_experiment,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_config(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(config), encoding="utf-8")


def _make_minimal_config(tmp_path: Path) -> dict[str, Any]:
    """Build a minimal config dict with all paths rooted at tmp_path."""
    return {
        "strategy": {"name": "frozen_encoder"},
        "training": {"output_dir": str(tmp_path / "models" / "frozen_encoder")},
        "evaluation": {"report_dir": str(tmp_path / "reports" / "frozen_encoder")},
        "calibration": {"calibrator_dir": str(tmp_path / "calibrators" / "frozen_encoder")},
        "logging": {"level": "WARNING"},
    }


# ---------------------------------------------------------------------------
# collect_experiment_summary — artifacts present
# ---------------------------------------------------------------------------


def test_collect_experiment_summary_with_existing_artifacts(tmp_path: Path) -> None:
    config = _make_minimal_config(tmp_path)
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, config)

    model_dir = Path(config["training"]["output_dir"])
    report_dir = Path(config["evaluation"]["report_dir"])
    robustness_dir = report_dir / "robustness"

    _write_json(
        model_dir / "strategy_summary.json",
        {
            "strategy": "frozen_encoder",
            "trainable_params": 10,
            "total_params": 100,
            "trainable_ratio": 0.1,
        },
    )
    _write_json(
        report_dir / "metrics.json",
        {"accuracy": 0.8, "f1_macro": 0.75, "f1_weighted": 0.78},
    )
    _write_json(
        report_dir / "calibration_metrics.json",
        {
            "temperature": 1.2,
            "before": {"ece": 0.2, "mce": 0.3},
            "after": {"ece": 0.1, "mce": 0.2},
        },
    )
    _write_json(
        robustness_dir / "robustness_report.json",
        {
            "metrics_by_noise": {
                "clean": {"accuracy_all": 0.8, "abstention_rate": 0.1},
                "typos": {"accuracy_all": 0.7, "abstention_rate": 0.2},
            }
        },
    )

    result = collect_experiment_summary(config_path)

    assert result["strategy"] == "frozen_encoder"
    assert result["trainable_ratio"] == pytest.approx(0.1)
    assert result["accuracy"] == pytest.approx(0.8)
    assert result["ece_before"] == pytest.approx(0.2)
    assert result["ece_after"] == pytest.approx(0.1)
    assert result["clean_accuracy_all"] == pytest.approx(0.8)
    assert result["typos_accuracy_all"] == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# collect_experiment_summary — missing artifacts
# ---------------------------------------------------------------------------


def test_collect_experiment_summary_missing_artifacts_does_not_fail(
    tmp_path: Path,
) -> None:
    config = _make_minimal_config(tmp_path)
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, config)

    # No artifact files created.
    result = collect_experiment_summary(config_path)

    assert result["strategy"] == "frozen_encoder"
    assert result["trainable_params"] is None
    assert result["accuracy"] is None
    assert result["ece_before"] is None
    assert result["clean_accuracy_all"] is None
    assert result["typos_abstention_rate"] is None


# ---------------------------------------------------------------------------
# run_single_experiment — all stages called
# ---------------------------------------------------------------------------


def test_run_single_experiment_calls_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_minimal_config(tmp_path)

    mock_train = MagicMock()
    mock_evaluate = MagicMock()
    mock_error_analysis = MagicMock()
    mock_calibrate = MagicMock()
    mock_robustness = MagicMock()
    mock_collect = MagicMock(return_value={"strategy": "x", "status": "success"})

    monkeypatch.setattr("scripts.run_experiment_suite.load_yaml_config", lambda _: config)
    monkeypatch.setattr("scripts.run_experiment_suite.setup_logging", MagicMock())
    monkeypatch.setattr("scripts.run_experiment_suite.run_training", mock_train)
    monkeypatch.setattr("scripts.run_experiment_suite.run_evaluation", mock_evaluate)
    monkeypatch.setattr("scripts.run_experiment_suite.run_error_analysis", mock_error_analysis)
    monkeypatch.setattr("scripts.run_experiment_suite.run_calibration", mock_calibrate)
    monkeypatch.setattr("scripts.run_experiment_suite.run_robustness_evaluation", mock_robustness)
    monkeypatch.setattr("scripts.run_experiment_suite.collect_experiment_summary", mock_collect)

    result = run_single_experiment(config_path=tmp_path / "config.yaml")

    mock_train.assert_called_once_with(config)
    mock_evaluate.assert_called_once_with(config)
    mock_error_analysis.assert_called_once_with(config)
    mock_calibrate.assert_called_once_with(config)
    mock_robustness.assert_called_once_with(config)
    assert result["status"] == "success"


# ---------------------------------------------------------------------------
# run_single_experiment — skips respected
# ---------------------------------------------------------------------------


def test_run_single_experiment_respects_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_minimal_config(tmp_path)

    mock_train = MagicMock()
    mock_evaluate = MagicMock()
    mock_error_analysis = MagicMock()
    mock_calibrate = MagicMock()
    mock_robustness = MagicMock()

    monkeypatch.setattr("scripts.run_experiment_suite.load_yaml_config", lambda _: config)
    monkeypatch.setattr("scripts.run_experiment_suite.setup_logging", MagicMock())
    monkeypatch.setattr("scripts.run_experiment_suite.run_training", mock_train)
    monkeypatch.setattr("scripts.run_experiment_suite.run_evaluation", mock_evaluate)
    monkeypatch.setattr("scripts.run_experiment_suite.run_error_analysis", mock_error_analysis)
    monkeypatch.setattr("scripts.run_experiment_suite.run_calibration", mock_calibrate)
    monkeypatch.setattr("scripts.run_experiment_suite.run_robustness_evaluation", mock_robustness)
    monkeypatch.setattr(
        "scripts.run_experiment_suite.collect_experiment_summary",
        MagicMock(return_value={"status": "success"}),
    )

    run_single_experiment(
        config_path=tmp_path / "config.yaml",
        skip_train=True,
        skip_calibrate=True,
    )

    mock_train.assert_not_called()
    mock_calibrate.assert_not_called()
    mock_evaluate.assert_called_once()
    mock_error_analysis.assert_called_once()
    mock_robustness.assert_called_once()


# ---------------------------------------------------------------------------
# run_experiment_suite — happy path
# ---------------------------------------------------------------------------


def test_run_experiment_suite_writes_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = [
        str(tmp_path / "cfg_a.yaml"),
        str(tmp_path / "cfg_b.yaml"),
        str(tmp_path / "cfg_c.yaml"),
    ]
    summary_path = tmp_path / "summary.csv"

    def _fake_run(config_path: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"config_path": str(config_path), "strategy": "x", "status": "success"}

    monkeypatch.setattr("scripts.run_experiment_suite.run_single_experiment", _fake_run)

    df = run_experiment_suite(configs, summary_path=summary_path)

    assert len(df) == len(configs)
    assert summary_path.exists()

    saved = pd.read_csv(summary_path)
    assert "status" in saved.columns
    assert (saved["status"] == "success").all()


# ---------------------------------------------------------------------------
# run_experiment_suite — continue on error
# ---------------------------------------------------------------------------


def test_run_experiment_suite_continues_on_error_when_stop_on_error_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_a = str(tmp_path / "cfg_a.yaml")
    cfg_b = str(tmp_path / "cfg_b.yaml")
    summary_path = tmp_path / "summary.csv"

    call_count = 0

    def _fake_run(config_path: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("boom")
        return {"config_path": str(config_path), "strategy": "y", "status": "success"}

    monkeypatch.setattr("scripts.run_experiment_suite.run_single_experiment", _fake_run)
    # collect_experiment_summary is called as fallback when run_single_experiment fails
    monkeypatch.setattr(
        "scripts.run_experiment_suite.collect_experiment_summary",
        MagicMock(return_value={"config_path": cfg_a}),
    )

    df = run_experiment_suite([cfg_a, cfg_b], summary_path=summary_path, stop_on_error=False)

    assert len(df) == 2
    assert df.iloc[0]["status"] == "failed"
    assert "boom" in str(df.iloc[0]["error_message"])
    assert df.iloc[1]["status"] == "success"


# ---------------------------------------------------------------------------
# run_experiment_suite — stop on error
# ---------------------------------------------------------------------------


def test_run_experiment_suite_raises_when_stop_on_error_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary_path = tmp_path / "summary.csv"

    monkeypatch.setattr(
        "scripts.run_experiment_suite.run_single_experiment",
        MagicMock(side_effect=RuntimeError("hard fail")),
    )

    with pytest.raises(RuntimeError, match="hard fail"):
        run_experiment_suite(
            [str(tmp_path / "cfg.yaml")],
            summary_path=summary_path,
            stop_on_error=True,
        )
