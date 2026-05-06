"""Tests for scripts/run_dapt.py orchestration logic.

Covers run_dapt (file-not-found guards, smoke pipeline) and save_dapt_artifacts.
No real MLM training, model downloads, or tokenizer downloads are performed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

from scripts.run_dapt import run_dapt, save_dapt_artifacts

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(tmp_path: Path) -> dict[str, Any]:
    """Return a minimal valid config dict wired to tmp_path CSV files."""
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    output_dir = tmp_path / "dapt_output"

    pd.DataFrame({"text": ["Customer query one.", "Customer query two."]}).to_csv(
        train_csv, index=False
    )
    pd.DataFrame({"text": ["Validation customer query."]}).to_csv(val_csv, index=False)

    return {
        "project": {"random_seed": 42},
        "dapt": {
            "base_model_name": "distilbert-base-uncased",
            "output_dir": str(output_dir),
            "learning_rate": 5e-5,
            "per_device_train_batch_size": 8,
            "per_device_eval_batch_size": 8,
            "num_train_epochs": 1,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "mlm_probability": 0.15,
            "logging_steps": 10,
            "save_total_limit": 1,
        },
        "model": {"max_length": 64},
        "data": {
            "train_path": str(train_csv),
            "val_path": str(val_csv),
            "text_column": "text",
        },
    }


def _apply_mlm_patches(monkeypatch: pytest.MonkeyPatch, fake_trainer: MagicMock) -> MagicMock:
    """Patch all HF builder calls in scripts.run_dapt; return the fake tokenizer."""
    fake_tokenizer = MagicMock()
    fake_tokenizer.save_pretrained = MagicMock()

    fake_dataset = MagicMock()
    fake_dataset.__len__ = MagicMock(return_value=2)

    monkeypatch.setattr("scripts.run_dapt.build_mlm_tokenizer", lambda *a, **kw: fake_tokenizer)
    monkeypatch.setattr("scripts.run_dapt.build_mlm_model", lambda *a, **kw: MagicMock())
    monkeypatch.setattr("scripts.run_dapt.build_mlm_dataset", lambda *a, **kw: fake_dataset)
    monkeypatch.setattr("scripts.run_dapt.build_mlm_trainer", lambda *a, **kw: fake_trainer)

    return fake_tokenizer


# ---------------------------------------------------------------------------
# run_dapt — file-not-found guards
# ---------------------------------------------------------------------------


def test_run_dapt_missing_train_file(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config["data"]["train_path"] = str(tmp_path / "missing_train.csv")

    with pytest.raises(FileNotFoundError, match="Training data not found"):
        run_dapt(config)


def test_run_dapt_missing_val_file(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    # train.csv created by _make_config; only val is missing
    config["data"]["val_path"] = str(tmp_path / "missing_val.csv")

    with pytest.raises(FileNotFoundError, match="Validation data not found"):
        run_dapt(config)


# ---------------------------------------------------------------------------
# save_dapt_artifacts
# ---------------------------------------------------------------------------


def test_save_dapt_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "artifacts"
    config: dict[str, Any] = {
        "dapt": {"base_model_name": "distilbert-base-uncased"},
        "project": {"random_seed": 42},
    }
    metrics = {"eval_loss": 1.23}

    save_dapt_artifacts(output_dir, config, metrics)

    metrics_path = output_dir / "dapt_metrics.json"
    config_path = output_dir / "dapt_config.yaml"

    assert metrics_path.exists(), "dapt_metrics.json should be created"
    assert config_path.exists(), "dapt_config.yaml should be created"

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == {"eval_loss": 1.23}

    saved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert saved_config["dapt"]["base_model_name"] == "distilbert-base-uncased"


# ---------------------------------------------------------------------------
# run_dapt — smoke test with monkeypatched HF objects
# ---------------------------------------------------------------------------


def test_run_dapt_smoke_with_monkeypatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _make_config(tmp_path)
    output_dir = Path(config["dapt"]["output_dir"])

    fake_trainer = MagicMock()
    fake_trainer.train = MagicMock()
    fake_trainer.evaluate = MagicMock(return_value={"eval_loss": 1.23})
    fake_trainer.save_model = MagicMock()

    fake_tokenizer = _apply_mlm_patches(monkeypatch, fake_trainer)

    metrics = run_dapt(config)

    # Return value
    assert metrics == {"eval_loss": 1.23}

    # Output directory created
    assert output_dir.exists()

    # Trainer lifecycle
    fake_trainer.train.assert_called_once()
    fake_trainer.save_model.assert_called_once_with(str(output_dir))

    # Tokenizer saved
    fake_tokenizer.save_pretrained.assert_called_once_with(str(output_dir))

    # Artifacts written
    assert (output_dir / "dapt_metrics.json").exists(), "dapt_metrics.json missing"
    assert (output_dir / "dapt_config.yaml").exists(), "dapt_config.yaml missing"

    saved_metrics = json.loads((output_dir / "dapt_metrics.json").read_text(encoding="utf-8"))
    assert saved_metrics["eval_loss"] == pytest.approx(1.23)
