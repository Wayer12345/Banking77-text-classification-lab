"""Tests for scripts/train.py orchestration logic.

Covers load_label_mapping, save_training_artifacts, and run_training,
including integration with training strategies.
No real model downloads or HF Trainer runs are performed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

from scripts.train import load_label_mapping, run_training, save_training_artifacts

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(tmp_path: Path) -> dict[str, Any]:
    """Build a minimal valid config dict pointing at tmp_path files."""
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    label_mapping = tmp_path / "label_mapping.json"
    output_dir = tmp_path / "output"

    pd.DataFrame(
        {
            "text": ["hello world", "foo bar"],
            "category": ["card_arrival", "transfer_fee"],
            "label_id": [0, 1],
        }
    ).to_csv(train_csv, index=False)
    pd.DataFrame({"text": ["baz qux"], "category": ["card_arrival"], "label_id": [0]}).to_csv(
        val_csv, index=False
    )
    label_mapping.write_text(json.dumps({"card_arrival": 0, "transfer_fee": 1}), encoding="utf-8")

    return {
        "project": {"random_seed": 42},
        "model": {"name": "distilbert-base-uncased", "max_length": 128},
        "training": {
            "output_dir": str(output_dir),
            "learning_rate": 2e-5,
            "per_device_train_batch_size": 8,
            "per_device_eval_batch_size": 8,
            "num_train_epochs": 1,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "logging_steps": 10,
            "save_total_limit": 1,
        },
        "data": {
            "train_path": str(train_csv),
            "val_path": str(val_csv),
            "label_mapping_path": str(label_mapping),
            "text_column": "text",
            "label_id_column": "label_id",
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


def test_load_label_mapping_invalid_id_type(tmp_path: Path) -> None:
    mapping_file = tmp_path / "label_mapping.json"
    mapping_file.write_text(json.dumps({"balance": "bad"}), encoding="utf-8")

    with pytest.raises(ValueError, match="not int-compatible"):
        load_label_mapping(mapping_file)


# ---------------------------------------------------------------------------
# save_training_artifacts
# ---------------------------------------------------------------------------


def test_save_training_artifacts(tmp_path: Path) -> None:
    label_mapping_src = tmp_path / "label_mapping.json"
    label_mapping_src.write_text(
        json.dumps({"card_arrival": 0, "transfer_fee": 1}), encoding="utf-8"
    )

    output_dir = tmp_path / "artifacts"
    config: dict[str, Any] = {
        "model": {"name": "distilbert-base-uncased"},
        "data": {"label_mapping_path": str(label_mapping_src)},
    }
    metrics = {"eval_accuracy": 0.9}

    save_training_artifacts(output_dir, config, metrics)

    metrics_path = output_dir / "train_metrics.json"
    config_path = output_dir / "training_config.yaml"
    assert metrics_path.exists(), "train_metrics.json should be created"
    assert config_path.exists(), "training_config.yaml should be created"

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == {"eval_accuracy": 0.9}

    saved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert saved_config["model"]["name"] == "distilbert-base-uncased"


# ---------------------------------------------------------------------------
# run_training — file-not-found guards
# ---------------------------------------------------------------------------


def test_run_training_missing_train_file(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config["data"]["train_path"] = str(tmp_path / "missing_train.csv")

    with pytest.raises(FileNotFoundError, match="Training data not found"):
        run_training(config)


def test_run_training_missing_val_file(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    # train.csv is already created by _make_config; only remove val
    config["data"]["val_path"] = str(tmp_path / "missing_val.csv")

    with pytest.raises(FileNotFoundError, match="Validation data not found"):
        run_training(config)


# ---------------------------------------------------------------------------
# run_training — smoke test with monkeypatched HF objects
# ---------------------------------------------------------------------------


def test_run_training_smoke_with_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path)
    output_dir = Path(config["training"]["output_dir"])

    # --- Fake tokenizer ---
    fake_tokenizer = MagicMock()
    fake_tokenizer.save_pretrained = MagicMock()

    # --- Fake tokenized datasets (simple lists act as datasets here) ---
    fake_dataset = [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": 0}]

    # --- Fake trainer ---
    fake_trainer = MagicMock()
    fake_trainer.train = MagicMock()
    fake_trainer.evaluate = MagicMock(return_value={"eval_accuracy": 1.0, "eval_f1_macro": 1.0})
    fake_trainer.save_model = MagicMock()

    fake_strategy_summary = {
        "strategy": "full_finetune",
        "trainable_params": 10,
        "total_params": 100,
        "trainable_ratio": 0.1,
    }

    monkeypatch.setattr("scripts.train.build_tokenizer", lambda *a, **kw: fake_tokenizer)
    monkeypatch.setattr("scripts.train.tokenize_dataframe", lambda *a, **kw: fake_dataset)
    monkeypatch.setattr("scripts.train.build_sequence_classifier", lambda *a, **kw: MagicMock())
    monkeypatch.setattr("scripts.train.build_trainer", lambda *a, **kw: fake_trainer)
    monkeypatch.setattr(
        "scripts.train.apply_training_strategy",
        lambda *a, **kw: (MagicMock(), fake_strategy_summary),
    )

    metrics = run_training(config)

    # Return value
    assert metrics["eval_accuracy"] == 1.0
    assert metrics["eval_f1_macro"] == 1.0

    # Output directory created
    assert output_dir.exists()

    # Trainer and tokenizer interactions
    fake_trainer.train.assert_called_once()
    fake_trainer.save_model.assert_called_once_with(str(output_dir))
    fake_tokenizer.save_pretrained.assert_called_once_with(str(output_dir))

    # Artifacts written
    assert (output_dir / "train_metrics.json").exists()
    assert (output_dir / "training_config.yaml").exists()
    assert (output_dir / "label_mapping.json").exists()
    assert (output_dir / "strategy_summary.json").exists()


# ---------------------------------------------------------------------------
# run_training — strategy integration
# ---------------------------------------------------------------------------


def _make_strategy_patches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_apply: Any,
) -> tuple[MagicMock, Path]:
    """Patch all HF objects and apply_training_strategy; return (trainer, output_dir)."""
    config = _make_config(tmp_path)
    output_dir = Path(config["training"]["output_dir"])

    fake_tokenizer = MagicMock()
    fake_tokenizer.save_pretrained = MagicMock()
    fake_dataset = [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": 0}]
    fake_trainer = MagicMock()
    fake_trainer.train = MagicMock()
    fake_trainer.evaluate = MagicMock(return_value={"eval_accuracy": 1.0, "eval_f1_macro": 1.0})
    fake_trainer.save_model = MagicMock()

    monkeypatch.setattr("scripts.train.build_tokenizer", lambda *a, **kw: fake_tokenizer)
    monkeypatch.setattr("scripts.train.tokenize_dataframe", lambda *a, **kw: fake_dataset)
    monkeypatch.setattr("scripts.train.build_sequence_classifier", lambda *a, **kw: MagicMock())
    monkeypatch.setattr("scripts.train.build_trainer", lambda *a, **kw: fake_trainer)
    monkeypatch.setattr("scripts.train.apply_training_strategy", fake_apply)

    return config, output_dir


def test_run_training_applies_strategy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """apply_training_strategy is called with the strategy config; summary is persisted."""
    captured: dict[str, Any] = {}

    def fake_apply(model: Any, strategy_config: Any = None) -> tuple[Any, dict[str, Any]]:
        captured["strategy_config"] = strategy_config
        return model, {
            "strategy": "frozen_encoder",
            "trainable_params": 10,
            "total_params": 100,
            "trainable_ratio": 0.1,
        }

    config, output_dir = _make_strategy_patches(monkeypatch, tmp_path, fake_apply)
    config["strategy"] = {"name": "frozen_encoder"}

    metrics = run_training(config)

    # apply_training_strategy was called with correct strategy config
    assert "strategy_config" in captured, "apply_training_strategy was not called"
    assert captured["strategy_config"] == {"name": "frozen_encoder"}

    # run_training returned successfully
    assert metrics["eval_accuracy"] == 1.0

    # strategy_summary.json was created with the correct content
    summary_path = output_dir / "strategy_summary.json"
    assert summary_path.exists(), "strategy_summary.json should be created"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["strategy"] == "frozen_encoder"


def test_run_training_defaults_to_full_finetune_when_strategy_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When config has no 'strategy' key, apply_training_strategy receives None."""
    captured: dict[str, Any] = {}

    def fake_apply(model: Any, strategy_config: Any = None) -> tuple[Any, dict[str, Any]]:
        captured["strategy_config"] = strategy_config
        return model, {
            "strategy": "full_finetune",
            "trainable_params": 10,
            "total_params": 100,
            "trainable_ratio": 0.1,
        }

    config, output_dir = _make_strategy_patches(monkeypatch, tmp_path, fake_apply)
    # No "strategy" key in config — full_finetune default path

    metrics = run_training(config)

    # apply_training_strategy was called with None
    assert "strategy_config" in captured, "apply_training_strategy was not called"
    assert captured["strategy_config"] is None

    # run_training did not crash
    assert metrics["eval_accuracy"] == 1.0

    # strategy_summary.json was created with full_finetune strategy
    summary_path = output_dir / "strategy_summary.json"
    assert summary_path.exists(), "strategy_summary.json should be created"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["strategy"] == "full_finetune"


# ---------------------------------------------------------------------------
# save_training_artifacts — strategy_summary parameter
# ---------------------------------------------------------------------------


def test_run_training_uses_model_returned_by_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_trainer receives the model object returned by apply_training_strategy,
    not the original."""
    original_model = object()
    # Use MagicMock so model.config.save_pretrained() doesn't raise AttributeError.
    strategy_model = MagicMock()
    captured: dict[str, Any] = {}

    config = _make_config(tmp_path)

    fake_tokenizer = MagicMock()
    fake_tokenizer.save_pretrained = MagicMock()
    fake_dataset = [{"input_ids": [1, 2], "attention_mask": [1, 1], "labels": 0}]
    fake_trainer = MagicMock()
    fake_trainer.train = MagicMock()
    fake_trainer.evaluate = MagicMock(return_value={"eval_accuracy": 1.0, "eval_f1_macro": 1.0})
    fake_trainer.save_model = MagicMock()

    fake_strategy_summary = {
        "strategy": "lora",
        "trainable_params": 10,
        "total_params": 100,
        "trainable_ratio": 0.1,
    }

    def fake_build_trainer(model, **kwargs):  # type: ignore[no-untyped-def]
        captured["trainer_model"] = model
        return fake_trainer

    monkeypatch.setattr("scripts.train.build_tokenizer", lambda *a, **kw: fake_tokenizer)
    monkeypatch.setattr("scripts.train.tokenize_dataframe", lambda *a, **kw: fake_dataset)
    monkeypatch.setattr("scripts.train.build_sequence_classifier", lambda *a, **kw: original_model)
    monkeypatch.setattr("scripts.train.build_trainer", fake_build_trainer)
    monkeypatch.setattr(
        "scripts.train.apply_training_strategy",
        lambda *a, **kw: (strategy_model, fake_strategy_summary),
    )

    run_training(config)

    assert captured["trainer_model"] is strategy_model, (
        "build_trainer should receive the model returned by apply_training_strategy"
    )
    assert captured["trainer_model"] is not original_model


# ---------------------------------------------------------------------------
# save_training_artifacts — strategy_summary parameter
# ---------------------------------------------------------------------------


def test_save_training_artifacts_saves_strategy_summary(tmp_path: Path) -> None:
    """strategy_summary.json is written when strategy_summary is provided."""
    label_mapping_src = tmp_path / "label_mapping.json"
    label_mapping_src.write_text(
        json.dumps({"card_arrival": 0, "transfer_fee": 1}), encoding="utf-8"
    )

    output_dir = tmp_path / "artifacts"
    config: dict[str, Any] = {
        "model": {"name": "distilbert-base-uncased"},
        "data": {"label_mapping_path": str(label_mapping_src)},
    }
    metrics = {"eval_accuracy": 0.9}
    strategy_summary: dict[str, Any] = {
        "strategy": "frozen_encoder",
        "trainable_params": 10,
        "total_params": 100,
        "trainable_ratio": 0.1,
    }

    save_training_artifacts(output_dir, config, metrics, strategy_summary=strategy_summary)

    assert (output_dir / "train_metrics.json").exists(), "train_metrics.json should be created"
    assert (output_dir / "training_config.yaml").exists(), "training_config.yaml should be created"

    summary_path = output_dir / "strategy_summary.json"
    assert summary_path.exists(), "strategy_summary.json should be created"
    saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved_summary["strategy"] == "frozen_encoder"
