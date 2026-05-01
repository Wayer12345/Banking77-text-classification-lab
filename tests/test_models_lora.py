"""Tests for src/transferlab/models/lora.py.

Covers validate_lora_config validation, apply_lora PEFT wiring (monkeypatched),
and get_lora_trainable_summary. No model downloads; no GPU required.
"""

from __future__ import annotations

import pytest
import torch.nn as nn

from transferlab.models.lora import (
    apply_lora,
    get_lora_trainable_summary,
    validate_lora_config,
)


# ---------------------------------------------------------------------------
# validate_lora_config — defaults
# ---------------------------------------------------------------------------


def test_validate_lora_config_defaults() -> None:
    result = validate_lora_config(None)

    assert result["r"] == 8
    assert result["lora_alpha"] == 16
    assert result["lora_dropout"] == 0.1
    assert result["target_modules"] == ["q_lin", "v_lin"]
    assert result["bias"] == "none"
    assert result["task_type"] == "SEQ_CLS"


def test_validate_lora_config_custom_values() -> None:
    cfg = {
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.05,
        "target_modules": ["q_lin"],
        "bias": "none",
        "task_type": "SEQ_CLS",
    }
    result = validate_lora_config(cfg)

    assert result["r"] == 4
    assert result["lora_alpha"] == 8
    assert result["lora_dropout"] == 0.05
    assert result["target_modules"] == ["q_lin"]
    assert result["bias"] == "none"
    assert result["task_type"] == "SEQ_CLS"


# ---------------------------------------------------------------------------
# validate_lora_config — invalid r
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_r", [0, -1])
def test_validate_lora_config_rejects_invalid_r(bad_r: int) -> None:
    with pytest.raises(ValueError):
        validate_lora_config({"r": bad_r})


# ---------------------------------------------------------------------------
# validate_lora_config — invalid lora_alpha
# ---------------------------------------------------------------------------


def test_validate_lora_config_rejects_invalid_alpha() -> None:
    with pytest.raises(ValueError):
        validate_lora_config({"lora_alpha": 0})


# ---------------------------------------------------------------------------
# validate_lora_config — invalid lora_dropout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_dropout", [-0.1, 1.1])
def test_validate_lora_config_rejects_invalid_dropout(bad_dropout: float) -> None:
    with pytest.raises(ValueError):
        validate_lora_config({"lora_dropout": bad_dropout})


# ---------------------------------------------------------------------------
# validate_lora_config — invalid target_modules
# ---------------------------------------------------------------------------


def test_validate_lora_config_rejects_empty_target_modules() -> None:
    with pytest.raises(ValueError):
        validate_lora_config({"target_modules": []})


def test_validate_lora_config_rejects_non_string_target_modules() -> None:
    with pytest.raises(ValueError):
        validate_lora_config({"target_modules": ["q_lin", 123]})  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# validate_lora_config — invalid bias
# ---------------------------------------------------------------------------


def test_validate_lora_config_rejects_invalid_bias() -> None:
    with pytest.raises(ValueError):
        validate_lora_config({"bias": "bad"})


# ---------------------------------------------------------------------------
# validate_lora_config — invalid task_type
# ---------------------------------------------------------------------------


def test_validate_lora_config_rejects_invalid_task_type() -> None:
    with pytest.raises(ValueError):
        validate_lora_config({"task_type": "BAD"})


# ---------------------------------------------------------------------------
# apply_lora — monkeypatched get_peft_model
# ---------------------------------------------------------------------------


def test_apply_lora_calls_get_peft_model(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_model = nn.Linear(4, 2)
    captured: dict = {}

    def fake_get_peft_model(model_arg, config_arg):  # type: ignore[no-untyped-def]
        captured["model"] = model_arg
        captured["config"] = config_arg
        return model_arg

    monkeypatch.setattr("transferlab.models.lora.get_peft_model", fake_get_peft_model)

    result = apply_lora(
        dummy_model,
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["q_lin"],
    )

    assert result is dummy_model
    assert captured["model"] is dummy_model
    assert "config" in captured


# ---------------------------------------------------------------------------
# get_lora_trainable_summary
# ---------------------------------------------------------------------------


def test_get_lora_trainable_summary() -> None:
    model = nn.Sequential(
        nn.Linear(8, 4),
        nn.Linear(4, 2),
    )

    # Freeze the first sub-module, leave the second trainable.
    for p in model[0].parameters():
        p.requires_grad = False

    summary = get_lora_trainable_summary(model)

    assert "trainable_params" in summary
    assert "total_params" in summary
    assert "trainable_ratio" in summary
    assert isinstance(summary["trainable_params"], int)
    assert isinstance(summary["total_params"], int)
    assert 0.0 <= summary["trainable_ratio"] <= 1.0
    # some params are frozen, some are trainable
    assert summary["trainable_ratio"] < 1.0
    assert summary["trainable_ratio"] > 0.0
