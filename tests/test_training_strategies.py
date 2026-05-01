"""Tests for src/transferlab/training/strategies.py.

Covers strategy validation, normalisation, and apply behaviour.
All tests use in-process fake models — no real HF downloads, no GPU required.
"""

import pytest
import torch.nn as nn

from transferlab.training.strategies import (
    apply_training_strategy,
    get_supported_strategies,
    validate_strategy_config,
)

# ---------------------------------------------------------------------------
# Fake model hierarchy
# ---------------------------------------------------------------------------


class FakeLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)


class FakeBaseModel(nn.Module):
    def __init__(self, n_layers: int = 4) -> None:
        super().__init__()

        class TransformerContainer(nn.Module):
            def __init__(self, layers: list[nn.Module]) -> None:
                super().__init__()
                self.layer = nn.ModuleList(layers)

        self.transformer = TransformerContainer([FakeLayer() for _ in range(n_layers)])


class FakeClassifierModel(nn.Module):
    def __init__(self, n_layers: int = 4) -> None:
        super().__init__()
        self.base_model = FakeBaseModel(n_layers=n_layers)
        self.classifier = nn.Linear(4, 3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _all_frozen(module: nn.Module) -> bool:
    return all(not p.requires_grad for p in module.parameters())


def _all_trainable(module: nn.Module) -> bool:
    return all(p.requires_grad for p in module.parameters())


# ---------------------------------------------------------------------------
# get_supported_strategies
# ---------------------------------------------------------------------------


def test_get_supported_strategies() -> None:
    result = get_supported_strategies()
    assert isinstance(result, list)
    assert "full_finetune" in result
    assert "frozen_encoder" in result
    assert "last_n_layers" in result


# ---------------------------------------------------------------------------
# validate_strategy_config
# ---------------------------------------------------------------------------


def test_validate_strategy_config_none_defaults_to_full_finetune() -> None:
    assert validate_strategy_config(None) == {"name": "full_finetune"}


def test_validate_strategy_config_normalizes_name() -> None:
    result = validate_strategy_config({"name": " Frozen_Encoder "})
    assert result["name"] == "frozen_encoder"


def test_validate_strategy_config_rejects_non_dict() -> None:
    with pytest.raises(ValueError):
        validate_strategy_config("full_finetune")  # type: ignore[arg-type]


def test_validate_strategy_config_rejects_non_string_name() -> None:
    with pytest.raises(ValueError):
        validate_strategy_config({"name": 123})  # type: ignore[arg-type]


def test_validate_strategy_config_rejects_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="Supported strategies"):
        validate_strategy_config({"name": "unknown"})


def test_validate_strategy_config_last_n_layers_requires_n_layers() -> None:
    with pytest.raises(ValueError):
        validate_strategy_config({"name": "last_n_layers"})


def test_validate_strategy_config_last_n_layers_rejects_negative_n_layers() -> None:
    with pytest.raises(ValueError):
        validate_strategy_config({"name": "last_n_layers", "n_layers": -1})


def test_validate_strategy_config_last_n_layers_rejects_non_int_n_layers() -> None:
    with pytest.raises(ValueError):
        validate_strategy_config({"name": "last_n_layers", "n_layers": "2"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# apply_training_strategy
# ---------------------------------------------------------------------------


def test_apply_training_strategy_full_finetune_unfreezes_all() -> None:
    model = FakeClassifierModel()
    for p in model.parameters():
        p.requires_grad = False

    model_after, summary = apply_training_strategy(model, {"name": "full_finetune"})

    assert model_after is model
    assert _all_trainable(model)
    assert summary["strategy"] == "full_finetune"
    assert summary["trainable_params"] == summary["total_params"]
    assert summary["trainable_ratio"] == 1.0


def test_apply_training_strategy_default_is_full_finetune() -> None:
    model = FakeClassifierModel()
    model_after, summary = apply_training_strategy(model, None)
    assert model_after is model
    assert summary["strategy"] == "full_finetune"


def test_apply_training_strategy_frozen_encoder() -> None:
    model = FakeClassifierModel()
    model_after, summary = apply_training_strategy(model, {"name": "frozen_encoder"})

    assert model_after is model
    assert _all_frozen(model.base_model)
    assert _all_trainable(model.classifier)
    assert 0.0 < summary["trainable_ratio"] < 1.0


def test_apply_training_strategy_last_n_layers_zero() -> None:
    model = FakeClassifierModel(n_layers=4)
    apply_training_strategy(model, {"name": "last_n_layers", "n_layers": 0})

    assert _all_frozen(model.base_model)
    assert _all_trainable(model.classifier)


def test_apply_training_strategy_last_n_layers_two() -> None:
    model = FakeClassifierModel(n_layers=4)
    apply_training_strategy(model, {"name": "last_n_layers", "n_layers": 2})

    layers = list(model.base_model.transformer.layer)
    for layer in layers[:2]:
        assert _all_frozen(layer), "first 2 layers should be frozen"
    for layer in layers[2:]:
        assert _all_trainable(layer), "last 2 layers should be trainable"
    assert _all_trainable(model.classifier)


def test_apply_training_strategy_last_n_layers_more_than_available() -> None:
    model = FakeClassifierModel(n_layers=4)
    apply_training_strategy(model, {"name": "last_n_layers", "n_layers": 10})

    for layer in model.base_model.transformer.layer:
        assert _all_trainable(layer), "all base layers should be trainable"
    assert _all_trainable(model.classifier)


def test_apply_training_strategy_returns_summary_keys() -> None:
    model = FakeClassifierModel()
    model_after, summary = apply_training_strategy(model, {"name": "full_finetune"})

    assert model_after is model
    assert "strategy" in summary
    assert "trainable_params" in summary
    assert "total_params" in summary
    assert "trainable_ratio" in summary


# ---------------------------------------------------------------------------
# LoRA strategy — get_supported_strategies / validate / apply
# ---------------------------------------------------------------------------


def test_get_supported_strategies_contains_lora() -> None:
    assert "lora" in get_supported_strategies()


def test_validate_strategy_config_lora_defaults() -> None:
    result = validate_strategy_config({"name": "lora"})

    assert result["name"] == "lora"
    assert result["r"] == 8
    assert result["lora_alpha"] == 16
    assert result["lora_dropout"] == 0.1


def test_validate_strategy_config_lora_custom() -> None:
    cfg = {
        "name": "lora",
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.05,
        "target_modules": ["q_lin"],
        "bias": "none",
        "task_type": "SEQ_CLS",
    }
    result = validate_strategy_config(cfg)

    assert result["name"] == "lora"
    assert result["r"] == 4
    assert result["lora_alpha"] == 8
    assert result["lora_dropout"] == 0.05
    assert result["target_modules"] == ["q_lin"]


def test_apply_training_strategy_lora_returns_modified_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_model = FakeClassifierModel()
    captured: dict = {}

    def fake_apply_lora(model, **kwargs):  # type: ignore[no-untyped-def]
        captured["kwargs"] = kwargs
        return "peft_model"

    def fake_lora_summary(model):  # type: ignore[no-untyped-def]
        return {"trainable_params": 10, "total_params": 100, "trainable_ratio": 0.1}

    monkeypatch.setattr("transferlab.training.strategies.apply_lora", fake_apply_lora)
    monkeypatch.setattr(
        "transferlab.training.strategies.get_lora_trainable_summary", fake_lora_summary
    )

    model_after, summary = apply_training_strategy(
        original_model, {"name": "lora", "r": 4, "lora_alpha": 8}
    )

    assert model_after == "peft_model"
    assert summary["strategy"] == "lora"
    for key in ("r", "lora_alpha", "lora_dropout", "target_modules", "bias", "task_type"):
        assert key in summary, f"summary missing key '{key}'"


@pytest.mark.parametrize(
    "strategy_cfg",
    [
        {"name": "full_finetune"},
        {"name": "frozen_encoder"},
        {"name": "last_n_layers", "n_layers": 2},
    ],
)
def test_apply_training_strategy_non_lora_returns_same_model(
    strategy_cfg: dict,
) -> None:
    model = FakeClassifierModel()
    model_after, _ = apply_training_strategy(model, strategy_cfg)
    assert model_after is model
