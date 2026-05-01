"""Tests for src/transferlab/models/freezing.py.

Covers freeze/unfreeze helpers, layer-selective unfreezing,
parameter counting, and error-handling paths.
All tests use in-process fake models — no real HF downloads, no GPU required.
"""

import pytest
import torch
import torch.nn as nn

from transferlab.models.freezing import (
    count_trainable_parameters,
    freeze_all_parameters,
    freeze_base_model,
    get_parameter_trainability_summary,
    get_trainable_parameter_ratio,
    unfreeze_all_parameters,
    unfreeze_base_model,
    unfreeze_last_n_transformer_layers,
)


# ---------------------------------------------------------------------------
# Fake model hierarchy
# ---------------------------------------------------------------------------


class FakeLayer(nn.Module):
    """A minimal transformer-like layer with one Linear sub-module."""

    def __init__(self, in_features: int = 8, out_features: int = 8) -> None:
        super().__init__()
        self.dense = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        return self.dense(x)


class FakeTransformer(nn.Module):
    """Mimics DistilBERT-style base_model.transformer with .layer attribute."""

    def __init__(self, n_layers: int = 4) -> None:
        super().__init__()
        self.layer = nn.ModuleList([FakeLayer() for _ in range(n_layers)])


class FakeBaseModel(nn.Module):
    """Mimics the encoder part of an AutoModel (DistilBERT-style)."""

    def __init__(self, n_layers: int = 4) -> None:
        super().__init__()
        self.transformer = FakeTransformer(n_layers)


class FakeClassifierModel(nn.Module):
    """Mimics AutoModelForSequenceClassification with base_model + classifier."""

    def __init__(self, n_layers: int = 4, num_labels: int = 5) -> None:
        super().__init__()
        self.base_model = FakeBaseModel(n_layers)
        self.classifier = nn.Linear(8, num_labels)


class FakeBaseModelNoLayers(nn.Module):
    """base_model that lacks both transformer.layer and encoder.layer."""

    def __init__(self) -> None:
        super().__init__()
        self.some_other_attr = nn.Linear(4, 4)


class FakeModelNoLayers(nn.Module):
    """Classifier-shaped model whose base_model has no recognisable layer list."""

    def __init__(self) -> None:
        super().__init__()
        self.base_model = FakeBaseModelNoLayers()
        self.classifier = nn.Linear(4, 3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _all_frozen(module: nn.Module) -> bool:
    return all(not p.requires_grad for p in module.parameters())


def _all_trainable(module: nn.Module) -> bool:
    return all(p.requires_grad for p in module.parameters())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_freeze_all_parameters() -> None:
    model = FakeClassifierModel()
    freeze_all_parameters(model)
    assert _all_frozen(model)


def test_unfreeze_all_parameters() -> None:
    model = FakeClassifierModel()
    freeze_all_parameters(model)
    unfreeze_all_parameters(model)
    assert _all_trainable(model)


def test_freeze_base_model_keeps_classifier_trainable() -> None:
    model = FakeClassifierModel()
    freeze_base_model(model)

    assert _all_frozen(model.base_model), "base_model params should be frozen"
    assert _all_trainable(model.classifier), "classifier params should remain trainable"


def test_unfreeze_base_model() -> None:
    model = FakeClassifierModel()
    freeze_base_model(model)
    unfreeze_base_model(model)
    assert _all_trainable(model.base_model)


def test_unfreeze_last_n_transformer_layers_zero() -> None:
    model = FakeClassifierModel(n_layers=4)
    unfreeze_last_n_transformer_layers(model, 0)

    assert _all_frozen(model.base_model), "all base layers should stay frozen"
    assert _all_trainable(model.classifier), "classifier should remain trainable"


def test_unfreeze_last_n_transformer_layers_one() -> None:
    model = FakeClassifierModel(n_layers=4)
    unfreeze_last_n_transformer_layers(model, 1)

    layers = list(model.base_model.transformer.layer)
    for layer in layers[:-1]:
        assert _all_frozen(layer), "first 3 layers should be frozen"
    assert _all_trainable(layers[-1]), "last layer should be trainable"
    assert _all_trainable(model.classifier), "classifier should remain trainable"


def test_unfreeze_last_n_transformer_layers_more_than_available() -> None:
    model = FakeClassifierModel(n_layers=4)
    unfreeze_last_n_transformer_layers(model, 10)

    for layer in model.base_model.transformer.layer:
        assert _all_trainable(layer), "all base layers should be trainable"


def test_unfreeze_last_n_transformer_layers_rejects_negative() -> None:
    model = FakeClassifierModel()
    with pytest.raises(ValueError, match="n_layers must be >= 0"):
        unfreeze_last_n_transformer_layers(model, -1)


def test_count_trainable_parameters() -> None:
    model = FakeClassifierModel()
    trainable, total = count_trainable_parameters(model)

    assert total > 0
    assert 0 <= trainable <= total


def test_count_trainable_parameters_after_freeze() -> None:
    model = FakeClassifierModel()
    freeze_all_parameters(model)
    trainable, total = count_trainable_parameters(model)

    assert trainable == 0
    assert total > 0


def test_get_trainable_parameter_ratio() -> None:
    model = FakeClassifierModel()
    ratio = get_trainable_parameter_ratio(model)
    assert 0.0 <= ratio <= 1.0


def test_get_trainable_parameter_ratio_fully_frozen() -> None:
    model = FakeClassifierModel()
    freeze_all_parameters(model)
    assert get_trainable_parameter_ratio(model) == 0.0


def test_get_trainable_parameter_ratio_fully_trainable() -> None:
    model = FakeClassifierModel()
    assert get_trainable_parameter_ratio(model) == 1.0


def test_get_parameter_trainability_summary() -> None:
    model = FakeClassifierModel()
    summary = get_parameter_trainability_summary(model)

    assert "trainable_params" in summary
    assert "total_params" in summary
    assert "trainable_ratio" in summary


def test_freeze_base_model_requires_base_model() -> None:
    plain_linear = nn.Linear(4, 2)
    with pytest.raises(ValueError, match="base_model"):
        freeze_base_model(plain_linear)


def test_unfreeze_last_n_transformer_layers_requires_layers() -> None:
    model = FakeModelNoLayers()
    with pytest.raises(ValueError, match="transformer layers"):
        unfreeze_last_n_transformer_layers(model, 1)
