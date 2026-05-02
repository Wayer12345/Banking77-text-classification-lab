"""Utilities for managing trainable/frozen parameters of Hugging Face models."""

from __future__ import annotations

from typing import Any

import torch.nn as nn


def freeze_all_parameters(model: nn.Module) -> None:
    """Set requires_grad=False for every parameter in model."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_all_parameters(model: nn.Module) -> None:
    """Set requires_grad=True for every parameter in model."""
    for param in model.parameters():
        param.requires_grad = True


def _require_base_model(model: nn.Module) -> Any:
    """Return model.base_model or raise ValueError if absent."""
    if not hasattr(model, "base_model"):
        raise ValueError(
            "Model does not have a 'base_model' attribute. "
            "Expected a Hugging Face AutoModelForSequenceClassification."
        )
    return model.base_model  # type: ignore[return-value]


def freeze_base_model(model: nn.Module) -> None:
    """Freeze the encoder/base transformer, leaving the classification head trainable."""
    base: Any = _require_base_model(model)
    for param in base.parameters():
        param.requires_grad = False


def unfreeze_base_model(model: nn.Module) -> None:
    """Unfreeze the encoder/base transformer without touching the classification head."""
    base: Any = _require_base_model(model)
    for param in base.parameters():
        param.requires_grad = True


def _get_transformer_layers(model: nn.Module) -> list[nn.Module]:
    """Return the list of transformer encoder layers from the base model.

    Supports DistilBERT (base_model.transformer.layer) and
    BERT/RoBERTa-like models (base_model.encoder.layer).
    Raises ValueError if neither attribute is found.
    """
    base: Any = _require_base_model(model)

    if hasattr(base, "transformer") and hasattr(base.transformer, "layer"):
        return list(base.transformer.layer)

    if hasattr(base, "encoder") and hasattr(base.encoder, "layer"):
        return list(base.encoder.layer)

    raise ValueError(
        "Could not locate transformer layers in model.base_model. "
        "Checked 'base_model.transformer.layer' and 'base_model.encoder.layer'. "
        "Please extend _get_transformer_layers for your architecture."
    )


def unfreeze_last_n_transformer_layers(model: nn.Module, n_layers: int) -> None:
    """Freeze base model then unfreeze the last n transformer layers.

    The classification head is always left trainable. If n_layers is 0,
    the base model stays fully frozen. If n_layers exceeds the total number
    of layers, all transformer layers are unfrozen.

    Args:
        model: A Hugging Face AutoModelForSequenceClassification instance.
        n_layers: Number of trailing transformer layers to unfreeze (>= 0).
    """
    if n_layers < 0:
        raise ValueError(f"n_layers must be >= 0, got {n_layers}.")

    if not hasattr(model, "base_model"):
        raise ValueError(
            "Model does not have a 'base_model' attribute. "
            "Expected a Hugging Face AutoModelForSequenceClassification."
        )

    freeze_base_model(model)

    if n_layers == 0:
        return

    layers = _get_transformer_layers(model)
    layers_to_unfreeze = layers[-n_layers:]  # handles n_layers > len(layers) gracefully

    for layer in layers_to_unfreeze:
        for param in layer.parameters():
            param.requires_grad = True


def count_trainable_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params) for model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def get_trainable_parameter_ratio(model: nn.Module) -> float:
    """Return the fraction of trainable parameters over total parameters."""
    trainable, total = count_trainable_parameters(model)
    if total == 0:
        raise ValueError("Model has no parameters; cannot compute trainable ratio.")
    return trainable / total


def get_parameter_trainability_summary(model: nn.Module) -> dict[str, int | float]:
    """Return a summary dict with trainable_params, total_params, and trainable_ratio."""
    trainable, total = count_trainable_parameters(model)
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_ratio": get_trainable_parameter_ratio(model),
    }
