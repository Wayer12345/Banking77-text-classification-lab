"""Apply transfer learning strategies (freeze/unfreeze) to a Hugging Face classification model.

Sits between model creation (models/factory.py) and the Trainer. Does not train,
load configs, or perform any I/O.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from transferlab.models.freezing import (
    freeze_base_model,
    get_parameter_trainability_summary,
    unfreeze_all_parameters,
    unfreeze_last_n_transformer_layers,
)

_SUPPORTED_STRATEGIES: list[str] = [
    "full_finetune",
    "frozen_encoder",
    "last_n_layers",
]


def get_supported_strategies() -> list[str]:
    """Return the list of supported transfer learning strategy names."""
    return list(_SUPPORTED_STRATEGIES)


def validate_strategy_config(
    strategy_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate and normalise a strategy config dict.

    Returns a normalised copy of strategy_config, or {"name": "full_finetune"}
    when strategy_config is None. Raises ValueError on any invalid field.
    """
    if strategy_config is None:
        return {"name": "full_finetune"}

    if not isinstance(strategy_config, dict):
        raise ValueError(
            f"strategy_config must be a dict, got {type(strategy_config).__name__}."
        )

    name = strategy_config.get("name", "full_finetune")
    if not isinstance(name, str):
        raise ValueError(
            f"strategy_config['name'] must be a string, got {type(name).__name__}."
        )

    name = name.lower().strip()
    if name not in _SUPPORTED_STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{name}'. "
            f"Supported strategies: {_SUPPORTED_STRATEGIES}."
        )

    validated: dict[str, Any] = {**strategy_config, "name": name}

    if name == "last_n_layers":
        if "n_layers" not in strategy_config:
            raise ValueError(
                "'n_layers' is required in strategy_config for the 'last_n_layers' strategy."
            )
        n_layers = strategy_config["n_layers"]
        if not isinstance(n_layers, int):
            raise ValueError(
                f"strategy_config['n_layers'] must be an int, got {type(n_layers).__name__}."
            )
        if n_layers < 0:
            raise ValueError(
                f"strategy_config['n_layers'] must be >= 0, got {n_layers}."
            )
        validated["n_layers"] = n_layers

    return validated


def apply_training_strategy(
    model: nn.Module,
    strategy_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a transfer learning strategy to model by freezing or unfreezing parameters.

    Args:
        model: An already-created Hugging Face AutoModelForSequenceClassification.
        strategy_config: Strategy section from the YAML config (or None for full_finetune).

    Returns:
        Summary dict with keys: strategy, trainable_params, total_params, trainable_ratio.
    """
    config = validate_strategy_config(strategy_config)
    strategy_name: str = config["name"]

    if strategy_name == "full_finetune":
        unfreeze_all_parameters(model)

    elif strategy_name == "frozen_encoder":
        freeze_base_model(model)

    elif strategy_name == "last_n_layers":
        n_layers: int = config["n_layers"]
        unfreeze_last_n_transformer_layers(model, n_layers)

    else:
        # Unreachable after validate_strategy_config, but kept for safety.
        raise ValueError(
            f"Unknown strategy '{strategy_name}'. "
            f"Supported strategies: {_SUPPORTED_STRATEGIES}."
        )

    param_summary = get_parameter_trainability_summary(model)
    return {
        "strategy": strategy_name,
        "trainable_params": param_summary["trainable_params"],
        "total_params": param_summary["total_params"],
        "trainable_ratio": param_summary["trainable_ratio"],
    }
