"""Apply transfer learning strategies (freeze/unfreeze, LoRA) to a Hugging Face classification model.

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
from transferlab.models.lora import apply_lora, get_lora_trainable_summary, validate_lora_config

_SUPPORTED_STRATEGIES: list[str] = [
    "full_finetune",
    "frozen_encoder",
    "last_n_layers",
    "lora",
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

    if name == "lora":
        lora_fields = {
            k: v for k, v in strategy_config.items() if k != "name"
        }
        lora_validated = validate_lora_config(lora_fields if lora_fields else None)
        validated = {"name": name, **lora_validated}

    return validated


def apply_training_strategy(
    model: nn.Module,
    strategy_config: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Apply a transfer learning strategy to model by freezing, unfreezing, or adding LoRA adapters.

    For all non-LoRA strategies the same model object is returned (mutations are in-place).
    For the LoRA strategy a new PEFT-wrapped model object is returned.

    Args:
        model: An already-created Hugging Face AutoModelForSequenceClassification.
        strategy_config: Strategy section from the YAML config (or None for full_finetune).

    Returns:
        A tuple of (model, summary_dict) where:
        - model is the (possibly new) model to pass to the Trainer.
        - summary_dict has keys: strategy, trainable_params, total_params, trainable_ratio.
          For LoRA it also contains: r, lora_alpha, lora_dropout, target_modules, bias, task_type.
    """
    config = validate_strategy_config(strategy_config)
    strategy_name: str = config["name"]

    if strategy_name == "full_finetune":
        unfreeze_all_parameters(model)
        param_summary = get_parameter_trainability_summary(model)
        summary: dict[str, Any] = {
            "strategy": strategy_name,
            "trainable_params": param_summary["trainable_params"],
            "total_params": param_summary["total_params"],
            "trainable_ratio": param_summary["trainable_ratio"],
        }
        return model, summary

    elif strategy_name == "frozen_encoder":
        freeze_base_model(model)
        param_summary = get_parameter_trainability_summary(model)
        summary = {
            "strategy": strategy_name,
            "trainable_params": param_summary["trainable_params"],
            "total_params": param_summary["total_params"],
            "trainable_ratio": param_summary["trainable_ratio"],
        }
        return model, summary

    elif strategy_name == "last_n_layers":
        n_layers: int = config["n_layers"]
        unfreeze_last_n_transformer_layers(model, n_layers)
        param_summary = get_parameter_trainability_summary(model)
        summary = {
            "strategy": strategy_name,
            "trainable_params": param_summary["trainable_params"],
            "total_params": param_summary["total_params"],
            "trainable_ratio": param_summary["trainable_ratio"],
        }
        return model, summary

    elif strategy_name == "lora":
        peft_model = apply_lora(
            model=model,
            r=config["r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["target_modules"],
            bias=config["bias"],
            task_type=config["task_type"],
        )
        lora_summary = get_lora_trainable_summary(peft_model)
        summary = {
            "strategy": strategy_name,
            "trainable_params": lora_summary["trainable_params"],
            "total_params": lora_summary["total_params"],
            "trainable_ratio": lora_summary["trainable_ratio"],
            "r": config["r"],
            "lora_alpha": config["lora_alpha"],
            "lora_dropout": config["lora_dropout"],
            "target_modules": config["target_modules"],
            "bias": config["bias"],
            "task_type": config["task_type"],
        }
        return peft_model, summary

    else:
        # Unreachable after validate_strategy_config, but kept for safety.
        raise ValueError(
            f"Unknown strategy '{strategy_name}'. "
            f"Supported strategies: {_SUPPORTED_STRATEGIES}."
        )
