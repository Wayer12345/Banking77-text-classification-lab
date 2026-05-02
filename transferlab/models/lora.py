"""LoRA / PEFT utilities for applying low-rank adapters to Hugging Face models.

Provides helpers to configure, apply, and inspect LoRA adapters. No training,
file I/O, logging, or config reading happens here.
"""

from __future__ import annotations

from typing import Any, Literal, cast

import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import PreTrainedModel

_DISTILBERT_DEFAULT_TARGET_MODULES: list[str] = ["q_lin", "v_lin"]

# Classification head modules that must be saved alongside the LoRA adapter.
# Without this, loading adapter_config.json via AutoPeftModel will reinitialise
# the head from the base model's random weights, producing garbage predictions.
_DISTILBERT_MODULES_TO_SAVE: list[str] = ["pre_classifier", "classifier"]

_VALID_BIAS_VALUES: frozenset[str] = frozenset({"none", "all", "lora_only"})

_TASK_TYPE_MAP: dict[str, TaskType] = {
    "SEQ_CLS": TaskType.SEQ_CLS,
}

_LORA_DEFAULTS: dict[str, Any] = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "target_modules": _DISTILBERT_DEFAULT_TARGET_MODULES,
    "bias": "none",
    "task_type": "SEQ_CLS",
}


def apply_lora(
    model: nn.Module,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    target_modules: list[str] | None = None,
    bias: str = "none",
    task_type: str = "SEQ_CLS",
) -> nn.Module:
    """Wrap a Hugging Face model with LoRA adapters using PEFT.

    Args:
        model: An already-instantiated Hugging Face model (e.g. AutoModelForSequenceClassification).
        r: LoRA rank; must be > 0.
        lora_alpha: LoRA scaling factor; must be > 0.
        lora_dropout: Dropout probability applied to LoRA layers; must be in [0, 1].
        target_modules: Names of modules to replace with LoRA adapters. Defaults to
            ["q_lin", "v_lin"] for DistilBERT when None.
        bias: Which bias parameters to train. One of "none", "all", "lora_only".
        task_type: Task type string. Currently only "SEQ_CLS" is supported.

    Returns:
        The PEFT-wrapped model with LoRA adapters applied.

    Raises:
        ValueError: On any invalid argument value.
    """
    if r <= 0:
        raise ValueError(f"r must be > 0, got {r}.")
    if lora_alpha <= 0:
        raise ValueError(f"lora_alpha must be > 0, got {lora_alpha}.")
    if not (0.0 <= lora_dropout <= 1.0):
        raise ValueError(f"lora_dropout must be in [0, 1], got {lora_dropout}.")
    if bias not in _VALID_BIAS_VALUES:
        raise ValueError(f"bias must be one of {sorted(_VALID_BIAS_VALUES)}, got '{bias}'.")
    if task_type not in _TASK_TYPE_MAP:
        raise ValueError(f"Unknown task_type '{task_type}'. Supported: {sorted(_TASK_TYPE_MAP)}.")

    resolved_modules = (
        target_modules if target_modules is not None else list(_DISTILBERT_DEFAULT_TARGET_MODULES)
    )

    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=resolved_modules,
        modules_to_save=list(_DISTILBERT_MODULES_TO_SAVE),
        bias=cast(Literal["none", "all", "lora_only"], bias),
        task_type=_TASK_TYPE_MAP[task_type],
    )

    return get_peft_model(cast(PreTrainedModel, model), lora_config)


def get_lora_trainable_summary(model: nn.Module) -> dict[str, int | float]:
    """Return trainable vs total parameter counts for a (PEFT-wrapped) model.

    Args:
        model: Any nn.Module, typically a PEFT-wrapped model.

    Returns:
        Dict with keys trainable_params (int), total_params (int), trainable_ratio (float).

    Raises:
        ValueError: If model has no parameters.
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    if total_params == 0:
        raise ValueError("Model has no parameters; cannot compute trainable ratio.")

    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_ratio": trainable_params / total_params,
    }


def validate_lora_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalise a LoRA config dict.

    Returns a normalised copy with all required keys present. Falls back to
    defaults for any missing key. Raises ValueError for invalid values.

    Args:
        config: Raw LoRA config dict, or None to get all defaults.

    Returns:
        Normalised config dict with keys: r, lora_alpha, lora_dropout,
        target_modules, bias, task_type.

    Raises:
        ValueError: On any invalid field value or type.
    """
    if config is None:
        return dict(_LORA_DEFAULTS)

    if not isinstance(config, dict):
        raise ValueError(f"LoRA config must be a dict, got {type(config).__name__}.")

    validated: dict[str, Any] = {}

    # r
    r = config.get("r", _LORA_DEFAULTS["r"])
    if not isinstance(r, int):
        raise ValueError(f"lora config 'r' must be an int, got {type(r).__name__}.")
    if r <= 0:
        raise ValueError(f"lora config 'r' must be > 0, got {r}.")
    validated["r"] = r

    # lora_alpha
    lora_alpha = config.get("lora_alpha", _LORA_DEFAULTS["lora_alpha"])
    if not isinstance(lora_alpha, int):
        raise ValueError(
            f"lora config 'lora_alpha' must be an int, got {type(lora_alpha).__name__}."
        )
    if lora_alpha <= 0:
        raise ValueError(f"lora config 'lora_alpha' must be > 0, got {lora_alpha}.")
    validated["lora_alpha"] = lora_alpha

    # lora_dropout
    lora_dropout = config.get("lora_dropout", _LORA_DEFAULTS["lora_dropout"])
    if not isinstance(lora_dropout, (int, float)):
        raise ValueError(
            f"lora config 'lora_dropout' must be a float, got {type(lora_dropout).__name__}."
        )
    lora_dropout = float(lora_dropout)
    if not (0.0 <= lora_dropout <= 1.0):
        raise ValueError(f"lora config 'lora_dropout' must be in [0, 1], got {lora_dropout}.")
    validated["lora_dropout"] = lora_dropout

    # target_modules
    target_modules = config.get("target_modules", _LORA_DEFAULTS["target_modules"])
    if not isinstance(target_modules, list):
        raise ValueError(
            f"lora config 'target_modules' must be a list, got {type(target_modules).__name__}."
        )
    if len(target_modules) == 0:
        raise ValueError("lora config 'target_modules' must not be empty.")
    if not all(isinstance(m, str) for m in target_modules):
        raise ValueError("lora config 'target_modules' must be a list of strings.")
    validated["target_modules"] = list(target_modules)

    # bias
    bias = config.get("bias", _LORA_DEFAULTS["bias"])
    if not isinstance(bias, str):
        raise ValueError(f"lora config 'bias' must be a string, got {type(bias).__name__}.")
    if bias not in _VALID_BIAS_VALUES:
        raise ValueError(
            f"lora config 'bias' must be one of {sorted(_VALID_BIAS_VALUES)}, got '{bias}'."
        )
    validated["bias"] = bias

    # task_type
    task_type = config.get("task_type", _LORA_DEFAULTS["task_type"])
    if not isinstance(task_type, str):
        raise ValueError(
            f"lora config 'task_type' must be a string, got {type(task_type).__name__}."
        )
    if task_type not in _TASK_TYPE_MAP:
        raise ValueError(
            f"lora config 'task_type' must be one of {sorted(_TASK_TYPE_MAP)}, got '{task_type}'."
        )
    validated["task_type"] = task_type

    return validated
