"""Shared model-loading primitives for inference, evaluation, and calibration.

Provides a single source of truth for loading a saved HF or PEFT/LoRA checkpoint
and assembling an inference-only Trainer.  All scripts (evaluate.py, calibrate.py,
predict.py, …) should import from here instead of keeping their own copies.

PEFT detection: if adapter_config.json is present in model_dir the loader uses
  PeftConfig → base model (with locally saved config.json) → PeftModel.from_pretrained
to correctly restore num_labels and the classification head.
Without the locally saved config.json the AutoPeft shortcut downloads the vanilla
base model (num_labels=2) and causes a weight shape mismatch.
"""

from __future__ import annotations

import logging
from pathlib import Path

from peft import PeftConfig, PeftModel
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PEFT detection
# ---------------------------------------------------------------------------


def is_peft_model_dir(model_dir: str | Path) -> bool:
    """Return True if model_dir contains a PEFT adapter config file."""
    return (Path(model_dir) / "adapter_config.json").exists()


# ---------------------------------------------------------------------------
# Core model loader
# ---------------------------------------------------------------------------


def load_sequence_classifier(model_dir: str | Path) -> PreTrainedModel:
    """Load a sequence-classification model from a checkpoint directory.

    Automatically selects the correct loader:
    - PEFT/LoRA checkpoint (adapter_config.json present) →
        PeftConfig + AutoModelForSequenceClassification (with local config.json) +
        PeftModel.from_pretrained
    - Standard HF checkpoint → AutoModelForSequenceClassification.from_pretrained

    Args:
        model_dir: Directory containing the saved model or PEFT adapter files.

    Returns:
        Loaded model (PreTrainedModel or PeftModel) ready for inference.

    Raises:
        FileNotFoundError: If model_dir does not exist.
    """
    checkpoint = Path(model_dir)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Model directory not found: '{checkpoint}'.")

    if is_peft_model_dir(checkpoint):
        return _load_peft_classifier(checkpoint)

    return AutoModelForSequenceClassification.from_pretrained(str(checkpoint))


def _load_peft_classifier(checkpoint: Path) -> PreTrainedModel:
    """Load a PEFT/LoRA adapter onto the correct base model.

    Uses the locally saved config.json (written by train.py alongside the adapter)
    to reconstruct the base model with the right num_labels, id2label, and label2id.
    This avoids the size mismatch that occurs when AutoPeftModel re-downloads the
    vanilla base model config (num_labels=2) from Hugging Face Hub.
    """
    peft_cfg = PeftConfig.from_pretrained(str(checkpoint))

    # Read the task-specific config saved during training (num_labels=77, etc.)
    local_config = AutoConfig.from_pretrained(str(checkpoint))

    base_model_name: str = peft_cfg.base_model_name_or_path or str(checkpoint)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        config=local_config,
    )
    return PeftModel.from_pretrained(base_model, str(checkpoint))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# load_model — returns (model, tokenizer) tuple used by evaluate/calibrate
# ---------------------------------------------------------------------------


def load_model(
    model_path: str | Path,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a saved tokenizer and sequence-classification model from disk.

    Delegates model loading to load_sequence_classifier, which transparently
    handles both standard HF and PEFT/LoRA checkpoints.

    Args:
        model_path: Directory containing the saved HF checkpoint or PEFT adapter files.

    Returns:
        ``(model, tokenizer)`` tuple ready for inference.

    Raises:
        FileNotFoundError: If *model_path* does not exist.
    """
    checkpoint = Path(model_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Model directory not found: '{checkpoint}'.")

    logger.info("Loading tokenizer from: %s", checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))

    logger.info("Loading model from: %s", checkpoint)
    model = load_sequence_classifier(checkpoint)

    return model, tokenizer


# ---------------------------------------------------------------------------
# build_inference_trainer
# ---------------------------------------------------------------------------


def build_inference_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    output_dir: str | Path,
    per_device_eval_batch_size: int = 16,
) -> Trainer:
    """Assemble a HF Trainer configured for inference-only (no training).

    Args:
        model: Pre-loaded sequence-classification model.
        tokenizer: Matching tokenizer; used to build ``DataCollatorWithPadding``.
        output_dir: Directory where Trainer writes its temporary outputs.
        per_device_eval_batch_size: Batch size per device during prediction.

    Returns:
        A ``transformers.Trainer`` ready to call ``.predict()``.
    """
    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_eval_batch_size=per_device_eval_batch_size,
        report_to="none",
        log_level="error",
        disable_tqdm=False,
    )
    # DataCollatorWithPadding is required: tokenize_dataframe uses padding=False,
    # so sequences have variable lengths that must be padded per-batch.
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    return Trainer(
        model=model,
        args=args,
        data_collator=data_collator,
    )
