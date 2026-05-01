"""Shared model-loading primitives for inference, evaluation, and calibration.

Provides a single source of truth for loading a saved HF checkpoint and
assembling an inference-only Trainer.  All scripts (evaluate.py, calibrate.py,
predict.py, …) should import from here instead of keeping their own copies.
"""

from __future__ import annotations

import logging
from pathlib import Path

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


def load_model(
    model_path: str | Path,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a saved tokenizer and sequence-classification model from disk.

    Args:
        model_path: Directory containing the saved HF checkpoint
            (model weights + tokenizer files).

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
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint))

    return model, tokenizer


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
