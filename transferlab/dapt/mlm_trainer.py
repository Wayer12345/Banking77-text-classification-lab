"""Building blocks for Domain-Adaptive Pretraining (DAPT) via masked language modeling."""

import logging

import pandas as pd
from datasets import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


def build_mlm_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """Load and return a tokenizer for masked language modeling."""
    return AutoTokenizer.from_pretrained(model_name)


def build_mlm_model(model_name: str) -> PreTrainedModel:
    """Load and return a model head suitable for masked language modeling."""
    return AutoModelForMaskedLM.from_pretrained(model_name)


def build_mlm_dataset(
    dataframe: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    text_column: str = "text",
    max_length: int = 512,
) -> Dataset:
    """Tokenize a DataFrame of raw texts into a Dataset for MLM.

    Args:
        dataframe: Source DataFrame containing the text column.
        tokenizer: Tokenizer matching the target MLM model.
        text_column: Name of the column that holds the raw text.
        max_length: Maximum token sequence length (truncation applied).

    Returns:
        ``datasets.Dataset`` with ``input_ids`` and ``attention_mask`` columns only.

    Raises:
        ValueError: If ``max_length`` is non-positive, the DataFrame is empty,
            the ``text_column`` is missing, or no valid texts remain after filtering.
    """
    if max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}.")
    if dataframe.empty:
        raise ValueError("dataframe is empty.")
    if text_column not in dataframe.columns:
        raise ValueError(
            f"Column '{text_column}' not found in dataframe. Available: {list(dataframe.columns)}."
        )

    mask = dataframe[text_column].astype(str).str.strip().ne("")
    cleaned = dataframe.loc[mask, [text_column]].copy()

    if cleaned.empty:
        raise ValueError(
            f"No valid (non-empty) texts found in column '{text_column}' after filtering."
        )

    dropped = len(dataframe) - len(cleaned)
    logger.info("Building MLM dataset from %d texts (dropped %d empty).", len(cleaned), dropped)

    hf_dataset = Dataset.from_dict({text_column: cleaned[text_column].tolist()})

    def _tokenize(batch: dict) -> dict:
        return tokenizer(
            batch[text_column],
            truncation=True,
            padding=False,
            max_length=max_length,
        )

    tokenized = hf_dataset.map(
        _tokenize,
        batched=True,
        remove_columns=[text_column],
    )

    return tokenized


def build_mlm_data_collator(
    tokenizer: PreTrainedTokenizerBase,
    mlm_probability: float = 0.15,
) -> DataCollatorForLanguageModeling:
    """Return a data collator that applies dynamic padding and random token masking.

    Raises:
        ValueError: If ``mlm_probability`` is not in the open interval (0, 1).
    """
    if not (0 < mlm_probability < 1):
        raise ValueError(f"mlm_probability must be in (0, 1), got {mlm_probability}.")

    return DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
    )


def build_mlm_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    output_dir: str,
    learning_rate: float = 5e-5,
    per_device_train_batch_size: int = 16,
    per_device_eval_batch_size: int = 16,
    num_train_epochs: int = 3,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    mlm_probability: float = 0.15,
    logging_steps: int = 50,
    save_total_limit: int = 2,
) -> Trainer:
    """Build and return a configured HF Trainer for MLM pretraining.

    Assembles ``DataCollatorForLanguageModeling``, ``TrainingArguments``, and
    ``Trainer``. The caller is responsible for calling ``trainer.train()`` and
    saving the resulting checkpoint.

    Args:
        model: Pre-loaded ``AutoModelForMaskedLM`` instance.
        tokenizer: Matching tokenizer.
        train_dataset: Tokenized training dataset (``input_ids`` / ``attention_mask``).
        eval_dataset: Tokenized evaluation dataset.
        output_dir: Directory where checkpoints will be written.
        learning_rate: Peak learning rate for AdamW.
        per_device_train_batch_size: Batch size per device during training.
        per_device_eval_batch_size: Batch size per device during evaluation.
        num_train_epochs: Total number of training epochs.
        weight_decay: L2 regularisation applied to non-bias/norm parameters.
        warmup_ratio: Fraction of total steps used for linear LR warm-up.
        mlm_probability: Fraction of tokens randomly masked per step.
        logging_steps: Update steps between consecutive loss log entries.
        save_total_limit: Maximum number of checkpoints retained on disk.

    Returns:
        A ``transformers.Trainer`` instance ready for ``.train()``.
    """
    data_collator = build_mlm_data_collator(tokenizer, mlm_probability=mlm_probability)

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=logging_steps,
        save_total_limit=save_total_limit,
        report_to="none",
    )

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
    )
