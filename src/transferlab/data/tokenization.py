"""Tokenization utilities for transformer-based text classification."""

import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    BatchEncoding,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
)


def _validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: set[str],
) -> None:
    """Raise ValueError listing missing and available columns if any required column is absent."""
    available = set(dataframe.columns)
    missing = required_columns - available
    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}. Available columns: {sorted(available)}."
        )


def build_tokenizer(
    model_name: str = "distilbert-base-uncased",
) -> PreTrainedTokenizerBase:
    """Load and return a pretrained tokenizer for *model_name* via AutoTokenizer."""
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_texts(
    texts: list[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
) -> BatchEncoding:
    """Tokenize *texts* with truncation and no padding.

    Padding is deferred to DataCollatorWithPadding at batch time.
    """
    if not texts:
        raise ValueError("'texts' must not be empty.")
    if max_length <= 0:
        raise ValueError(f"'max_length' must be positive, got {max_length}.")
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValueError(
                f"All elements of 'texts' must be strings; "
                f"element at index {i} is {type(text).__name__!r}."
            )
        if not text.strip():
            raise ValueError(
                f"'texts' must not contain empty or whitespace-only strings; "
                f"found such string at index {i}."
            )

    return tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=max_length,
    )


def tokenize_dataframe(
    dataframe: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    text_column: str = "text",
    label_id_column: str = "label_id",
    max_length: int = 512,
) -> Dataset:
    """Tokenize a labelled DataFrame and return a Dataset.

    Output columns: input_ids, attention_mask, labels.
    """
    if dataframe.empty:
        raise ValueError("'dataframe' must not be empty.")
    if max_length <= 0:
        raise ValueError(f"'max_length' must be positive, got {max_length}.")

    _validate_required_columns(dataframe, {text_column, label_id_column})

    if bool(dataframe[text_column].isna().any()) or bool(
        dataframe[text_column].str.strip().eq("").any()
    ):
        raise ValueError(
            f"Column '{text_column}' must not contain empty, whitespace-only, or null texts."
        )
    if bool(dataframe[label_id_column].isna().any()):
        raise ValueError(f"Column '{label_id_column}' must not contain NaN values.")

    dataset = Dataset.from_pandas(dataframe, preserve_index=False)

    def _tokenize_batch(batch: dict) -> dict:
        result = tokenizer(
            batch[text_column],
            truncation=True,
            padding=False,
            max_length=max_length,
        )
        return dict(result)

    dataset = dataset.map(_tokenize_batch, batched=True)

    if label_id_column != "labels":
        dataset = dataset.rename_column(label_id_column, "labels")

    keep = {"input_ids", "attention_mask", "labels"}
    columns_to_remove = [col for col in dataset.column_names if col not in keep]
    if columns_to_remove:
        dataset = dataset.remove_columns(columns_to_remove)

    return dataset


def build_data_collator(tokenizer: PreTrainedTokenizerBase) -> DataCollatorWithPadding:
    """Return a DataCollatorWithPadding that pads sequences to the longest in each batch."""
    return DataCollatorWithPadding(tokenizer=tokenizer)
