"""Tests for src/transferlab/data/tokenization.py."""

import pandas as pd
import pytest
from datasets import Dataset
from transformers import BatchEncoding, DataCollatorWithPadding, PreTrainedTokenizerBase

from transferlab.data.tokenization import (
    build_data_collator,
    build_tokenizer,
    tokenize_dataframe,
    tokenize_texts,
)

MODEL_NAME = "distilbert-base-uncased"


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerBase:
    return build_tokenizer(MODEL_NAME)


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "Why was my contactless payment declined at the store?",
                "When should I expect my new debit card to arrive?",
                "Can you confirm my savings account balance after my deposit?",
            ],
            "category": ["transfer_fee", "card_arrival", "balance"],
            "label_id": [0, 1, 2],
        }
    )


# ---------------------------------------------------------------------------
# build_tokenizer
# ---------------------------------------------------------------------------


def test_build_tokenizer_returns_tokenizer(tokenizer: PreTrainedTokenizerBase) -> None:
    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    assert tokenizer.name_or_path == MODEL_NAME


# ---------------------------------------------------------------------------
# tokenize_texts
# ---------------------------------------------------------------------------


def test_tokenize_texts_success(tokenizer: PreTrainedTokenizerBase) -> None:
    texts = [
        "Why was my contactless payment declined at the store?",
        "When should I expect my new debit card to arrive?",
    ]
    result = tokenize_texts(texts, tokenizer)

    assert isinstance(result, BatchEncoding)
    assert "input_ids" in result
    assert "attention_mask" in result
    assert len(result["input_ids"]) == len(texts)


def test_tokenize_texts_does_not_pad_by_default(tokenizer: PreTrainedTokenizerBase) -> None:
    texts = [
        "Short text.",
        "This is a much longer text with many more words that should produce more tokens.",
    ]
    result = tokenize_texts(texts, tokenizer)

    lengths = [len(ids) for ids in result["input_ids"]]
    assert lengths[0] != lengths[1], (
        "Expected different sequence lengths (padding=False), but got equal lengths."
    )


def test_tokenize_texts_truncates_to_max_length(tokenizer: PreTrainedTokenizerBase) -> None:
    long_text = "word " * 200
    max_length = 16
    result = tokenize_texts([long_text], tokenizer, max_length=max_length)

    assert len(result["input_ids"][0]) <= max_length


def test_tokenize_texts_rejects_empty_texts_list(tokenizer: PreTrainedTokenizerBase) -> None:
    with pytest.raises(ValueError):
        tokenize_texts([], tokenizer)


def test_tokenize_texts_rejects_non_string_items(tokenizer: PreTrainedTokenizerBase) -> None:
    with pytest.raises(ValueError):
        tokenize_texts(["valid", 123], tokenizer)  # type: ignore[list-item]


def test_tokenize_texts_rejects_invalid_max_length(tokenizer: PreTrainedTokenizerBase) -> None:
    with pytest.raises(ValueError):
        tokenize_texts(["some text"], tokenizer, max_length=0)


# ---------------------------------------------------------------------------
# tokenize_dataframe
# ---------------------------------------------------------------------------


def test_tokenize_dataframe_success(
    tokenizer: PreTrainedTokenizerBase,
    sample_dataframe: pd.DataFrame,
) -> None:
    result = tokenize_dataframe(sample_dataframe, tokenizer)

    assert isinstance(result, Dataset)
    assert "input_ids" in result.column_names
    assert "attention_mask" in result.column_names
    assert "labels" in result.column_names

    assert result["labels"] == sample_dataframe["label_id"].tolist()

    for removed_col in ("text", "category", "label_id"):
        assert removed_col not in result.column_names


def test_tokenize_dataframe_missing_columns(tokenizer: PreTrainedTokenizerBase) -> None:
    df = pd.DataFrame({"body": ["Some customer query."], "label_id": [0]})
    with pytest.raises(ValueError, match="(?i)(missing|available)"):
        tokenize_dataframe(df, tokenizer)


def test_tokenize_dataframe_empty_dataframe(tokenizer: PreTrainedTokenizerBase) -> None:
    df = pd.DataFrame({"text": [], "label_id": []})
    with pytest.raises(ValueError):
        tokenize_dataframe(df, tokenizer)


def test_tokenize_dataframe_rejects_empty_text_values(
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    df = pd.DataFrame(
        {
            "text": ["Valid text.", "", "   "],
            "label_id": [0, 1, 2],
        }
    )
    with pytest.raises(ValueError):
        tokenize_dataframe(df, tokenizer)


def test_tokenize_dataframe_rejects_nan_labels(tokenizer: PreTrainedTokenizerBase) -> None:
    df = pd.DataFrame(
        {
            "text": ["Some text.", "Another text."],
            "label_id": [0, None],
        }
    )
    with pytest.raises(ValueError):
        tokenize_dataframe(df, tokenizer)


def test_tokenize_dataframe_rejects_invalid_max_length(
    tokenizer: PreTrainedTokenizerBase,
    sample_dataframe: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError):
        tokenize_dataframe(sample_dataframe, tokenizer, max_length=0)


# ---------------------------------------------------------------------------
# build_data_collator
# ---------------------------------------------------------------------------


def test_build_data_collator_returns_collator(tokenizer: PreTrainedTokenizerBase) -> None:
    collator = build_data_collator(tokenizer)
    assert isinstance(collator, DataCollatorWithPadding)


def test_data_collator_pads_batch_dynamically(tokenizer: PreTrainedTokenizerBase) -> None:
    texts = [
        "Short.",
        "This is a somewhat longer sentence with more tokens.",
    ]
    encoding = tokenize_texts(texts, tokenizer)

    examples = [
        {
            "input_ids": encoding["input_ids"][i],
            "attention_mask": encoding["attention_mask"][i],
            "labels": i,
        }
        for i in range(len(texts))
    ]

    collator = build_data_collator(tokenizer)
    batch = collator(examples)

    padded_lengths = [len(ids) for ids in batch["input_ids"].tolist()]
    assert len(set(padded_lengths)) == 1, (
        "All sequences in batch should have equal length after padding."
    )
    assert "attention_mask" in batch
