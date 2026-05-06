"""Tests for src/transferlab/dapt/mlm_trainer.py.

Covers build_mlm_dataset, build_mlm_data_collator, and build_mlm_trainer.
No real model downloads are performed — a lightweight FakeTokenizer is used
wherever tokenization is required and heavy HF objects are monkeypatched.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from datasets import Dataset
from transformers import Trainer

from transferlab.dapt.mlm_trainer import (
    build_mlm_data_collator,
    build_mlm_dataset,
    build_mlm_trainer,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


class FakeTokenizer:
    """Minimal callable tokenizer — returns fixed input_ids/attention_mask."""

    def __call__(
        self,
        texts: list[str],
        truncation: bool = False,
        padding: bool | str = False,
        max_length: int = 512,
    ) -> dict:
        n = len(texts)
        return {
            "input_ids": [[1, 2, 3]] * n,
            "attention_mask": [[1, 1, 1]] * n,
        }


@pytest.fixture
def fake_tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "I need to dispute a card transaction from last week.",
                "What are the wire transfer fees for international payments?",
                "How do I increase my daily transfer limit in the app?",
            ]
        }
    )


# ---------------------------------------------------------------------------
# build_mlm_dataset — success path
# ---------------------------------------------------------------------------


def test_build_mlm_dataset_success(
    sample_df: pd.DataFrame,
    fake_tokenizer: FakeTokenizer,
) -> None:
    dataset = build_mlm_dataset(sample_df, fake_tokenizer)

    assert isinstance(dataset, Dataset)
    assert "input_ids" in dataset.column_names
    assert "attention_mask" in dataset.column_names
    assert len(dataset) == len(sample_df)
    # raw text column must be removed
    assert "text" not in dataset.column_names


# ---------------------------------------------------------------------------
# build_mlm_dataset — empty / whitespace text filtering
# ---------------------------------------------------------------------------


def test_build_mlm_dataset_drops_empty_texts(fake_tokenizer: FakeTokenizer) -> None:
    df = pd.DataFrame({"text": ["", "   ", "Valid customer support utterance."]})

    dataset = build_mlm_dataset(df, fake_tokenizer)

    # Only the one valid text survives
    assert len(dataset) == 1


# ---------------------------------------------------------------------------
# build_mlm_dataset — error paths
# ---------------------------------------------------------------------------


def test_build_mlm_dataset_empty_dataframe(fake_tokenizer: FakeTokenizer) -> None:
    df = pd.DataFrame({"text": pd.Series([], dtype=str)})

    with pytest.raises(ValueError, match="empty"):
        build_mlm_dataset(df, fake_tokenizer)


def test_build_mlm_dataset_missing_text_column(fake_tokenizer: FakeTokenizer) -> None:
    df = pd.DataFrame({"body": ["Some customer query text."]})

    with pytest.raises(ValueError, match="(?i)(text|column|available)"):
        build_mlm_dataset(df, fake_tokenizer, text_column="text")


def test_build_mlm_dataset_invalid_max_length(
    sample_df: pd.DataFrame,
    fake_tokenizer: FakeTokenizer,
) -> None:
    with pytest.raises(ValueError, match="max_length"):
        build_mlm_dataset(sample_df, fake_tokenizer, max_length=0)

    with pytest.raises(ValueError, match="max_length"):
        build_mlm_dataset(sample_df, fake_tokenizer, max_length=-1)


def test_build_mlm_dataset_all_empty_texts_raises(fake_tokenizer: FakeTokenizer) -> None:
    df = pd.DataFrame({"text": ["", "   ", "\t"]})

    with pytest.raises(ValueError, match="(?i)(no valid|non-empty)"):
        build_mlm_dataset(df, fake_tokenizer)


# ---------------------------------------------------------------------------
# build_mlm_data_collator — invalid probability
# ---------------------------------------------------------------------------


def test_build_mlm_data_collator_invalid_probability() -> None:
    # Validation fires before the tokenizer is used, so a MagicMock is enough
    fake_tok = MagicMock()

    for bad_prob in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="mlm_probability"):
            build_mlm_data_collator(fake_tok, mlm_probability=bad_prob)


def test_build_mlm_data_collator_valid_probability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid probability delegates to DataCollatorForLanguageModeling."""
    mock_collator_cls = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(
        "transferlab.dapt.mlm_trainer.DataCollatorForLanguageModeling",
        mock_collator_cls,
    )
    fake_tok = MagicMock()

    result = build_mlm_data_collator(fake_tok, mlm_probability=0.15)

    mock_collator_cls.assert_called_once_with(
        tokenizer=fake_tok,
        mlm=True,
        mlm_probability=0.15,
    )
    assert result is mock_collator_cls.return_value


# ---------------------------------------------------------------------------
# build_mlm_trainer — returns Trainer without calling .train()
# ---------------------------------------------------------------------------


def test_build_mlm_trainer_returns_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Patch DataCollatorForLanguageModeling so no real tokenizer is required
    monkeypatch.setattr(
        "transferlab.dapt.mlm_trainer.DataCollatorForLanguageModeling",
        MagicMock(return_value=MagicMock()),
    )

    # Capture the Trainer constructor call
    mock_trainer_instance = MagicMock(spec=Trainer)
    mock_trainer_cls = MagicMock(return_value=mock_trainer_instance)
    monkeypatch.setattr("transferlab.dapt.mlm_trainer.Trainer", mock_trainer_cls)

    fake_model = MagicMock()
    fake_tokenizer = MagicMock()
    train_ds = Dataset.from_dict({"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]]})
    eval_ds = Dataset.from_dict({"input_ids": [[4, 5, 6]], "attention_mask": [[1, 1, 1]]})

    result = build_mlm_trainer(
        model=fake_model,
        tokenizer=fake_tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        output_dir=str(tmp_path / "dapt_output"),
    )

    # Trainer was constructed exactly once
    mock_trainer_cls.assert_called_once()

    # Return value is the Trainer instance
    assert result is mock_trainer_instance

    # train() must NOT be called inside build_mlm_trainer
    mock_trainer_instance.train.assert_not_called()
