"""Tests for src/transferlab/data/robustness.py."""

import pandas as pd
import pytest

from transferlab.data.robustness import (
    corrupt_text,
    create_noisy_dataframe,
    introduce_char_typos,
    normalize_whitespace,
    remove_punctuation,
    truncate_text,
    word_dropout,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_LONG_TEXT = (
    "The quick brown fox jumps over the lazy dog near the river bank "
    "while the sun sets behind the mountains and birds fly south"
)


def _make_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "I still have not received my new debit card and it should have arrived already.",
                "Can you explain why my international wire transfer fee was higher than usual?",
                "What is my checking account balance after yesterday's salary deposit?",
            ],
            "category": ["card_arrival", "transfer_fee", "balance"],
            "label_id": [0, 1, 2],
        }
    )


# ---------------------------------------------------------------------------
# normalize_whitespace
# ---------------------------------------------------------------------------


def test_normalize_whitespace() -> None:
    result = normalize_whitespace("  hello   world\nagain ")
    assert result == "hello world again"


# ---------------------------------------------------------------------------
# introduce_char_typos
# ---------------------------------------------------------------------------


def test_introduce_char_typos_is_deterministic_with_seed() -> None:
    first = introduce_char_typos(_LONG_TEXT, typo_probability=0.3, random_seed=7)
    second = introduce_char_typos(_LONG_TEXT, typo_probability=0.3, random_seed=7)
    assert first == second


def test_introduce_char_typos_changes_text_with_high_probability() -> None:
    result = introduce_char_typos(_LONG_TEXT, typo_probability=1.0, random_seed=0)
    assert result != _LONG_TEXT


def test_introduce_char_typos_rejects_invalid_probability() -> None:
    with pytest.raises(ValueError):
        introduce_char_typos("hello", typo_probability=-0.1)
    with pytest.raises(ValueError):
        introduce_char_typos("hello", typo_probability=1.1)


# ---------------------------------------------------------------------------
# word_dropout
# ---------------------------------------------------------------------------


def test_word_dropout_is_deterministic_with_seed() -> None:
    first = word_dropout(_LONG_TEXT, dropout_probability=0.5, random_seed=42)
    second = word_dropout(_LONG_TEXT, dropout_probability=0.5, random_seed=42)
    assert first == second


def test_word_dropout_removes_some_words_with_high_probability() -> None:
    result = word_dropout(_LONG_TEXT, dropout_probability=0.9, random_seed=0)
    original_count = len(_LONG_TEXT.split())
    result_count = len(result.split())
    assert result_count <= original_count
    assert result_count >= 1


def test_word_dropout_rejects_invalid_probability() -> None:
    with pytest.raises(ValueError):
        word_dropout("hello world", dropout_probability=-0.1)
    with pytest.raises(ValueError):
        word_dropout("hello world", dropout_probability=1.1)


# ---------------------------------------------------------------------------
# truncate_text
# ---------------------------------------------------------------------------


def test_truncate_text() -> None:
    result = truncate_text("one two three four five", max_words=3)
    assert result == "one two three"


def test_truncate_text_rejects_invalid_max_words() -> None:
    with pytest.raises(ValueError):
        truncate_text("hello world", max_words=0)


# ---------------------------------------------------------------------------
# remove_punctuation
# ---------------------------------------------------------------------------


def test_remove_punctuation() -> None:
    result = remove_punctuation("Hello, world! Price: $99.")
    assert "Hello" in result
    assert "world" in result
    assert "Price" in result
    assert "99" in result
    # No punctuation characters remain
    punctuation_chars = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
    assert not punctuation_chars.intersection(set(result))


# ---------------------------------------------------------------------------
# corrupt_text
# ---------------------------------------------------------------------------


def test_corrupt_text_clean_returns_original() -> None:
    text = "Some customer banking query text here."
    assert corrupt_text(text, noise_type="clean") == text


def test_corrupt_text_unknown_noise_type() -> None:
    with pytest.raises(ValueError):
        corrupt_text("hello", noise_type="unknown_noise")


# ---------------------------------------------------------------------------
# create_noisy_dataframe
# ---------------------------------------------------------------------------


def test_create_noisy_dataframe_success_typos() -> None:
    original_df = _make_dataframe()
    original_texts = original_df["text"].tolist()

    result = create_noisy_dataframe(original_df, noise_type="typos", random_seed=42)

    assert len(result) == len(original_df)
    assert "original_text" in result.columns
    assert "noise_type" in result.columns
    assert (result["noise_type"] == "typos").all()
    # Input DataFrame must not be mutated
    assert original_df["text"].tolist() == original_texts


def test_create_noisy_dataframe_clean_keeps_text() -> None:
    df = _make_dataframe()
    result = create_noisy_dataframe(df, noise_type="clean", random_seed=0)

    assert (result["text"] == df["text"].values).all()
    assert (result["original_text"] == df["text"].values).all()


def test_create_noisy_dataframe_missing_text_column() -> None:
    df = pd.DataFrame({"content": ["some text"], "label_id": [0]})
    with pytest.raises(ValueError):
        create_noisy_dataframe(df, text_column="text")


def test_create_noisy_dataframe_empty_dataframe() -> None:
    empty_df = pd.DataFrame({"text": [], "category": [], "label_id": []})
    with pytest.raises(ValueError):
        create_noisy_dataframe(empty_df)


def test_create_noisy_dataframe_is_reproducible() -> None:
    df = _make_dataframe()
    first = create_noisy_dataframe(df, noise_type="typos", random_seed=99)
    second = create_noisy_dataframe(df, noise_type="typos", random_seed=99)
    pd.testing.assert_frame_equal(first, second)
