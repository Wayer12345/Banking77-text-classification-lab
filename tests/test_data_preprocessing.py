"""Tests for text and label preprocessing utilities."""

from __future__ import annotations

import pandas as pd
import pytest

from transferlab.data.preprocessing import (
    apply_label_mapping,
    clean_dataset,
    clean_label,
    clean_text,
    create_label_mapping,
    normalize_unicode,
    normalize_whitespace,
    remove_control_chars,
    remove_urls,
    strip_html,
)


def test_normalize_unicode_nfkc() -> None:
    text = "Price is 10\u338f"
    assert normalize_unicode(text) == "Price is 10kg"


def test_strip_html_removes_tags_and_unescapes_entities() -> None:
    assert normalize_whitespace(strip_html("<p>BBC &amp; News</p>")) == "BBC & News"


def test_remove_urls_removes_http_https_and_www() -> None:
    text = (
        "Visit https://example.com now and "
        "http://example.com later or www.example.com tomorrow."
    )
    cleaned = remove_urls(text)
    normalized = normalize_whitespace(cleaned)

    assert "https://example.com" not in cleaned
    assert "http://example.com" not in cleaned
    assert "www.example.com" not in cleaned
    assert normalized == "Visit now and later or tomorrow."


def test_remove_control_chars_removes_bad_chars() -> None:
    text = "a\x00b\x08c"
    assert remove_control_chars(text) == "abc"


def test_remove_control_chars_preserves_normal_whitespace() -> None:
    text = "line1\nline2\tindented\rline3"
    cleaned = remove_control_chars(text)
    assert cleaned == text


def test_normalize_whitespace_collapses_spaces() -> None:
    text = "  hello   world\nnew\tline  "
    assert normalize_whitespace(text) == "hello world new line"


def test_clean_text_full_pipeline() -> None:
    text = "  <p>BBC &amp; News</p>\x00 visit https://example.com\t now  "
    assert clean_text(text) == "BBC & News visit now"


def test_clean_text_preserves_case_punctuation_numbers_and_stopwords() -> None:
    text = "Apple's iPhone 15 costs $999, and it is popular!"
    cleaned = clean_text(text)

    assert "Apple's" in cleaned
    assert "15" in cleaned
    assert "$999" in cleaned
    assert "," in cleaned
    assert "!" in cleaned
    assert "and" in cleaned
    assert "it" in cleaned
    assert "is" in cleaned


@pytest.mark.parametrize("value", [None, pd.NA, float("nan")])
def test_clean_text_handles_none_and_nan(value: object) -> None:
    assert clean_text(value) == ""


def test_clean_label_lowercase_and_strip() -> None:
    assert clean_label("  SPORT  ") == "sport"


@pytest.mark.parametrize("value", [None, pd.NA, float("nan")])
def test_clean_label_handles_none_and_nan(value: object) -> None:
    assert clean_label(value) == ""


def test_clean_dataset_success() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["SPORT", "BUSINESS"],
            "text": [
                "  <p>The team won 3-1, and it was amazing!</p>\x00 https://example.com  ",
                "  Markets rallied today, and investors were optimistic.  ",
            ],
        }
    )

    cleaned = clean_dataset(dataframe, min_text_chars=10)

    assert isinstance(cleaned, pd.DataFrame)
    assert list(cleaned.index) == [0, 1]
    assert cleaned["category"].tolist() == ["sport", "business"]
    assert cleaned["text"].tolist() == [
        "The team won 3-1, and it was amazing!",
        "Markets rallied today, and investors were optimistic.",
    ]


def test_clean_dataset_does_not_mutate_input() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["SPORT"],
            "text": ["  <p>Long valid text for mutation check.</p>  "],
        }
    )
    original = dataframe.copy(deep=True)

    _ = clean_dataset(dataframe, min_text_chars=5)

    pd.testing.assert_frame_equal(dataframe, original)


def test_clean_dataset_drops_empty_texts_and_labels() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["sport", "", "business", "   ", "tech"],
            "text": [
                "This text is long enough to keep.",
                "Another valid text that should drop because label is empty.",
                None,
                "Valid text but blank label should drop.",
                "   ",
            ],
        }
    )

    cleaned = clean_dataset(dataframe, min_text_chars=10)
    assert cleaned["category"].tolist() == ["sport"]
    assert cleaned["text"].tolist() == ["This text is long enough to keep."]


def test_clean_dataset_drops_too_short_texts() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["sport", "sport"],
            "text": [
                "Too short text",
                "This sentence is definitely longer than twenty chars.",
            ],
        }
    )

    cleaned = clean_dataset(dataframe, min_text_chars=20)
    assert cleaned["text"].tolist() == ["This sentence is definitely longer than twenty chars."]


def test_clean_dataset_respects_max_text_chars() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["sport", "business"],
            "text": [
                "This text should stay.",
                "This text is intentionally far too long for the configured maximum.",
            ],
        }
    )

    cleaned = clean_dataset(dataframe, min_text_chars=5, max_text_chars=30)
    assert cleaned["text"].tolist() == ["This text should stay."]


def test_clean_dataset_drops_duplicate_texts_after_cleaning() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["sport", "sport", "business"],
            "text": [
                " <p>Same text</p> ",
                "Same text",
                "Unique long-enough text remains after cleaning.",
            ],
        }
    )

    cleaned = clean_dataset(dataframe, min_text_chars=5)
    assert cleaned["text"].tolist() == [
        "Same text",
        "Unique long-enough text remains after cleaning.",
    ]


def test_clean_dataset_missing_columns() -> None:
    dataframe = pd.DataFrame({"headline": ["Some text"]})

    with pytest.raises(ValueError, match="(?i)missing.*available"):
        clean_dataset(dataframe)


def test_clean_dataset_raises_when_all_rows_removed() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["", None],
            "text": ["   ", None],
        }
    )

    with pytest.raises(ValueError, match="empty after cleaning"):
        clean_dataset(dataframe, min_text_chars=1)


def test_clean_dataset_does_not_remove_numbers_punctuation_or_stopwords() -> None:
    dataframe = pd.DataFrame(
        {
            "category": ["sport"],
            "text": ["The team won 3-1, and it was amazing!"],
        }
    )

    cleaned = clean_dataset(dataframe, min_text_chars=5)
    text = cleaned.loc[0, "text"]
    assert "3-1" in text
    assert "," in text
    assert "!" in text
    assert "and" in text


def test_create_label_mapping_sorted_and_stable() -> None:
    labels = ["sport", "business", "sport", "tech"]
    assert create_label_mapping(labels) == {"business": 0, "sport": 1, "tech": 2}


def test_create_label_mapping_ignores_empty_labels() -> None:
    labels = ["sport", "", "business"]
    assert create_label_mapping(labels) == {"business": 0, "sport": 1}


@pytest.mark.parametrize("labels", [[], ["", "   ", None, pd.NA]])
def test_create_label_mapping_empty_labels(labels: list[object]) -> None:
    with pytest.raises(ValueError, match="empty labels"):
        create_label_mapping(labels)


def test_apply_label_mapping_success() -> None:
    dataframe = pd.DataFrame({"category": ["sport", "business"]})
    mapping = {"business": 0, "sport": 1}

    mapped = apply_label_mapping(dataframe, mapping)
    assert mapped["label_id"].tolist() == [1, 0]


def test_apply_label_mapping_does_not_mutate_input() -> None:
    dataframe = pd.DataFrame({"category": ["sport"]})
    original = dataframe.copy(deep=True)

    _ = apply_label_mapping(dataframe, {"sport": 0})

    pd.testing.assert_frame_equal(dataframe, original)
    assert "label_id" not in dataframe.columns


def test_apply_label_mapping_unknown_label() -> None:
    dataframe = pd.DataFrame({"category": ["sport", "tech"]})
    mapping = {"sport": 0}

    with pytest.raises(ValueError, match="(?i)unknown label"):
        apply_label_mapping(dataframe, mapping)


def test_apply_label_mapping_missing_label_column() -> None:
    dataframe = pd.DataFrame({"text": ["sample"]})

    with pytest.raises(ValueError, match="Missing required columns"):
        apply_label_mapping(dataframe, {"sport": 0})


def test_apply_label_mapping_empty_mapping() -> None:
    dataframe = pd.DataFrame({"category": ["sport"]})

    with pytest.raises(ValueError, match="must not be empty"):
        apply_label_mapping(dataframe, {})
