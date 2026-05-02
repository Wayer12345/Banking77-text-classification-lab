"""Text and label preprocessing utilities for BBC topic classification."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable

import pandas as pd

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_WHITESPACE_RE = re.compile(r"\s+")
_ALLOWED_CONTROL_WHITESPACE = {"\n", "\t", "\r"}


def _is_missing(value: object) -> bool:
    """Return True for scalar missing values, otherwise False."""
    if value is None:
        return True

    is_missing = pd.isna(value)
    return isinstance(is_missing, bool) and is_missing


def normalize_unicode(text: str) -> str:
    """Normalize unicode text with NFKC."""
    return unicodedata.normalize("NFKC", text)


def strip_html(text: str) -> str:
    """Decode HTML entities and remove HTML tags."""
    unescaped = html.unescape(text)
    return _HTML_TAG_RE.sub(" ", unescaped)


def remove_urls(text: str) -> str:
    """Remove URL substrings and replace them with spaces."""
    return _URL_RE.sub(" ", text)


def remove_control_chars(text: str) -> str:
    """Drop unicode control characters except tab, newline, and carriage return."""
    cleaned_chars: list[str] = []
    for char in text:
        if unicodedata.category(char).startswith("C") and char not in _ALLOWED_CONTROL_WHITESPACE:
            continue
        cleaned_chars.append(char)
    return "".join(cleaned_chars)


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace runs into single spaces and trim boundaries."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_text(text: object) -> str:
    """Apply full text cleaning pipeline while preserving lexical content."""
    if _is_missing(text):
        return ""

    cleaned = str(text)
    cleaned = normalize_unicode(cleaned)
    cleaned = strip_html(cleaned)
    cleaned = remove_urls(cleaned)
    cleaned = remove_control_chars(cleaned)
    cleaned = normalize_whitespace(cleaned)
    return cleaned


def clean_label(label: object, lowercase: bool = True) -> str:
    """Normalize and optionally lowercase a target label."""
    if _is_missing(label):
        return ""

    cleaned = str(label)
    cleaned = normalize_unicode(cleaned)
    cleaned = normalize_whitespace(cleaned)
    cleaned = cleaned.strip()
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned


def clean_dataset(
    dataframe: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "category",
    drop_duplicates: bool = True,
    min_text_chars: int = 20,
    max_text_chars: int | None = None,
    lowercase_labels: bool = True,
) -> pd.DataFrame:
    """Clean dataset text/labels and return a filtered copy."""
    _validate_required_columns(dataframe, {text_column, label_column})

    cleaned_df = dataframe.copy(deep=True)
    cleaned_df[text_column] = cleaned_df[text_column].apply(clean_text)
    cleaned_df[label_column] = cleaned_df[label_column].apply(
        lambda value: clean_label(value, lowercase=lowercase_labels)
    )

    cleaned_df = cleaned_df.loc[cleaned_df[text_column] != ""]
    cleaned_df = cleaned_df.loc[cleaned_df[label_column] != ""]
    text_lengths = cleaned_df[text_column].astype(str).str.len()
    cleaned_df = cleaned_df.loc[text_lengths >= min_text_chars]

    if max_text_chars is not None:
        text_lengths = cleaned_df[text_column].astype(str).str.len()
        cleaned_df = cleaned_df.loc[text_lengths <= max_text_chars]

    if drop_duplicates:
        cleaned_df = cleaned_df.drop_duplicates(subset=[text_column], keep="first")

    cleaned_df = cleaned_df.reset_index(drop=True)
    if cleaned_df.empty:
        raise ValueError("Dataset is empty after cleaning.")

    return cleaned_df


def create_label_mapping(labels: Iterable[str]) -> dict[str, int]:
    """Build deterministic label-to-id mapping from unique non-empty labels."""
    filtered_labels = [
        normalized_label
        for label in labels
        if (normalized_label := clean_label(label, lowercase=True))
    ]
    unique_sorted_labels = sorted(set(filtered_labels))

    if not unique_sorted_labels:
        raise ValueError("Cannot create label mapping from empty labels.")

    return {label: idx for idx, label in enumerate(unique_sorted_labels)}


def apply_label_mapping(
    dataframe: pd.DataFrame,
    label_mapping: dict[str, int],
    label_column: str = "category",
    label_id_column: str = "label_id",
) -> pd.DataFrame:
    """Apply a label-to-id mapping and return a copied DataFrame with label ids."""
    _validate_required_columns(dataframe, {label_column})

    if not label_mapping:
        raise ValueError("label_mapping must not be empty.")

    mapped_df = dataframe.copy(deep=True)
    unknown_labels = sorted(set(mapped_df[label_column].unique()) - set(label_mapping.keys()))
    if unknown_labels:
        raise ValueError(f"Unknown labels found: {unknown_labels}")

    mapped_df[label_id_column] = [
        label_mapping[label]
        for label in mapped_df[label_column].astype(str).tolist()
    ]
    return mapped_df


def _validate_required_columns(dataframe: pd.DataFrame, required_columns: set[str]) -> None:
    """Validate required columns existence."""
    available_columns = set(dataframe.columns)
    missing_columns = sorted(required_columns - available_columns)
    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{missing_columns}. Available columns: {sorted(available_columns)}"
        )
