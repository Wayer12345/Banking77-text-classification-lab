"""
Text corruption utilities for robustness evaluation.

Provides pure functions for generating noisy text variants from clean text.
Use these functions to stress-test a classifier without involving models or configs.
"""

import random
import re
import string

import pandas as pd

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _validate_probability(value: float, name: str) -> None:
    """Raise ValueError if *value* is outside [0, 1]."""
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


def _validate_required_columns(dataframe: pd.DataFrame, required_columns: list[str]) -> None:
    """Raise ValueError if any column in *required_columns* is missing from *dataframe*."""
    missing = [col for col in required_columns if col not in dataframe.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required column(s): {missing}")


# ---------------------------------------------------------------------------
# Public text transformation functions
# ---------------------------------------------------------------------------


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespace into a single space and strip the result."""
    return re.sub(r"\s+", " ", text).strip()


def introduce_char_typos(
    text: str,
    typo_probability: float = 0.05,
    random_seed: int | None = None,
) -> str:
    """
    Randomly introduce character-level typos into *text*.

    Each character that is not whitespace may be independently affected.
    Possible mutations: swap with the next character, delete the character,
    or replace it with a random lowercase letter.

    Short or empty texts are returned unchanged.
    At least one character is guaranteed to remain after all deletions.
    """
    _validate_probability(typo_probability, "typo_probability")

    if len(text) < 2:
        return text

    rng = random.Random(random_seed)
    chars = list(text)
    # Iterate over a stable set of indices; track offset caused by deletions.
    indices = list(range(len(chars)))
    deleted: set[int] = set()
    ops: list[tuple[int, str]] = []  # (original_index, operation)

    for i in indices:
        if chars[i].isspace():
            continue
        if rng.random() < typo_probability:
            op = rng.choice(["swap", "delete", "replace"])
            ops.append((i, op))

    for i, op in ops:
        if i in deleted:
            continue

        if op == "swap":
            # Find the next non-deleted character to swap with.
            j = i + 1
            while j < len(chars) and j in deleted:
                j += 1
            if j < len(chars):
                chars[i], chars[j] = chars[j], chars[i]

        elif op == "delete":
            # Never delete the very last remaining character.
            non_deleted_count = len(chars) - len(deleted)
            if non_deleted_count > 1:
                deleted.add(i)

        elif op == "replace":
            chars[i] = rng.choice(string.ascii_lowercase)

    result = "".join(c for idx, c in enumerate(chars) if idx not in deleted)
    # Guard against accidentally emptying the string.
    return result if result else text


def word_dropout(
    text: str,
    dropout_probability: float = 0.1,
    random_seed: int | None = None,
) -> str:
    """
    Randomly drop words from *text*.

    Splits on whitespace and independently removes each word with probability
    *dropout_probability*. If only one word exists, it is always kept.
    If all words would be removed, one randomly chosen original word is kept.
    """
    _validate_probability(dropout_probability, "dropout_probability")

    words = text.split()
    if len(words) <= 1:
        return text

    rng = random.Random(random_seed)
    kept = [w for w in words if rng.random() >= dropout_probability]

    if not kept:
        kept = [rng.choice(words)]

    return " ".join(kept)


def truncate_text(text: str, max_words: int = 50) -> str:
    """
    Keep only the first *max_words* words of *text*.

    Returns the original text when it contains *max_words* words or fewer.
    """
    if max_words <= 0:
        raise ValueError(f"max_words must be > 0, got {max_words!r}")

    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def remove_punctuation(text: str) -> str:
    """
    Remove all punctuation characters from *text* and normalise whitespace.

    Intended as a stress-test for the classifier, not as training preprocessing.
    """
    table = str.maketrans("", "", string.punctuation)
    return normalize_whitespace(text.translate(table))


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_SUPPORTED_NOISE_TYPES = frozenset(
    {"typos", "word_dropout", "truncate", "remove_punctuation", "clean"}
)


def corrupt_text(
    text: str,
    noise_type: str,
    random_seed: int | None = None,
    typo_probability: float = 0.05,
    dropout_probability: float = 0.1,
    max_words: int = 50,
) -> str:
    """
    Apply a single noise transformation to *text*.

    Supported *noise_type* values: "typos", "word_dropout", "truncate",
    "remove_punctuation", "clean". Raises ValueError for unknown types.
    """
    if noise_type not in _SUPPORTED_NOISE_TYPES:
        raise ValueError(
            f"Unknown noise_type {noise_type!r}. Supported types: {sorted(_SUPPORTED_NOISE_TYPES)}"
        )

    if noise_type == "clean":
        return text
    if noise_type == "typos":
        return introduce_char_typos(
            text, typo_probability=typo_probability, random_seed=random_seed
        )
    if noise_type == "word_dropout":
        return word_dropout(text, dropout_probability=dropout_probability, random_seed=random_seed)
    if noise_type == "truncate":
        return truncate_text(text, max_words=max_words)
    # noise_type == "remove_punctuation"
    return remove_punctuation(text)


# ---------------------------------------------------------------------------
# DataFrame-level function
# ---------------------------------------------------------------------------


def create_noisy_dataframe(
    dataframe: pd.DataFrame,
    text_column: str = "text",
    noise_type: str = "typos",
    random_seed: int = 42,
    typo_probability: float = 0.05,
    dropout_probability: float = 0.1,
    max_words: int = 50,
) -> pd.DataFrame:
    """
    Return a copy of *dataframe* with a noisy version of *text_column*.

    Each row receives a deterministic per-row seed derived from *random_seed*
    so results are fully reproducible. The returned DataFrame adds two columns:
    - ``original_text``: the unmodified text before corruption.
    - ``noise_type``: the noise type string used.

    The original *dataframe* is never mutated.

    Args:
        dataframe: Input DataFrame; must be non-empty and contain *text_column*.
        text_column: Name of the column holding raw text.
        noise_type: One of "typos", "word_dropout", "truncate",
            "remove_punctuation", or "clean".
        random_seed: Base seed; row *i* uses seed ``random_seed + i``.
        typo_probability: Per-character typo probability (used for "typos").
        dropout_probability: Per-word dropout probability (used for "word_dropout").
        max_words: Maximum words to keep (used for "truncate").

    Returns:
        New DataFrame with noisy text and provenance columns.
    """
    if dataframe.empty:
        raise ValueError("Input DataFrame is empty.")

    _validate_required_columns(dataframe, [text_column])

    if noise_type not in _SUPPORTED_NOISE_TYPES:
        raise ValueError(
            f"Unknown noise_type {noise_type!r}. Supported types: {sorted(_SUPPORTED_NOISE_TYPES)}"
        )

    result = dataframe.copy()
    result = result.reset_index(drop=True)

    result["original_text"] = result[text_column]
    result["noise_type"] = noise_type

    def _apply_row(row: pd.Series) -> str:
        row_seed = random_seed + int(row.name)  # type: ignore[arg-type]
        return corrupt_text(
            text=row[text_column],
            noise_type=noise_type,
            random_seed=row_seed,
            typo_probability=typo_probability,
            dropout_probability=dropout_probability,
            max_words=max_words,
        )

    result[text_column] = result.apply(_apply_row, axis=1)

    return result
