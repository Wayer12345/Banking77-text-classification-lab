"""Tests for transferlab.data.splitting."""

import pandas as pd
import pytest

from transferlab.data.splitting import (
    sample_train_fraction,
    split_train_val_test,
    validate_split_sizes,
)


def make_dataset(samples_per_class: int = 20) -> pd.DataFrame:
    """Build a small labeled dataset with unique texts per row."""
    classes = ("balance", "card_arrival", "transfer_fee")
    rows: list[dict[str, str]] = []
    for cls in classes:
        for i in range(samples_per_class):
            rows.append({"text": f"{cls}_doc_{i}", "category": cls})
    return pd.DataFrame(rows)


# --- validate_split_sizes ---


def test_validate_split_sizes_success() -> None:
    validate_split_sizes(train_size=0.7, val_size=0.15, test_size=0.15)


def test_validate_split_sizes_rejects_sum_not_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        validate_split_sizes(train_size=0.7, val_size=0.2, test_size=0.2)


def test_validate_split_sizes_rejects_non_positive_values() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        validate_split_sizes(train_size=0.0, val_size=0.5, test_size=0.5)
    with pytest.raises(ValueError, match="greater than 0"):
        validate_split_sizes(train_size=-0.1, val_size=0.55, test_size=0.55)


def test_validate_split_sizes_rejects_values_greater_or_equal_one() -> None:
    # val/test must stay > 0 so we exercise the ">= 1" rule on train_size.
    with pytest.raises(ValueError, match="less than 1"):
        validate_split_sizes(train_size=1.0, val_size=0.01, test_size=0.01)


# --- split_train_val_test ---


def test_split_train_val_test_success() -> None:
    df = make_dataset(20)
    train_df, val_df, test_df = split_train_val_test(
        df,
        train_size=0.7,
        val_size=0.15,
        test_size=0.15,
        random_seed=42,
    )
    assert len(train_df) == 42
    assert len(val_df) == 9
    assert len(test_df) == 9
    for part in (train_df, val_df, test_df):
        assert part.index.equals(pd.RangeIndex(start=0, stop=len(part)))


def test_split_train_val_test_does_not_mutate_input() -> None:
    df = make_dataset(20)
    snapshot = df.copy()
    split_train_val_test(df, random_seed=0)
    pd.testing.assert_frame_equal(df, snapshot)


def test_split_train_val_test_stratified_preserves_classes() -> None:
    df = make_dataset(20)
    train_df, val_df, test_df = split_train_val_test(df, random_seed=42)
    expected = {"balance", "card_arrival", "transfer_fee"}
    assert set(train_df["category"].unique()) == expected
    assert set(val_df["category"].unique()) == expected
    assert set(test_df["category"].unique()) == expected


def test_split_train_val_test_reproducible_with_seed() -> None:
    df = make_dataset(20)
    a = split_train_val_test(df, random_seed=123)
    b = split_train_val_test(df, random_seed=123)
    for x, y in zip(a, b, strict=True):
        pd.testing.assert_frame_equal(x, y)


def test_split_train_val_test_different_seed_changes_split() -> None:
    df = make_dataset(20)
    train_a, _, _ = split_train_val_test(df, random_seed=1)
    train_b, _, _ = split_train_val_test(df, random_seed=2)
    assert not train_a.equals(train_b)


def test_split_train_val_test_without_stratify() -> None:
    df = make_dataset(20)
    train_df, val_df, test_df = split_train_val_test(df, stratify=False, random_seed=7)
    assert not train_df.empty and not val_df.empty and not test_df.empty


def test_split_train_val_test_missing_label_column() -> None:
    df = pd.DataFrame({"text": ["a", "b"], "label": ["x", "y"]})
    with pytest.raises(ValueError) as exc_info:
        split_train_val_test(df, label_column="category", random_seed=0)
    msg = str(exc_info.value).lower()
    assert "missing" in msg and "available" in msg


def test_split_train_val_test_empty_dataframe() -> None:
    df = pd.DataFrame(columns=["text", "category"])
    with pytest.raises(ValueError, match="empty"):
        split_train_val_test(df, random_seed=0)


def test_split_train_val_test_stratify_fails_for_tiny_classes() -> None:
    df = pd.DataFrame(
        {
            "text": ["only_one_balance", "c1", "c2", "t1", "t2"],
            "category": ["balance", "card_arrival", "card_arrival", "transfer_fee", "transfer_fee"],
        }
    )
    with pytest.raises(ValueError, match="stratified train/val/test"):
        split_train_val_test(df, random_seed=0, stratify=True)


# --- sample_train_fraction ---


def test_sample_train_fraction_success() -> None:
    train_df = make_dataset(20)
    out = sample_train_fraction(train_df, fraction=0.5, random_seed=0)
    assert len(out) == 30


def test_sample_train_fraction_fraction_one_returns_copy() -> None:
    train_df = make_dataset(20)
    out = sample_train_fraction(train_df, fraction=1.0, random_seed=0)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), train_df.reset_index(drop=True))
    assert out is not train_df


def test_sample_train_fraction_does_not_mutate_input() -> None:
    train_df = make_dataset(20)
    snapshot = train_df.copy()
    sample_train_fraction(train_df, fraction=0.5, random_seed=0)
    pd.testing.assert_frame_equal(train_df, snapshot)


def test_sample_train_fraction_stratified_preserves_classes() -> None:
    train_df = make_dataset(20)
    out = sample_train_fraction(train_df, fraction=0.5, random_seed=42)
    assert set(out["category"].unique()) == {"balance", "card_arrival", "transfer_fee"}


def test_sample_train_fraction_reproducible_with_seed() -> None:
    train_df = make_dataset(20)
    a = sample_train_fraction(train_df, fraction=0.5, random_seed=99)
    b = sample_train_fraction(train_df, fraction=0.5, random_seed=99)
    pd.testing.assert_frame_equal(a, b)


def test_sample_train_fraction_without_stratify() -> None:
    train_df = make_dataset(20)
    out = sample_train_fraction(train_df, fraction=0.5, random_seed=3, stratify=False)
    assert len(out) == 30
    assert not out.empty


@pytest.mark.parametrize(
    "bad_fraction",
    [0.0, -0.1, 1.01],
)
def test_sample_train_fraction_rejects_invalid_fraction(bad_fraction: float) -> None:
    train_df = make_dataset(5)
    with pytest.raises(ValueError, match="fraction"):
        sample_train_fraction(train_df, fraction=bad_fraction, random_seed=0)


def test_sample_train_fraction_missing_label_column_when_stratified() -> None:
    train_df = pd.DataFrame({"text": ["a", "b"], "label": ["x", "y"]})
    with pytest.raises(ValueError) as exc_info:
        sample_train_fraction(
            train_df, fraction=0.5, label_column="category", random_seed=0, stratify=True
        )
    msg = str(exc_info.value).lower()
    assert "missing" in msg and "available" in msg


def test_sample_train_fraction_empty_dataframe() -> None:
    train_df = pd.DataFrame(columns=["text", "category"])
    with pytest.raises(ValueError, match="empty"):
        sample_train_fraction(train_df, fraction=0.5, random_seed=0)


def test_sample_train_fraction_stratify_fails_for_tiny_classes() -> None:
    train_df = pd.DataFrame(
        {
            "text": ["b1", "c1", "c2", "t1", "t2"],
            "category": ["balance", "card_arrival", "card_arrival", "transfer_fee", "transfer_fee"],
        }
    )
    with pytest.raises(ValueError, match="stratified sampling"):
        sample_train_fraction(train_df, fraction=0.5, random_seed=0, stratify=True)
