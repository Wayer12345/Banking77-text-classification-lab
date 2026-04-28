"""Dataset splitting utilities for train/validation/test workflows."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def _validate_required_columns(dataframe: pd.DataFrame, required_columns: set[str]) -> None:
    """Validate that all required columns are present in the DataFrame."""
    available_columns = set(dataframe.columns)
    missing_columns = sorted(required_columns - available_columns)
    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{missing_columns}. Available columns: {sorted(available_columns)}"
        )


def validate_split_sizes(train_size: float, val_size: float, test_size: float) -> None:
    """Validate train/validation/test sizes for a three-way split."""
    tolerance = 1e-6
    split_sizes = {
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
    }

    invalid_non_positive = [name for name, value in split_sizes.items() if value <= 0]
    if invalid_non_positive:
        raise ValueError(f"Split sizes must be greater than 0. Invalid: {invalid_non_positive}.")

    invalid_not_less_than_one = [name for name, value in split_sizes.items() if value >= 1]
    if invalid_not_less_than_one:
        raise ValueError(f"Split sizes must be less than 1. Invalid: {invalid_not_less_than_one}.")

    total = train_size + val_size + test_size
    if abs(total - 1.0) > tolerance:
        raise ValueError(
            "Split sizes must sum to 1.0 within tolerance 1e-6. "
            f"Got sum={total:.10f} from train_size={train_size}, "
            f"val_size={val_size}, test_size={test_size}."
        )


def split_train_val_test(
    dataframe: pd.DataFrame,
    label_column: str = "category",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    stratify: bool = True,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataset into train, validation, and test DataFrames."""
    if dataframe.empty:
        raise ValueError("Input dataframe is empty and cannot be split.")

    _validate_required_columns(dataframe, {label_column})
    validate_split_sizes(train_size=train_size, val_size=val_size, test_size=test_size)

    split_input = dataframe.copy(deep=True)
    split_stratify = split_input[label_column] if stratify else None

    try:
        train_df, remaining_df = train_test_split(
            split_input,
            train_size=train_size,
            random_state=random_seed,
            stratify=split_stratify,
        )

        # remaining_df has size (val_size + test_size); convert absolute val share to local ratio.
        val_ratio = val_size / (val_size + test_size)
        remaining_stratify = remaining_df[label_column] if stratify else None
        val_df, test_df = train_test_split(
            remaining_df,
            train_size=val_ratio,
            random_state=random_seed,
            stratify=remaining_stratify,
        )
    except ValueError as error:
        if stratify:
            raise ValueError(
                "Failed to perform stratified train/val/test split. "
                "Check class distribution and split sizes."
            ) from error
        raise

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def sample_train_fraction(
    train_df: pd.DataFrame,
    fraction: float,
    label_column: str = "category",
    random_seed: int = 42,
    stratify: bool = True,
) -> pd.DataFrame:
    """Sample a fraction of train data for low-resource experiments."""
    if train_df.empty:
        raise ValueError("Input train_df is empty and cannot be sampled.")
    if fraction <= 0 or fraction > 1:
        raise ValueError(f"fraction must satisfy 0 < fraction <= 1. Got {fraction}.")

    sampled_input = train_df.copy(deep=True)
    if fraction == 1.0:
        return sampled_input.reset_index(drop=True)

    if stratify:
        _validate_required_columns(sampled_input, {label_column})
        try:
            sampled_df, _ = train_test_split(
                sampled_input,
                train_size=fraction,
                stratify=sampled_input[label_column],
                random_state=random_seed,
            )
        except ValueError as error:
            raise ValueError(
                "Failed to perform stratified sampling from train_df. "
                "Check class counts and requested fraction."
            ) from error
    else:
        sampled_df = sampled_input.sample(frac=fraction, random_state=random_seed)

    return sampled_df.reset_index(drop=True)
