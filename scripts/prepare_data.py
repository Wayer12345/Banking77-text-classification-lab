"""Run end-to-end data preparation pipeline for BBC news classification."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from transferlab.data.loader import load_raw_dataset
from transferlab.data.preprocessing import (
    apply_label_mapping,
    clean_dataset,
    create_label_mapping,
)
from transferlab.data.splitting import split_train_val_test
from transferlab.utils.config import get_required, load_yaml_config
from transferlab.utils.logging import setup_logging


def run_prepare_data(config: dict[str, Any]) -> None:
    """Execute data loading, preprocessing, splitting, and artifact saving."""
    logger = logging.getLogger(__name__)

    project_random_seed = get_required(config, "project.random_seed")
    raw_path = Path(get_required(config, "data.raw_path"))
    text_column = get_required(config, "data.text_column")
    label_column = get_required(config, "data.label_column")
    label_mapping_path = Path(get_required(config, "data.label_mapping_path"))

    train_path = Path(get_required(config, "output.train_path"))
    val_path = Path(get_required(config, "output.val_path"))
    test_path = Path(get_required(config, "output.test_path"))

    train_size = get_required(config, "split.train_size")
    val_size = get_required(config, "split.val_size")
    test_size = get_required(config, "split.test_size")
    stratify = get_required(config, "split.stratify")
    split_random_seed = get_required(config, "split.random_seed")

    drop_duplicates = get_required(config, "preprocessing.drop_duplicates")
    lowercase_labels = get_required(config, "preprocessing.lowercase_labels")

    logger.info("Loading raw dataset from: %s", raw_path)
    raw_df = load_raw_dataset(
        path=raw_path,
        text_column=text_column,
        label_column=label_column,
    )
    logger.info("Raw dataset size: %d", len(raw_df))

    cleaned_df = clean_dataset(
        dataframe=raw_df,
        text_column=text_column,
        label_column=label_column,
        drop_duplicates=drop_duplicates,
        lowercase_labels=lowercase_labels,
    )
    logger.info("Cleaned dataset size: %d", len(cleaned_df))

    label_mapping = create_label_mapping(cleaned_df[label_column].tolist())
    logger.info("Label mapping: %s", label_mapping)

    mapped_df = apply_label_mapping(
        dataframe=cleaned_df,
        label_mapping=label_mapping,
        label_column=label_column,
    )

    train_df, val_df, test_df = split_train_val_test(
        dataframe=mapped_df,
        label_column=label_column,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        stratify=stratify,
        random_seed=split_random_seed,
    )
    logger.info(
        "Split sizes | train: %d | val: %d | test: %d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    logger.debug("Project random seed (from config): %s", project_random_seed)

    for output_path in (train_path, val_path, test_path, label_mapping_path):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    with label_mapping_path.open("w", encoding="utf-8") as file:
        json.dump(label_mapping, file, indent=2, ensure_ascii=False)

    logger.info("Saved train dataset to: %s", train_path)
    logger.info("Saved val dataset to: %s", val_path)
    logger.info("Saved test dataset to: %s", test_path)
    logger.info("Saved label mapping to: %s", label_mapping_path)


def main() -> None:
    """CLI entrypoint for data preparation pipeline."""
    parser = argparse.ArgumentParser(description="Prepare BBC dataset for model training.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    setup_logging(config)
    run_prepare_data(config)


if __name__ == "__main__":
    main()
