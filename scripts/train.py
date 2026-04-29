"""Supervised fine-tuning script for a DistilBERT sequence classifier.

Runs a full training pipeline: load config → set seed → load data →
tokenize → build model → train → evaluate on val → save artifacts.

Usage:
    python scripts/train.py --config configs/full_finetune.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from transferlab.data.tokenization import build_tokenizer, tokenize_dataframe
from transferlab.models.factory import build_sequence_classifier
from transferlab.training.seed import set_seed
from transferlab.training.trainer import build_trainer
from transferlab.utils.config import get_required, load_yaml_config
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def load_label_mapping(path: str | Path) -> dict[str, int]:
    """Load and validate a label-to-id JSON mapping.

    Expected format: {"business": 0, "sport": 1, ...}.
    Validates that ids are int-compatible and form a contiguous
    range from 0 to num_labels - 1 with no gaps.

    Args:
        path: Path to the JSON file.

    Returns:
        Validated label2id dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the mapping is empty, ids are not int-compatible,
            or ids are not a contiguous range starting at 0.
    """
    mapping_path = Path(path)
    if not mapping_path.exists():
        raise FileNotFoundError(f"Label mapping file not found: '{mapping_path}'.")

    with mapping_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = json.load(fh)

    if not raw:
        raise ValueError(f"Label mapping at '{mapping_path}' is empty.")

    label2id: dict[str, int] = {}
    for label, raw_id in raw.items():
        try:
            label2id[label] = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Label mapping value for '{label}' is not int-compatible: {raw_id!r}."
            ) from exc

    ids = sorted(label2id.values())
    expected = list(range(len(ids)))
    if ids != expected:
        raise ValueError(f"Label ids must be contiguous from 0 to {len(ids) - 1}, got: {ids}.")

    return label2id


def save_training_artifacts(
    output_dir: str | Path,
    config: dict[str, Any],
    metrics: dict[str, float],
) -> None:
    """Save metrics, training config, and label mapping to output_dir.

    Args:
        output_dir: Directory where all artifacts are written.
        config: Full parsed training config dictionary.
        metrics: Evaluation metrics to persist as JSON.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics_path = out / "train_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    logger.info("Metrics saved → %s", metrics_path)

    config_path = out / "training_config.yaml"
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, default_flow_style=False, allow_unicode=True)
    logger.info("Training config saved → %s", config_path)

    label_mapping_src = Path(get_required(config, "data.label_mapping_path"))
    label_mapping_dst = out / "label_mapping.json"
    label_mapping_dst.write_bytes(label_mapping_src.read_bytes())
    logger.info("Label mapping saved → %s", label_mapping_dst)


def run_training(config: dict[str, Any]) -> dict[str, float]:
    """Execute the full supervised fine-tuning pipeline.

    Steps: seed → load data → load label mapping → tokenize →
    build model → build trainer → train → evaluate → save artifacts.

    Args:
        config: Parsed YAML configuration dictionary.

    Returns:
        Evaluation metrics dictionary produced by trainer.evaluate().

    Raises:
        FileNotFoundError: If train/val CSV or label mapping file is missing.
        ValueError: If label mapping is malformed or required config keys
            are absent.
    """
    # --- Seed ---
    seed = int(get_required(config, "project.random_seed"))
    set_seed(seed)
    logger.info("Random seed set to %d.", seed)

    # --- Config values ---
    model_name: str = get_required(config, "model.name")
    max_length: int = int(get_required(config, "model.max_length"))
    output_dir: str = get_required(config, "training.output_dir")

    train_path = Path(get_required(config, "data.train_path"))
    val_path = Path(get_required(config, "data.val_path"))
    label_mapping_path = Path(get_required(config, "data.label_mapping_path"))
    text_column: str = get_required(config, "data.text_column")
    label_id_column: str = get_required(config, "data.label_id_column")

    logger.info("Model: %s | max_length: %d | output_dir: %s", model_name, max_length, output_dir)

    # --- Load data ---
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: '{train_path}'.")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation data not found: '{val_path}'.")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    logger.info("Train set: %d rows | val set: %d rows.", len(train_df), len(val_df))

    # --- Label mapping ---
    label2id = load_label_mapping(label_mapping_path)
    id2label: dict[int, str] = {v: k for k, v in label2id.items()}
    num_labels = len(label2id)
    logger.info("Label mapping (%d classes): %s", num_labels, label2id)

    # --- Tokenizer ---
    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = build_tokenizer(model_name)

    tokenized_train = tokenize_dataframe(
        train_df,
        tokenizer=tokenizer,
        text_column=text_column,
        label_id_column=label_id_column,
        max_length=max_length,
    )
    tokenized_val = tokenize_dataframe(
        val_df,
        tokenizer=tokenizer,
        text_column=text_column,
        label_id_column=label_id_column,
        max_length=max_length,
    )
    logger.info(
        "Tokenization complete. Train: %d samples | val: %d samples.",
        len(tokenized_train),
        len(tokenized_val),
    )

    # --- Model ---
    logger.info("Loading model: %s (num_labels=%d)", model_name, num_labels)
    model = build_sequence_classifier(
        model_name=model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # --- Trainer ---
    training_cfg: dict[str, Any] = config.get("training", {})
    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        output_dir=output_dir,
        learning_rate=float(training_cfg.get("learning_rate", 2e-5)),
        per_device_train_batch_size=int(training_cfg.get("per_device_train_batch_size", 16)),
        per_device_eval_batch_size=int(training_cfg.get("per_device_eval_batch_size", 16)),
        num_train_epochs=int(training_cfg.get("num_train_epochs", 3)),
        weight_decay=float(training_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(training_cfg.get("warmup_ratio", 0.1)),
        logging_steps=int(training_cfg.get("logging_steps", 50)),
        save_total_limit=int(training_cfg.get("save_total_limit", 2)),
    )

    # --- Train ---
    logger.info("Starting training...")
    trainer.train()

    # --- Evaluate ---
    logger.info("Evaluating on validation set...")
    raw_metrics = trainer.evaluate()
    metrics: dict[str, float] = {
        k: float(v) for k, v in raw_metrics.items() if isinstance(v, (int, float))
    }
    logger.info("Eval metrics: %s", metrics)

    # --- Save model & tokenizer ---
    out = Path(output_dir)
    trainer.save_model(str(out))
    logger.info("Model saved → %s", out)
    tokenizer.save_pretrained(str(out))
    logger.info("Tokenizer saved → %s", out)

    # --- Save remaining artifacts ---
    save_training_artifacts(out, config, metrics)

    return metrics


def main() -> None:
    """Parse CLI arguments, load config, and launch training."""
    parser = argparse.ArgumentParser(
        description="Supervised fine-tuning of a DistilBERT sequence classifier."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/full_finetune.yaml",
        help="Path to YAML training config (default: configs/full_finetune.yaml).",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    setup_logging(config)

    logger.info("Config loaded from '%s'.", args.config)
    run_training(config)


if __name__ == "__main__":
    main()
