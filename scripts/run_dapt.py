"""Domain-Adaptive Pretraining (DAPT) script for continued MLM on domain texts.

Runs the full DAPT pipeline: load config → set seed → load train/val CSV →
build tokenizer/model → build MLM datasets → train → save checkpoint + artifacts.

Usage:
    python scripts/run_dapt.py --config configs/dapt_then_finetune.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from transferlab.dapt.mlm_trainer import (
    build_mlm_dataset,
    build_mlm_model,
    build_mlm_tokenizer,
    build_mlm_trainer,
)
from transferlab.training.seed import set_seed
from transferlab.utils.config import get_required, load_yaml_config
from transferlab.utils.io import write_json, write_yaml
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def save_dapt_artifacts(
    output_dir: str | Path,
    config: dict[str, Any],
    metrics: dict[str, float],
) -> None:
    """Write DAPT metrics and config into *output_dir*.

    Args:
        output_dir: Directory where artifact files are written.
        config: Full parsed DAPT config dictionary.
        metrics: Evaluation metrics from trainer.evaluate().
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics_path = out / "dapt_metrics.json"
    write_json(metrics_path, metrics)
    logger.info("Metrics saved → %s", metrics_path)

    config_path = out / "dapt_config.yaml"
    write_yaml(config_path, config)
    logger.info("DAPT config saved → %s", config_path)


def run_dapt(config: dict[str, Any]) -> dict[str, float]:
    """Execute the full DAPT pipeline.

    Steps: seed → load CSVs → build tokenizer/model →
    build MLM datasets → train → evaluate → save checkpoint → save artifacts.

    Args:
        config: Parsed YAML configuration dictionary.

    Returns:
        Evaluation metrics dictionary produced by trainer.evaluate().

    Raises:
        FileNotFoundError: If train or val CSV is missing.
        ValueError: If required config keys are absent or data is invalid.
    """
    # --- Seed ---
    seed = int(get_required(config, "project.random_seed"))
    set_seed(seed)
    logger.info("Random seed set to %d.", seed)

    # --- Config values ---
    dapt_cfg: dict[str, Any] = config.get("dapt", {})
    base_model_name: str = get_required(config, "dapt.base_model_name")
    output_dir: str = get_required(config, "dapt.output_dir")
    max_length: int = int(get_required(config, "model.max_length"))
    text_column: str = get_required(config, "data.text_column")

    train_path = Path(get_required(config, "data.train_path"))
    val_path = Path(get_required(config, "data.val_path"))

    logger.info(
        "Base model: %s | max_length: %d | output_dir: %s",
        base_model_name,
        max_length,
        output_dir,
    )

    # --- Load data ---
    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: '{train_path}'.")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation data not found: '{val_path}'.")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    logger.info("Train set: %d rows | val set: %d rows.", len(train_df), len(val_df))

    # --- Tokenizer & model ---
    logger.info("Loading tokenizer: %s", base_model_name)
    tokenizer = build_mlm_tokenizer(base_model_name)

    logger.info("Loading MLM model: %s", base_model_name)
    model = build_mlm_model(base_model_name)

    # --- MLM datasets ---
    logger.info("Building MLM datasets...")
    train_dataset = build_mlm_dataset(
        train_df,
        tokenizer=tokenizer,
        text_column=text_column,
        max_length=max_length,
    )
    eval_dataset = build_mlm_dataset(
        val_df,
        tokenizer=tokenizer,
        text_column=text_column,
        max_length=max_length,
    )
    logger.info(
        "MLM datasets ready. Train: %d samples | val: %d samples.",
        len(train_dataset),
        len(eval_dataset),
    )

    # --- Trainer ---
    trainer = build_mlm_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir=output_dir,
        learning_rate=float(dapt_cfg.get("learning_rate", 5e-5)),
        per_device_train_batch_size=int(dapt_cfg.get("per_device_train_batch_size", 16)),
        per_device_eval_batch_size=int(dapt_cfg.get("per_device_eval_batch_size", 16)),
        num_train_epochs=int(dapt_cfg.get("num_train_epochs", 3)),
        weight_decay=float(dapt_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(dapt_cfg.get("warmup_ratio", 0.1)),
        mlm_probability=float(dapt_cfg.get("mlm_probability", 0.15)),
        logging_steps=int(dapt_cfg.get("logging_steps", 50)),
        save_total_limit=int(dapt_cfg.get("save_total_limit", 2)),
    )

    # --- Train ---
    logger.info("Starting DAPT training...")
    trainer.train()

    # --- Evaluate ---
    logger.info("Evaluating on validation set...")
    raw_metrics = trainer.evaluate()
    metrics: dict[str, float] = {
        k: float(v) for k, v in raw_metrics.items() if isinstance(v, (int, float))
    }
    logger.info("Eval metrics: %s", metrics)

    # --- Save checkpoint ---
    out = Path(output_dir)
    trainer.save_model(str(out))
    logger.info("DAPT model checkpoint saved → %s", out)

    tokenizer.save_pretrained(str(out))
    logger.info("Tokenizer saved → %s", out)

    # --- Save artifacts ---
    save_dapt_artifacts(out, config, metrics)

    return metrics


def main() -> None:
    """Parse CLI arguments, load config, and launch DAPT."""
    parser = argparse.ArgumentParser(
        description="Domain-Adaptive Pretraining via continued MLM on domain texts."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dapt_then_finetune.yaml",
        help="Path to YAML DAPT config (default: configs/dapt_then_finetune.yaml).",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    setup_logging(config)

    logger.info("Config loaded from '%s'.", args.config)
    run_dapt(config)


if __name__ == "__main__":
    main()
