"""Offline temperature-scaling calibration for a trained sequence classifier.

Loads a saved model and tokenizer, runs predictions on the validation set,
fits a temperature scalar, and saves the calibration artifacts.

Usage:
    python scripts/calibrate.py --config configs/full_finetune.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from transferlab.calibration.ece import compute_calibration_bins, softmax
from transferlab.calibration.temperature_scaling import apply_temperature, calibrate_logits
from transferlab.data.tokenization import tokenize_dataframe
from transferlab.utils.config import get_required, load_yaml_config
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def _nan_to_none(obj: Any) -> Any:
    """Recursively convert float NaN to None for JSON serialisation."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_to_none(item) for item in obj]
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(_nan_to_none(data), fh, indent=2)
    logger.info("Saved → %s", path)


def save_calibration_artifacts(
    calibrator_dir: str | Path,
    report_dir: str | Path,
    temperature: float,
    calibration_report: dict[str, Any],
    bins_before: list[dict[str, float | int]],
    bins_after: list[dict[str, float | int]],
) -> None:
    """Persist all calibration outputs to their respective directories.

    Writes temperature.json into calibrator_dir and calibration_metrics.json,
    calibration_bins_before.json, calibration_bins_after.json into report_dir.

    Args:
        calibrator_dir: Directory for the temperature scalar artifact.
        report_dir: Directory for calibration metrics and bin statistics.
        temperature: Learned temperature scalar.
        calibration_report: Dict with keys "temperature", "before", "after".
        bins_before: Per-bin statistics computed on raw logits.
        bins_after: Per-bin statistics computed on temperature-scaled logits.
    """
    cal_dir = Path(calibrator_dir)
    rep_dir = Path(report_dir)

    _write_json(cal_dir / "temperature.json", {"temperature": temperature})
    _write_json(rep_dir / "calibration_metrics.json", calibration_report)
    _write_json(rep_dir / "calibration_bins_before.json", bins_before)
    _write_json(rep_dir / "calibration_bins_after.json", bins_after)


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------


def run_calibration(config: dict[str, Any]) -> dict[str, Any]:
    """Execute the full offline calibration pipeline.

    Steps: validate paths → load tokenizer & model → load validation CSV →
    tokenize → predict → fit temperature → compute bins → save artifacts.

    Args:
        config: Parsed YAML configuration dictionary.

    Returns:
        Calibration report dict with keys "temperature", "before", "after".

    Raises:
        FileNotFoundError: If model_dir or val_path do not exist.
        ValueError: If n_bins <= 0.
    """
    # --- Config values ---
    max_length: int = int(get_required(config, "model.max_length"))
    val_path = Path(get_required(config, "data.val_path"))
    text_column: str = get_required(config, "data.text_column")
    label_id_column: str = get_required(config, "data.label_id_column")

    cal_cfg: dict[str, Any] = config.get("calibration", {})
    eval_cfg: dict[str, Any] = config.get("evaluation", {})

    # model_dir: calibration > evaluation > training
    model_dir = Path(
        cal_cfg.get("model_dir")
        or eval_cfg.get("model_dir")
        or get_required(config, "training.output_dir")
    )
    calibrator_dir = Path(cal_cfg.get("calibrator_dir", "artifacts/calibrators/default"))
    report_dir = Path(
        cal_cfg.get("report_dir") or eval_cfg.get("report_dir", "artifacts/reports/default")
    )
    n_bins: int = int(cal_cfg.get("n_bins", 15))
    per_device_eval_batch_size: int = int(cal_cfg.get("per_device_eval_batch_size", 16))

    logger.info("Model dir:      %s", model_dir)
    logger.info("Val path:       %s", val_path)
    logger.info("Calibrator dir: %s", calibrator_dir)
    logger.info("Report dir:     %s", report_dir)

    # --- Validate inputs ---
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: '{model_dir}'.")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation data not found: '{val_path}'.")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}.")

    # --- Load tokenizer and model ---
    logger.info("Loading tokenizer from: %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    logger.info("Loading model from: %s", model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))

    # --- Load validation data ---
    val_df = pd.read_csv(val_path)
    logger.info("Validation set: %d rows.", len(val_df))

    # --- Tokenize ---
    tokenized_val = tokenize_dataframe(
        dataframe=val_df,
        tokenizer=tokenizer,
        text_column=text_column,
        label_id_column=label_id_column,
        max_length=max_length,
    )
    logger.info("Tokenization complete: %d samples.", len(tokenized_val))

    # --- Predict logits ---
    # DataCollatorWithPadding is required because tokenize_dataframe uses
    # padding=False; sequences need to be padded per batch at prediction time.
    tmp_dir = report_dir / "calibration_tmp"
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_dir),
            per_device_eval_batch_size=per_device_eval_batch_size,
            report_to="none",
            log_level="error",
            disable_tqdm=False,
        ),
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    prediction_output = trainer.predict(tokenized_val)

    raw_predictions = prediction_output.predictions
    if isinstance(raw_predictions, (tuple, list)):
        raw_predictions = raw_predictions[0]
    logits: np.ndarray = np.asarray(raw_predictions, dtype=np.float32)
    labels: np.ndarray = np.asarray(prediction_output.label_ids, dtype=np.int64)

    # --- Fit temperature and report metrics ---
    calibration_result = calibrate_logits(logits, labels, n_bins=n_bins)
    temperature: float = calibration_result["temperature"]
    logger.info("Learned temperature: %.6f", temperature)
    logger.info("ECE before: %.6f", calibration_result["before"]["ece"])
    logger.info("ECE after:  %.6f", calibration_result["after"]["ece"])

    # --- Compute per-bin statistics ---
    calibrated_logits = apply_temperature(logits, temperature)
    probabilities_before = softmax(logits)
    probabilities_after = softmax(calibrated_logits)
    bins_before = compute_calibration_bins(probabilities_before, labels, n_bins)
    bins_after = compute_calibration_bins(probabilities_after, labels, n_bins)

    # --- Save artifacts ---
    save_calibration_artifacts(
        calibrator_dir=calibrator_dir,
        report_dir=report_dir,
        temperature=temperature,
        calibration_report=calibration_result,
        bins_before=bins_before,
        bins_after=bins_after,
    )

    return calibration_result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments, load config, and run offline calibration."""
    parser = argparse.ArgumentParser(
        description="Offline temperature-scaling calibration on the validation set."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/full_finetune.yaml",
        help="Path to YAML config (default: configs/full_finetune.yaml).",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    setup_logging(config)

    logger.info("Config loaded from '%s'.", args.config)
    run_calibration(config)


if __name__ == "__main__":
    main()
