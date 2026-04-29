"""Offline evaluation of a trained sequence classifier on the test split.

Loads a saved model and tokenizer, tokenizes the test set, runs predictions
via HF Trainer, computes metrics, and saves all artifacts to report_dir.

Usage:
    python scripts/evaluate.py --config configs/full_finetune.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report as sk_classification_report
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from transferlab.data.tokenization import tokenize_dataframe
from transferlab.evaluation.metrics import compute_classification_metrics
from transferlab.utils.config import get_required, load_yaml_config
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
        raise ValueError(
            f"Label ids must be contiguous from 0 to {len(ids) - 1}, got: {ids}."
        )

    return label2id


def save_evaluation_artifacts(
    report_dir: str | Path,
    metrics: dict[str, float],
    predictions_df: pd.DataFrame,
    classification_report: dict[str, Any],
) -> None:
    """Persist evaluation outputs to report_dir.

    Writes metrics.json, predictions.csv, and classification_report.json.

    Args:
        report_dir: Directory where all artifacts are written (created if absent).
        metrics: Scalar metric values to persist as JSON.
        predictions_df: Per-sample predictions DataFrame.
        classification_report: Per-class report dict from sklearn.
    """
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics_path = out / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    logger.info("Metrics saved → %s", metrics_path)

    predictions_path = out / "predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    logger.info("Predictions saved → %s", predictions_path)

    report_path = out / "classification_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(classification_report, fh, indent=2, default=str)
    logger.info("Classification report saved → %s", report_path)


# ---------------------------------------------------------------------------
# Core evaluation pipeline
# ---------------------------------------------------------------------------


def run_evaluation(config: dict[str, Any]) -> dict[str, float]:
    """Execute the full offline evaluation pipeline.

    Steps: validate paths → load label mapping → load tokenizer & model →
    load test CSV → tokenize → predict → compute metrics → save artifacts.

    Args:
        config: Parsed YAML configuration dictionary.

    Returns:
        Dictionary of scalar evaluation metrics.

    Raises:
        FileNotFoundError: If model_dir, test_path, or label_mapping_path
            are missing from the filesystem.
        ValueError: If the label mapping is malformed or required config
            keys are absent.
    """
    # --- Config values ---
    max_length: int = int(get_required(config, "model.max_length"))
    text_column: str = get_required(config, "data.text_column")
    label_id_column: str = get_required(config, "data.label_id_column")
    test_path = Path(get_required(config, "data.test_path"))
    label_mapping_path = Path(get_required(config, "data.label_mapping_path"))

    eval_cfg: dict[str, Any] = config.get("evaluation", {})
    model_dir = Path(
        eval_cfg.get("model_dir") or get_required(config, "training.output_dir")
    )
    report_dir = Path(
        eval_cfg.get("report_dir", "artifacts/reports/default")
    )
    per_device_eval_batch_size: int = int(eval_cfg.get("per_device_eval_batch_size", 16))

    logger.info("Model dir: %s", model_dir)
    logger.info("Report dir: %s", report_dir)

    # --- Validate paths ---
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: '{model_dir}'.")
    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found: '{test_path}'.")
    if not label_mapping_path.exists():
        raise FileNotFoundError(f"Label mapping file not found: '{label_mapping_path}'.")

    # --- Label mapping ---
    label2id = load_label_mapping(label_mapping_path)
    id2label: dict[int, str] = {v: k for k, v in label2id.items()}
    num_labels = len(label2id)
    logger.info("Label mapping (%d classes): %s", num_labels, label2id)

    # --- Tokenizer — prefer saved tokenizer inside model_dir ---
    logger.info("Loading tokenizer from: %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    # --- Model ---
    logger.info("Loading model from: %s", model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))

    # --- Test data ---
    test_df = pd.read_csv(test_path)
    logger.info("Test set: %d rows.", len(test_df))

    tokenized_test = tokenize_dataframe(
        dataframe=test_df,
        tokenizer=tokenizer,
        text_column=text_column,
        label_id_column=label_id_column,
        max_length=max_length,
    )
    logger.info("Tokenization complete: %d samples.", len(tokenized_test))

    # --- Predict ---
    # DataCollatorWithPadding is required: tokenize_dataframe uses padding=False,
    # so sequences have variable lengths that must be padded per-batch.
    trainer = Trainer(
        model=model,
        args=_make_eval_training_args(
            output_dir=str(report_dir),
            per_device_eval_batch_size=per_device_eval_batch_size,
        ),
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    )
    prediction_output = trainer.predict(tokenized_test)

    raw_predictions = prediction_output.predictions
    # Some models return a tuple (logits, hidden_states, …); take the first element.
    if isinstance(raw_predictions, (tuple, list)):
        raw_predictions = raw_predictions[0]
    logits: np.ndarray = np.asarray(raw_predictions, dtype=np.float32)

    labels: np.ndarray = np.asarray(prediction_output.label_ids, dtype=np.int64)
    predictions: np.ndarray = np.argmax(logits, axis=-1)

    # Numerically stable softmax for confidence
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probabilities: np.ndarray = exp / exp.sum(axis=-1, keepdims=True)
    confidence: np.ndarray = probabilities.max(axis=-1)

    # --- Metrics ---
    metrics = compute_classification_metrics((logits, labels))
    logger.info(
        "accuracy=%.4f | f1_macro=%.4f | f1_weighted=%.4f",
        metrics.get("accuracy", float("nan")),
        metrics.get("f1_macro", float("nan")),
        metrics.get("f1_weighted", float("nan")),
    )

    # --- sklearn classification report ---
    target_names = [id2label[i] for i in range(num_labels)]
    clf_report: dict[str, Any] = sk_classification_report(
        y_true=labels,
        y_pred=predictions,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    # --- predictions DataFrame ---
    predictions_df = _build_predictions_df(
        test_df=test_df,
        labels=labels,
        predictions=predictions,
        confidence=confidence,
        id2label=id2label,
        text_column=text_column,
    )

    # --- Save ---
    save_evaluation_artifacts(report_dir, metrics, predictions_df, clf_report)

    return metrics


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _make_eval_training_args(output_dir: str, per_device_eval_batch_size: int) -> TrainingArguments:
    """Build a minimal TrainingArguments suitable for inference-only Trainer."""
    return TrainingArguments(
        output_dir=output_dir,
        per_device_eval_batch_size=per_device_eval_batch_size,
        report_to="none",
        log_level="error",
        disable_tqdm=False,
    )


def _build_predictions_df(
    test_df: pd.DataFrame,
    labels: np.ndarray,
    predictions: np.ndarray,
    confidence: np.ndarray,
    id2label: dict[int, str],
    text_column: str,
) -> pd.DataFrame:
    """Build a per-sample predictions DataFrame."""
    texts = test_df[text_column].tolist() if text_column in test_df.columns else [""] * len(labels)

    return pd.DataFrame(
        {
            "text": texts,
            "true_label_id": labels.tolist(),
            "true_label": [id2label.get(int(i), str(i)) for i in labels],
            "predicted_label_id": predictions.tolist(),
            "predicted_label": [id2label.get(int(i), str(i)) for i in predictions],
            "confidence": confidence.tolist(),
            "correct": (labels == predictions).tolist(),
        }
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments, load config, and run offline evaluation."""
    parser = argparse.ArgumentParser(
        description="Offline evaluation of a trained sequence classifier on the test split."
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
    run_evaluation(config)


if __name__ == "__main__":
    main()
