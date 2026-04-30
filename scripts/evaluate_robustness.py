"""Robustness evaluation of a trained/calibrated classifier on noisy test set variants.

Applies multiple noise transformations to the test set, runs the Predictor on each
variant, computes per-noise metrics, and saves a robustness report with per-noise
prediction CSVs.

Usage:
    python scripts/evaluate_robustness.py --config configs/full_finetune.yaml
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from transferlab.data.robustness import create_noisy_dataframe
from transferlab.inference.predictor import Predictor
from transferlab.utils.config import get_required, load_yaml_config
from transferlab.utils.io import write_json
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_DEFAULT_NOISE_TYPES: list[str] = [
    "clean",
    "typos",
    "word_dropout",
    "truncate",
    "remove_punctuation",
]


# ---------------------------------------------------------------------------
# Core evaluation functions
# ---------------------------------------------------------------------------


def evaluate_noise_variant(
    predictor: Predictor,
    dataframe: pd.DataFrame,
    noise_type: str,
    text_column: str,
    label_column: str,
    label_id_column: str,
    random_seed: int,
    typo_probability: float,
    dropout_probability: float,
    max_words: int,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate the predictor on a single noisy variant of the dataframe.

    Applies the noise transformation, runs the predictor on every example, and
    computes robustness metrics.

    Args:
        predictor: Initialized Predictor instance.
        dataframe: Clean test DataFrame (not mutated).
        noise_type: Noise transformation to apply; passed to create_noisy_dataframe.
        text_column: Column holding raw text.
        label_column: Column holding the string label.
        label_id_column: Column holding the integer label id.
        random_seed: Base random seed for noise generation.
        typo_probability: Per-character typo probability.
        dropout_probability: Per-word dropout probability.
        max_words: Maximum words kept after truncation.

    Returns:
        Tuple of (metrics dict, predictions DataFrame).
    """
    noisy_df = create_noisy_dataframe(
        dataframe=dataframe,
        text_column=text_column,
        noise_type=noise_type,
        random_seed=random_seed,
        typo_probability=typo_probability,
        dropout_probability=dropout_probability,
        max_words=max_words,
    )

    records: list[dict[str, Any]] = []
    for _, row in noisy_df.iterrows():
        text: str = row[text_column]
        true_label: str = row[label_column]
        true_label_id: int = row[label_id_column]
        original_text: str = row.get("original_text", text)

        result = predictor.predict(text)
        abstained: bool = bool(result["abstained"])
        raw_predicted_label: str = result["raw_label"]
        predicted_label: str = result["label"]
        confidence: float = float(result["confidence"])

        # Abstentions are always wrong; otherwise compare raw label to ground truth.
        correct: bool = False if abstained else (raw_predicted_label == true_label)

        records.append(
            {
                "text": text,
                "original_text": original_text,
                "true_label": true_label,
                "true_label_id": true_label_id,
                "predicted_label": predicted_label,
                "raw_predicted_label": raw_predicted_label,
                "confidence": confidence,
                "abstained": abstained,
                "correct": correct,
                "noise_type": noise_type,
            }
        )

    predictions_df = pd.DataFrame(records)
    metrics = _compute_noise_metrics(predictions_df)

    return metrics, predictions_df


def _compute_noise_metrics(predictions_df: pd.DataFrame) -> dict[str, float]:
    """Compute robustness metrics from a predictions DataFrame.

    Provides both all-coverage metrics (abstentions counted as wrong) and
    covered-only metrics (abstentions excluded). Returns NaN for covered
    metrics when all predictions are abstained.
    """
    n = len(predictions_df)
    abstained_mask = predictions_df["abstained"].astype(bool)
    covered_mask = ~abstained_mask

    coverage = float(covered_mask.sum()) / n if n > 0 else float("nan")
    abstention_rate = float(abstained_mask.sum()) / n if n > 0 else float("nan")
    accuracy_all = float(predictions_df["correct"].mean()) if n > 0 else float("nan")

    covered_df = predictions_df[covered_mask]

    if covered_df.empty:
        accuracy_covered = float("nan")
        f1_macro_covered = float("nan")
        f1_weighted_covered = float("nan")
    else:
        y_true = covered_df["true_label"].tolist()
        y_pred = covered_df["raw_predicted_label"].tolist()
        accuracy_covered = float(accuracy_score(y_true, y_pred))
        f1_macro_covered = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        f1_weighted_covered = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    return {
        "accuracy_all": accuracy_all,
        "accuracy_covered": accuracy_covered,
        "coverage": coverage,
        "abstention_rate": abstention_rate,
        "f1_macro_covered": f1_macro_covered,
        "f1_weighted_covered": f1_weighted_covered,
    }


def run_robustness_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Execute the full robustness evaluation pipeline.

    Steps: resolve config → validate test CSV → build Predictor →
    evaluate each noise variant → compute relative drops vs clean →
    save artifacts.

    Args:
        config: Parsed YAML configuration dictionary.

    Returns:
        Robustness report dict (same structure as robustness_report.json).

    Raises:
        FileNotFoundError: If test_path does not exist.
        ValueError: If required columns are absent from the test CSV.
    """
    # --- Config resolution ---
    inference_cfg: dict[str, Any] = config.get("inference", {})
    robustness_cfg: dict[str, Any] = config.get("robustness", {})

    test_path = Path(get_required(config, "data.test_path"))
    text_column: str = get_required(config, "data.text_column")
    label_column: str = get_required(config, "data.label_column")
    label_id_column: str = get_required(config, "data.label_id_column")

    model_dir: str = get_required(config, "inference.model_dir")
    label_mapping_path: str | None = inference_cfg.get("label_mapping_path")
    temperature_path: str | None = inference_cfg.get("temperature_path")
    abstention_threshold: float = float(inference_cfg.get("abstention_threshold", 0.5))
    max_length: int = int(inference_cfg.get("max_length", 512))

    # Robustness section with explicit fallbacks.
    if robustness_cfg:
        report_dir = Path(robustness_cfg["report_dir"])
        noise_types: list[str] = list(robustness_cfg.get("noise_types", _DEFAULT_NOISE_TYPES))
        random_seed: int = int(robustness_cfg.get("random_seed", 42))
        typo_probability: float = float(robustness_cfg.get("typo_probability", 0.05))
        dropout_probability: float = float(robustness_cfg.get("dropout_probability", 0.1))
        max_words: int = int(robustness_cfg.get("max_words", 50))
    else:
        eval_report_dir: str | None = config.get("evaluation", {}).get("report_dir")
        if eval_report_dir:
            report_dir = Path(eval_report_dir) / "robustness"
        else:
            report_dir = Path("artifacts/reports/robustness")
        noise_types = list(_DEFAULT_NOISE_TYPES)
        random_seed = int(config.get("project", {}).get("random_seed", 42))
        typo_probability = 0.05
        dropout_probability = 0.1
        max_words = 50

    logger.info("Model dir: %s", model_dir)
    logger.info("Report dir: %s", report_dir)
    logger.info("Noise types: %s", noise_types)

    # --- Load and validate test data ---
    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found: '{test_path}'.")

    test_df = pd.read_csv(test_path)
    logger.info("Test set loaded: %d rows.", len(test_df))

    required_columns = [text_column, label_column, label_id_column]
    missing = [col for col in required_columns if col not in test_df.columns]
    if missing:
        raise ValueError(f"Test CSV is missing required column(s): {missing}")

    # --- Build predictor ---
    predictor = Predictor(
        model_dir=model_dir,
        label_mapping_path=label_mapping_path,
        temperature_path=temperature_path,
        abstention_threshold=abstention_threshold,
        max_length=max_length,
    )

    # --- Evaluate per noise type ---
    metrics_by_noise: dict[str, dict[str, float]] = {}
    predictions_by_noise: dict[str, pd.DataFrame] = {}

    for noise_type in noise_types:
        logger.info("Evaluating noise_type='%s' ...", noise_type)
        metrics, preds_df = evaluate_noise_variant(
            predictor=predictor,
            dataframe=test_df,
            noise_type=noise_type,
            text_column=text_column,
            label_column=label_column,
            label_id_column=label_id_column,
            random_seed=random_seed,
            typo_probability=typo_probability,
            dropout_probability=dropout_probability,
            max_words=max_words,
        )
        metrics_by_noise[noise_type] = metrics
        predictions_by_noise[noise_type] = preds_df
        logger.info(
            "  noise_type=%-20s  accuracy_all=%.4f  f1_macro_covered=%.4f  coverage=%.4f",
            noise_type,
            metrics.get("accuracy_all", float("nan")),
            metrics.get("f1_macro_covered", float("nan")),
            metrics.get("coverage", float("nan")),
        )

    # --- Relative drops vs clean ---
    relative_drop: dict[str, dict[str, float]] = {}
    if "clean" in metrics_by_noise:
        clean_metrics = metrics_by_noise["clean"]
        drop_keys = ["accuracy_all", "f1_macro_covered"]
        for noise_type in noise_types:
            if noise_type == "clean":
                continue
            noisy_metrics = metrics_by_noise[noise_type]
            drops: dict[str, float] = {}
            for key in drop_keys:
                clean_val = clean_metrics.get(key, float("nan"))
                noisy_val = noisy_metrics.get(key, float("nan"))
                if math.isnan(clean_val) or math.isnan(noisy_val):
                    drops[f"{key}_drop"] = float("nan")
                else:
                    drops[f"{key}_drop"] = clean_val - noisy_val
            relative_drop[noise_type] = drops

    report: dict[str, Any] = {
        "noise_types": noise_types,
        "metrics_by_noise": metrics_by_noise,
        "relative_drop_vs_clean": relative_drop,
    }

    save_robustness_artifacts(
        report_dir=report_dir,
        report=report,
        predictions_by_noise=predictions_by_noise,
    )

    return report


def save_robustness_artifacts(
    report_dir: str | Path,
    report: dict[str, Any],
    predictions_by_noise: dict[str, pd.DataFrame],
) -> None:
    """Persist the robustness report and per-noise prediction CSVs to report_dir.

    Args:
        report_dir: Output directory (created if absent).
        report: Robustness report dict to write as robustness_report.json.
        predictions_by_noise: Mapping from noise_type to predictions DataFrame.
    """
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)

    report_path = out / "robustness_report.json"
    write_json(report_path, report)
    logger.info("Robustness report saved → %s", report_path)

    for noise_type, preds_df in predictions_by_noise.items():
        csv_path = out / f"predictions_{noise_type}.csv"
        preds_df.to_csv(csv_path, index=False)
        logger.info("Predictions saved → %s", csv_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments, load config, and run robustness evaluation."""
    parser = argparse.ArgumentParser(
        description=("Robustness evaluation of a trained classifier on noisy test set variants.")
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
    run_robustness_evaluation(config)


if __name__ == "__main__":
    main()
