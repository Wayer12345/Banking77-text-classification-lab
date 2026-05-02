"""Offline error analysis for a trained classifier.

Reads predictions.csv produced by evaluate.py, runs error analysis via
transferlab.evaluation.error_analysis, and saves all artifacts to report_dir.

Usage:
    python scripts/analyze_errors.py --config configs/full_finetune.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from transferlab.evaluation.error_analysis import build_error_analysis_report
from transferlab.utils.config import get_required, load_yaml_config
from transferlab.utils.io import write_json
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_DEFAULT_HIGH_CONFIDENCE_THRESHOLD = 0.8
_DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.5
_DEFAULT_TOP_N = 20


def save_error_analysis_artifacts(
    report_dir: str | Path,
    report: dict[str, Any],
) -> None:
    """Save all error analysis artifacts to report_dir.

    Args:
        report_dir: Directory where artifacts are written.
        report: Output of build_error_analysis_report.
    """
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Full JSON report
    report_path = out / "error_analysis.json"
    write_json(report_path, report)
    logger.info("Saved error analysis report → %s", report_path)

    # CSV sub-reports
    csv_artifacts: list[tuple[str, str, list[str]]] = [
        ("confusion_pairs", "confusion_pairs.csv", ["true_label", "predicted_label", "count"]),
        (
            "per_class_summary",
            "per_class_error_summary.csv",
            [
                "label",
                "total",
                "correct",
                "errors",
                "accuracy",
                "avg_confidence",
                "avg_confidence_errors",
                "high_confidence_errors",
            ],
        ),
        (
            "worst_classes",
            "worst_classes.csv",
            [
                "label",
                "total",
                "correct",
                "errors",
                "accuracy",
                "avg_confidence",
                "avg_confidence_errors",
                "high_confidence_errors",
            ],
        ),
        (
            "high_confidence_errors",
            "high_confidence_errors.csv",
            [
                "text",
                "true_label",
                "predicted_label",
                "confidence",
            ],
        ),
        (
            "low_confidence_correct",
            "low_confidence_correct.csv",
            [
                "text",
                "true_label",
                "predicted_label",
                "confidence",
            ],
        ),
    ]

    for key, filename, fallback_columns in csv_artifacts:
        records = report.get(key, [])
        if records:
            df = pd.DataFrame(records)
        else:
            df = pd.DataFrame(columns=fallback_columns)
        csv_path = out / filename
        df.to_csv(csv_path, index=False)
        logger.info("Saved %s → %s (%d rows)", filename, csv_path, len(df))


def run_error_analysis(config: dict[str, Any]) -> dict[str, Any]:
    """Load predictions and run error analysis.

    Args:
        config: Parsed project config dictionary.

    Returns:
        Error analysis report produced by build_error_analysis_report.

    Raises:
        FileNotFoundError: If predictions.csv does not exist in report_dir.
    """
    report_dir = Path(get_required(config, "evaluation.report_dir"))
    predictions_path = report_dir / "predictions.csv"

    if not predictions_path.exists():
        raise FileNotFoundError(
            f"predictions.csv not found at '{predictions_path}'. "
            "Run evaluate.py first to generate it."
        )

    logger.info("Reading predictions from %s", predictions_path)
    df = pd.read_csv(predictions_path)

    ea_cfg = config.get("error_analysis", {})
    high_confidence_threshold: float = float(
        ea_cfg.get("high_confidence_threshold", _DEFAULT_HIGH_CONFIDENCE_THRESHOLD)
    )
    low_confidence_threshold: float = float(
        ea_cfg.get("low_confidence_threshold", _DEFAULT_LOW_CONFIDENCE_THRESHOLD)
    )
    top_n: int = int(ea_cfg.get("top_n", _DEFAULT_TOP_N))

    report = build_error_analysis_report(
        df,
        high_confidence_threshold=high_confidence_threshold,
        low_confidence_threshold=low_confidence_threshold,
        top_n=top_n,
    )

    logger.info(
        "Error analysis complete — total_examples=%d  total_errors=%d  overall_accuracy=%.4f",
        report["total_examples"],
        report["total_errors"],
        report["overall_accuracy"],
    )

    save_error_analysis_artifacts(report_dir, report)
    return report


def main() -> None:
    """Entry point: parse CLI args, load config, run error analysis."""
    parser = argparse.ArgumentParser(description="Offline error analysis from predictions.csv.")
    parser.add_argument(
        "--config",
        default="configs/full_finetune.yaml",
        help="Path to YAML config file (default: configs/full_finetune.yaml).",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    setup_logging(config)

    run_error_analysis(config)


if __name__ == "__main__":
    main()
