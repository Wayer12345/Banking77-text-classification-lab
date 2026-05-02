"""Run multiple experiment configs sequentially and collect a summary CSV.

Orchestrates (DAPT →) train → evaluate → error-analysis → calibrate →
robustness for each supplied config, then aggregates per-experiment metrics
into a single summary CSV.

Usage:
    python scripts/run_experiment_suite.py \
        --configs configs/full_finetune.yaml configs/frozen_encoder.yaml \
        --summary-path artifacts/reports/experiment_summary.csv

    # Skip DAPT stage even when config has a `dapt` section:
    python scripts/run_experiment_suite.py \
        --configs configs/dapt_then_finetune.yaml \
        --skip-dapt \
        --summary-path artifacts/reports/experiment_summary.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.analyze_errors import run_error_analysis
from scripts.calibrate import run_calibration
from scripts.evaluate import run_evaluation
from scripts.evaluate_robustness import run_robustness_evaluation
from scripts.run_dapt import run_dapt
from scripts.train import run_training
from transferlab.utils.config import load_yaml_config
from transferlab.utils.io import ensure_parent_dir
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_DEFAULT_CONFIGS: list[str] = [
    "configs/full_finetune.yaml",
    "configs/frozen_encoder.yaml",
    "configs/gradual_unfreezing.yaml",
    "configs/lora.yaml",
    "configs/dapt_then_finetune.yaml",
]


# ---------------------------------------------------------------------------
# Custom exception to carry stage metadata
# ---------------------------------------------------------------------------


class StageError(RuntimeError):
    """Wraps a stage exception and carries the originating stage name."""

    def __init__(self, stage: str, cause: Exception) -> None:
        super().__init__(f"Stage '{stage}' failed: {cause}")
        self.stage = stage
        self.cause = cause


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_metric(metrics: dict[str, Any], possible_names: list[str]) -> float | None:
    """Return the first matching value from *metrics*, or None if none found."""
    for name in possible_names:
        if name in metrics:
            return metrics[name]
    return None


def _safe_read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file and return its contents; return {} on any error."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Summary collection
# ---------------------------------------------------------------------------


def collect_experiment_summary(config_path: str | Path) -> dict[str, Any]:
    """Read post-run artifacts for one config and assemble a flat summary dict.

    Resolves artifact paths from the config, then reads strategy_summary.json,
    metrics.json, calibration_metrics.json, robustness_report.json, and
    dapt_metrics.json (when a DAPT section is present).  Missing files produce
    None values; nothing raises.

    Args:
        config_path: Path to the experiment YAML config.

    Returns:
        Flat dictionary with experiment metadata and all available metrics.
        Includes DAPT columns (dapt_used, dapt_output_dir, dapt_eval_loss)
        for any config that declares a ``dapt`` section.
    """
    config_path = Path(config_path)
    config = load_yaml_config(config_path)

    strategy: str = config.get("strategy", {}).get("name", "full_finetune")
    model_dir = Path(config.get("training", {}).get("output_dir", ""))
    eval_cfg: dict[str, Any] = config.get("evaluation", {})
    report_dir = Path(eval_cfg.get("report_dir", ""))
    calibrator_dir = Path(config.get("calibration", {}).get("calibrator_dir", ""))  # noqa: F841

    robustness_cfg: dict[str, Any] = config.get("robustness", {})
    if robustness_cfg.get("report_dir"):
        robustness_report_dir = Path(robustness_cfg["report_dir"])
    else:
        robustness_report_dir = report_dir / "robustness"

    summary: dict[str, Any] = {
        "config_path": str(config_path),
        "strategy": strategy,
        "model_dir": str(model_dir),
        "report_dir": str(report_dir),
        "status": "success",
    }

    # --- strategy_summary.json (trainable params) ---
    strategy_data = _safe_read_json(model_dir / "strategy_summary.json")
    summary["trainable_params"] = strategy_data.get("trainable_params")
    summary["total_params"] = strategy_data.get("total_params")
    summary["trainable_ratio"] = strategy_data.get("trainable_ratio")

    # --- metrics.json (eval metrics) ---
    metrics_data = _safe_read_json(report_dir / "metrics.json")
    summary["accuracy"] = get_metric(metrics_data, ["accuracy", "test_accuracy", "eval_accuracy"])
    summary["balanced_accuracy"] = get_metric(
        metrics_data,
        ["balanced_accuracy", "test_balanced_accuracy", "eval_balanced_accuracy"],
    )
    summary["f1_macro"] = get_metric(metrics_data, ["f1_macro", "test_f1_macro", "eval_f1_macro"])
    summary["f1_weighted"] = get_metric(
        metrics_data, ["f1_weighted", "test_f1_weighted", "eval_f1_weighted"]
    )
    summary["precision_macro"] = get_metric(
        metrics_data, ["precision_macro", "test_precision_macro", "eval_precision_macro"]
    )
    summary["recall_macro"] = get_metric(
        metrics_data, ["recall_macro", "test_recall_macro", "eval_recall_macro"]
    )

    # --- calibration_metrics.json ---
    # Structure: {"temperature": T, "before": {"ece": ..., "mce": ...}, "after": {...}}
    cal_data = _safe_read_json(report_dir / "calibration_metrics.json")
    summary["temperature"] = cal_data.get("temperature")
    summary["ece_before"] = cal_data.get("before", {}).get("ece")
    summary["ece_after"] = cal_data.get("after", {}).get("ece")
    summary["mce_before"] = cal_data.get("before", {}).get("mce")
    summary["mce_after"] = cal_data.get("after", {}).get("mce")

    # --- robustness_report.json ---
    # Structure: {"metrics_by_noise": {"clean": {...}, "typos": {...}, ...}}
    rob_data = _safe_read_json(robustness_report_dir / "robustness_report.json")
    metrics_by_noise: dict[str, dict[str, Any]] = rob_data.get("metrics_by_noise", {})
    summary["clean_accuracy_all"] = metrics_by_noise.get("clean", {}).get("accuracy_all")
    summary["typos_accuracy_all"] = metrics_by_noise.get("typos", {}).get("accuracy_all")
    summary["word_dropout_accuracy_all"] = metrics_by_noise.get("word_dropout", {}).get(
        "accuracy_all"
    )
    summary["truncate_accuracy_all"] = metrics_by_noise.get("truncate", {}).get("accuracy_all")
    summary["remove_punctuation_accuracy_all"] = metrics_by_noise.get("remove_punctuation", {}).get(
        "accuracy_all"
    )
    summary["clean_abstention_rate"] = metrics_by_noise.get("clean", {}).get("abstention_rate")
    summary["typos_abstention_rate"] = metrics_by_noise.get("typos", {}).get("abstention_rate")

    # --- DAPT metrics (only when config declares a dapt section) ---
    dapt_cfg: dict[str, Any] = config.get("dapt", {})
    dapt_output_dir: str | None = dapt_cfg.get("output_dir")
    summary["dapt_used"] = bool(dapt_cfg)
    summary["dapt_output_dir"] = dapt_output_dir

    dapt_eval_loss: float | None = None
    if dapt_output_dir:
        dapt_metrics = _safe_read_json(Path(dapt_output_dir) / "dapt_metrics.json")
        dapt_eval_loss = dapt_metrics.get("eval_loss")
    summary["dapt_eval_loss"] = dapt_eval_loss

    return summary


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------


def run_single_experiment(
    config_path: str | Path,
    skip_dapt: bool = False,
    skip_train: bool = False,
    skip_evaluate: bool = False,
    skip_error_analysis: bool = False,
    skip_calibrate: bool = False,
    skip_robustness: bool = False,
) -> dict[str, Any]:
    """Run all pipeline stages for one config and return a summary dict.

    When the config contains a ``dapt`` section and *skip_dapt* is False, the
    DAPT stage runs first (before training).  Each subsequent stage is called
    with the parsed config dict.  Skipped stages are logged and bypassed.  If a
    stage raises, a :class:`StageError` is re-raised carrying the stage name.

    Args:
        config_path: Path to the YAML experiment config.
        skip_dapt: Skip the DAPT pre-training stage even if config has ``dapt``.
        skip_train: Skip the training stage.
        skip_evaluate: Skip the evaluation stage.
        skip_error_analysis: Skip the error analysis stage.
        skip_calibrate: Skip the calibration stage.
        skip_robustness: Skip the robustness evaluation stage.

    Returns:
        Summary dict from collect_experiment_summary with status "success".

    Raises:
        StageError: Wraps any stage exception, carrying the stage name.
    """
    config_path = Path(config_path)
    config = load_yaml_config(config_path)
    setup_logging(config)

    has_dapt_section = bool(config.get("dapt"))

    # Build ordered stage list; DAPT is prepended when applicable.
    stages: list[tuple[str, bool, Any]] = []

    if has_dapt_section:
        stages.append(("dapt", skip_dapt, run_dapt))

    stages += [
        ("train", skip_train, run_training),
        ("evaluate", skip_evaluate, run_evaluation),
        ("error_analysis", skip_error_analysis, run_error_analysis),
        ("calibrate", skip_calibrate, run_calibration),
        ("robustness", skip_robustness, run_robustness_evaluation),
    ]

    for stage_name, skip, fn in stages:
        if skip:
            logger.info("Skipping stage: %s", stage_name)
            continue
        logger.info("Running stage: %s", stage_name)
        try:
            fn(config)
        except Exception as exc:
            raise StageError(stage_name, exc) from exc
        logger.info("Stage completed: %s", stage_name)

    return collect_experiment_summary(config_path)


# ---------------------------------------------------------------------------
# Suite runner
# ---------------------------------------------------------------------------


def run_experiment_suite(
    config_paths: list[str | Path],
    summary_path: str | Path,
    skip_dapt: bool = False,
    skip_train: bool = False,
    skip_evaluate: bool = False,
    skip_error_analysis: bool = False,
    skip_calibrate: bool = False,
    skip_robustness: bool = False,
    stop_on_error: bool = False,
) -> pd.DataFrame:
    """Run all experiments sequentially and save a summary CSV.

    For each config path, runs run_single_experiment.  On success the row has
    status="success".  On failure (when stop_on_error=False) the row records
    status="failed", error_stage (the pipeline stage that failed), error_type
    (exception class name), and error_message, then the suite continues.

    Args:
        config_paths: Ordered list of YAML config paths to run.
        summary_path: Destination path for the summary CSV.
        skip_dapt: Skip the DAPT stage for every experiment.
        skip_train: Skip training for every experiment.
        skip_evaluate: Skip evaluation for every experiment.
        skip_error_analysis: Skip error analysis for every experiment.
        skip_calibrate: Skip calibration for every experiment.
        skip_robustness: Skip robustness evaluation for every experiment.
        stop_on_error: Re-raise the first exception instead of continuing.

    Returns:
        DataFrame with one row per experiment and all summary columns.
    """
    logger.info("Experiment suite starting. Configs to run: %s", list(config_paths))
    rows: list[dict[str, Any]] = []

    for config_path in config_paths:
        logger.info("=" * 60)
        logger.info("Starting experiment: %s", config_path)
        try:
            row = run_single_experiment(
                config_path=config_path,
                skip_dapt=skip_dapt,
                skip_train=skip_train,
                skip_evaluate=skip_evaluate,
                skip_error_analysis=skip_error_analysis,
                skip_calibrate=skip_calibrate,
                skip_robustness=skip_robustness,
            )
            logger.info("Experiment completed successfully: %s", config_path)
        except Exception as exc:
            if stop_on_error:
                raise
            logger.error(
                "Experiment failed: %s — %s: %s",
                config_path,
                type(exc).__name__,
                exc,
            )
            try:
                row = collect_experiment_summary(config_path)
            except Exception:
                row: dict[str, Any] = {"config_path": str(config_path)}

            row["status"] = "failed"
            # StageError carries the precise stage name; fall back for other exceptions.
            if isinstance(exc, StageError):
                row["error_stage"] = exc.stage
                row["error_type"] = type(exc.cause).__name__
                row["error_message"] = str(exc.cause)
            else:
                row["error_stage"] = None
                row["error_type"] = type(exc).__name__
                row["error_message"] = str(exc)

        rows.append(row)
        logger.info("Experiment status: %s — %s", config_path, row.get("status", "unknown"))
        logger.info("=" * 60)

    df = pd.DataFrame(rows)
    summary_path = Path(summary_path)
    ensure_parent_dir(summary_path)
    df.to_csv(summary_path, index=False)
    logger.info("Summary saved → %s", summary_path)
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and run the full experiment suite."""
    parser = argparse.ArgumentParser(
        description="Run multiple experiment configs sequentially and collect a summary CSV."
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=_DEFAULT_CONFIGS,
        help=(
            "One or more YAML config paths "
            "(default: full_finetune, frozen_encoder, gradual_unfreezing, lora, "
            "dapt_then_finetune)."
        ),
    )
    parser.add_argument(
        "--summary-path",
        default="artifacts/reports/experiment_summary.csv",
        help=(
            "Path where the summary CSV is written "
            "(default: artifacts/reports/experiment_summary.csv)."
        ),
    )
    parser.add_argument(
        "--skip-dapt",
        action="store_true",
        default=False,
        help="Skip the DAPT stage for all experiments even when config has a `dapt` section.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip the training stage for all experiments.",
    )
    parser.add_argument(
        "--skip-evaluate",
        action="store_true",
        help="Skip the evaluation stage for all experiments.",
    )
    parser.add_argument(
        "--skip-error-analysis",
        action="store_true",
        help="Skip the error analysis stage for all experiments.",
    )
    parser.add_argument(
        "--skip-calibrate",
        action="store_true",
        help="Skip the calibration stage for all experiments.",
    )
    parser.add_argument(
        "--skip-robustness",
        action="store_true",
        help="Skip the robustness evaluation stage for all experiments.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        default=False,
        help="Stop the suite on the first failure (default: continue to next config).",
    )
    args = parser.parse_args()

    run_experiment_suite(
        config_paths=args.configs,
        summary_path=args.summary_path,
        skip_dapt=args.skip_dapt,
        skip_train=args.skip_train,
        skip_evaluate=args.skip_evaluate,
        skip_error_analysis=args.skip_error_analysis,
        skip_calibrate=args.skip_calibrate,
        skip_robustness=args.skip_robustness,
        stop_on_error=args.stop_on_error,
    )


if __name__ == "__main__":
    main()
