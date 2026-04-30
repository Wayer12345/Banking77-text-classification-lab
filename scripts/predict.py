"""CLI script for local inference using a trained sequence-classification model.

Accepts a single text string or a plain-text file (one example per line) and
outputs prediction results as JSON (single) or JSONL (batch).

Usage:
    # Single text
    python scripts/predict.py --config configs/full_finetune.yaml \
        --text "How do I reset my card PIN?"

    # File input
    python scripts/predict.py --config configs/full_finetune.yaml \
        --input-file examples.txt --output-file predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from transferlab.inference.predictor import Predictor
from transferlab.utils.config import load_yaml_config
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_DEFAULT_ABSTENTION_THRESHOLD = 0.5
_DEFAULT_MAX_LENGTH = 512


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def _resolve_inference_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Derive inference settings from the config, with fallback logic.

    Prefers the explicit ``inference`` section; falls back to fields
    scattered across ``calibration``, ``evaluation``, ``training``, and
    ``model`` sections when ``inference`` is absent.

    Args:
        config: Parsed YAML config dictionary.

    Returns:
        Flat dict with keys: model_dir, label_mapping_path,
        temperature_path (may be None), abstention_threshold, max_length.

    Raises:
        KeyError: If no usable model_dir can be found in the config.
    """
    inf = config.get("inference")
    if inf:
        model_dir = inf["model_dir"]
        label_mapping_path = inf.get(
            "label_mapping_path",
            str(Path(model_dir) / "label_mapping.json"),
        )
        temperature_path = inf.get("temperature_path")
        abstention_threshold = inf.get("abstention_threshold", _DEFAULT_ABSTENTION_THRESHOLD)
        max_length = inf.get("max_length", _DEFAULT_MAX_LENGTH)
        return {
            "model_dir": model_dir,
            "label_mapping_path": label_mapping_path,
            "temperature_path": temperature_path,
            "abstention_threshold": abstention_threshold,
            "max_length": max_length,
        }

    # Fallback: derive model_dir from other config sections
    cal = config.get("calibration", {})
    ev = config.get("evaluation", {})
    tr = config.get("training", {})

    model_dir = cal.get("model_dir") or ev.get("model_dir") or tr.get("output_dir")
    if not model_dir:
        raise KeyError(
            "Cannot determine model_dir: add an 'inference.model_dir' key to the config "
            "or ensure one of calibration.model_dir / evaluation.model_dir / "
            "training.output_dir is present."
        )

    label_mapping_path = str(Path(model_dir) / "label_mapping.json")

    calibrator_dir = cal.get("calibrator_dir")
    temperature_path = str(Path(calibrator_dir) / "temperature.json") if calibrator_dir else None

    max_length = config.get("model", {}).get("max_length", _DEFAULT_MAX_LENGTH)

    return {
        "model_dir": model_dir,
        "label_mapping_path": label_mapping_path,
        "temperature_path": temperature_path,
        "abstention_threshold": _DEFAULT_ABSTENTION_THRESHOLD,
        "max_length": max_length,
    }


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _read_input_file(path: str | Path) -> list[str]:
    """Read a plain-text file and return non-empty lines.

    Args:
        path: Path to the file (UTF-8 encoded, one example per line).

    Returns:
        List of non-empty, stripped text strings.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.strip()]


def _write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    """Write a list of dicts to a JSONL file (one JSON object per line).

    Args:
        path: Output file path.
        records: List of dicts to serialise.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Core orchestration
# ---------------------------------------------------------------------------


def run_prediction(
    config: dict[str, Any],
    text: str | None,
    input_file: str | Path | None,
    output_file: str | Path | None,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run inference and return predictions.

    Resolves inference settings from *config*, builds a :class:`Predictor`,
    runs prediction on the supplied text or file, and optionally writes
    output to *output_file*.

    Args:
        config: Parsed YAML config dictionary.
        text: Single input text, or ``None`` when *input_file* is used.
        input_file: Path to a plain-text file, or ``None`` when *text* is used.
        output_file: Optional path to write JSONL output when *input_file* is used.
        device: Device string forwarded to :class:`Predictor`; auto-selected when ``None``.

    Returns:
        List of prediction dicts (one element for single-text mode).

    Raises:
        ValueError: If both *text* and *input_file* are given, or neither.
        FileNotFoundError: If *input_file* does not exist.
    """
    if text is not None and input_file is not None:
        raise ValueError("Pass either --text or --input-file, not both.")
    if text is None and input_file is None:
        raise ValueError("Either --text or --input-file is required.")
    if input_file is not None and not Path(input_file).exists():
        raise FileNotFoundError(f"--input-file not found: {input_file}")

    settings = _resolve_inference_settings(config)

    logger.info("model_dir: %s", settings["model_dir"])

    predictor = Predictor(
        model_dir=settings["model_dir"],
        label_mapping_path=settings["label_mapping_path"],
        temperature_path=settings["temperature_path"],
        abstention_threshold=settings["abstention_threshold"],
        max_length=settings["max_length"],
        device=device,
    )

    if text is not None:
        texts = [text]
    else:
        texts = _read_input_file(input_file)  # type: ignore[arg-type]

    logger.info("Number of examples: %d", len(texts))

    predictions = predictor.predict_batch(texts)

    if input_file is not None and output_file is not None:
        logger.info("Writing predictions to: %s", output_file)
        _write_jsonl(output_file, predictions)

    return predictions


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run local inference with a trained BBC-news classification model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="configs/full_finetune.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Single input text to classify.",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        metavar="PATH",
        help="Path to a plain-text file with one example per line.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        metavar="PATH",
        help="Path to write JSONL output (only used with --input-file).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help='Target device, e.g. "cpu", "cuda", "mps". Auto-detected when omitted.',
    )
    return parser


def main() -> None:
    """Entry point: parse CLI arguments, run prediction, print results."""
    parser = _build_parser()
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    setup_logging(config)

    predictions = run_prediction(
        config=config,
        text=args.text,
        input_file=args.input_file,
        output_file=args.output_file,
        device=args.device,
    )

    if args.text is not None:
        print(json.dumps(predictions[0], indent=2, ensure_ascii=False))
    else:
        # batch: write to stdout only when no output file was requested
        if args.output_file is None:
            for record in predictions:
                print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
