"""CLI entrypoint for the Banking77 operations classification FastAPI serving layer.

Reads a YAML config, resolves predictor settings, and launches uvicorn.
No ML logic here — model construction is delegated to ``create_app``.

Usage:
    python scripts/serve.py --config configs/full_finetune.yaml
    python scripts/serve.py --config configs/full_finetune.yaml --host 0.0.0.0 --port 8080
    python scripts/serve.py --config configs/full_finetune.yaml --device cpu --reload
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import uvicorn

from transferlab.serving.api import create_app
from transferlab.utils.config import load_yaml_config
from transferlab.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_DEFAULT_ABSTENTION_THRESHOLD = 0.5
_DEFAULT_MAX_LENGTH = 512


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def resolve_predictor_settings(
    config: dict[str, Any],
    device: str | None = None,
) -> dict[str, Any]:
    """Derive predictor constructor kwargs from config, with fallback logic.

    Prefers the explicit ``inference`` section; falls back to fields
    scattered across ``calibration``, ``evaluation``, ``training``, and
    ``model`` sections when ``inference`` is absent.  The optional CLI
    ``--device`` flag always overrides whatever the config specifies.

    Args:
        config: Parsed YAML config dictionary.
        device: Device string from the CLI (e.g. ``"cpu"``, ``"cuda"``).
            When ``None`` the value is not included in the returned dict
            (Predictor uses its own default auto-detection).

    Returns:
        Flat dict with keys: model_dir, label_mapping_path,
        temperature_path (may be ``None``), abstention_threshold,
        max_length, and optionally device.

    Raises:
        KeyError: If no usable model_dir can be found in the config.
    """
    inf = config.get("inference") or {}
    cal = config.get("calibration") or {}
    ev = config.get("evaluation") or {}
    tr = config.get("training") or {}
    mdl = config.get("model") or {}

    # -- model_dir -----------------------------------------------------------
    model_dir: str | None = (
        inf.get("model_dir") or cal.get("model_dir") or ev.get("model_dir") or tr.get("output_dir")
    )
    if not model_dir:
        raise KeyError(
            "Cannot determine model_dir: add an 'inference.model_dir' key to the config "
            "or ensure one of calibration.model_dir / evaluation.model_dir / "
            "training.output_dir is present."
        )

    # -- label_mapping_path --------------------------------------------------
    label_mapping_path: str = inf.get(
        "label_mapping_path",
        str(Path(model_dir) / "label_mapping.json"),
    )

    # -- temperature_path ----------------------------------------------------
    temperature_path: str | None = inf.get("temperature_path")
    if temperature_path is None:
        calibrator_dir = cal.get("calibrator_dir")
        if calibrator_dir:
            temperature_path = str(Path(calibrator_dir) / "temperature.json")

    # -- abstention_threshold ------------------------------------------------
    abstention_threshold: float = float(
        inf.get("abstention_threshold", _DEFAULT_ABSTENTION_THRESHOLD)
    )

    # -- max_length ----------------------------------------------------------
    max_length: int = int(inf.get("max_length") or mdl.get("max_length") or _DEFAULT_MAX_LENGTH)

    settings: dict[str, Any] = {
        "model_dir": model_dir,
        "label_mapping_path": label_mapping_path,
        "temperature_path": temperature_path,
        "abstention_threshold": abstention_threshold,
        "max_length": max_length,
    }

    # -- device (CLI wins over everything) -----------------------------------
    if device is not None:
        settings["device"] = device

    return settings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the Banking77 operations classification FastAPI service.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="configs/full_finetune.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Network interface to bind.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to listen on.",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload (development only).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override the device used for inference (e.g. cpu, cuda, mps).",
    )
    return parser


def main() -> None:
    """Parse CLI arguments, build the app, and start uvicorn."""
    parser = _build_parser()
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    setup_logging(config)

    logger.info("Loaded config from '%s'", args.config)

    settings = resolve_predictor_settings(config, device=args.device)
    logger.info(
        "Predictor settings resolved — model_dir=%s device=%s",
        settings["model_dir"],
        settings.get("device", "<auto>"),
    )

    app = create_app(predictor_settings=settings)

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
