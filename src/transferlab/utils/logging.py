"""Reusable logging helpers for project scripts."""

from __future__ import annotations

import logging
from typing import Any

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(
    config: dict[str, Any],
    *,
    default_level: str = "INFO",
    log_format: str = DEFAULT_LOG_FORMAT,
) -> None:
    """Configure root logging from config with sane defaults.

    Args:
        config: Parsed project config dictionary.
        default_level: Fallback log level if config does not define one.
        log_format: Logging message format used by ``logging.basicConfig``.

    Raises:
        ValueError: If the configured log level is invalid.
    """
    level_name = str(config.get("logging", {}).get("level", default_level)).upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        raise ValueError(f"Invalid logging level in config: '{level_name}'")

    logging.basicConfig(level=level, format=log_format)
