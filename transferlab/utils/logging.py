"""Reusable logging helpers for project scripts."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(
    config: Mapping[str, Any],
    *,
    default_level: str = "INFO",
    log_format: str = DEFAULT_LOG_FORMAT,
    force: bool = True,
) -> None:
    """Configure root logging from config with sane defaults."""
    logging_config = config.get("logging") or {}

    if not isinstance(logging_config, Mapping):
        raise ValueError("Config field 'logging' must be a mapping.")

    level_name = str(logging_config.get("level", default_level)).upper()
    level = getattr(logging, level_name, None)

    if not isinstance(level, int):
        raise ValueError(f"Invalid logging level in config: '{level_name}'")

    logging.basicConfig(
        level=level,
        format=log_format,
        force=force,
    )
