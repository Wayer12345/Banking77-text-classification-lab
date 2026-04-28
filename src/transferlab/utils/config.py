"""Reusable config helpers for script-level validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML config file.

    Args:
        path: Path to YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist or is not a file.
        ValueError: If YAML is invalid, empty, or has non-mapping root.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file was not found: '{config_path}'.")
    if not config_path.is_file():
        raise FileNotFoundError(f"Config path exists but is not a file: '{config_path}'.")

    try:
        with config_path.open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in config file '{config_path}': {error}") from error

    if loaded is None:
        raise ValueError(f"Config file '{config_path}' is empty.")
    if not isinstance(loaded, dict):
        raise ValueError(f"Config root must be a mapping in '{config_path}'.")

    return loaded


def get_required(config: dict[str, Any], dotted_key: str) -> Any:
    """Return required nested config value by dotted path.

    Args:
        config: Parsed configuration dictionary.
        dotted_key: Nested key in dotted notation, for example ``data.raw_path``.

    Returns:
        The value found at the requested nested key.

    Raises:
        KeyError: If any part of the dotted path is missing.
    """
    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"Missing required config key: '{dotted_key}'")
        current = current[part]
    return current
