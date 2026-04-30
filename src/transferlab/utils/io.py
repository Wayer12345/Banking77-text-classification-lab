"""Generic file I/O helpers for JSON, YAML, JSONL, and path utilities."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml


def ensure_parent_dir(path: str | Path) -> Path:
    """Create parent directory of *path* if absent and return a Path object."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: str | Path) -> Any:
    """Read and return parsed JSON from a UTF-8 file.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSON file not found: '{p}'.")
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str | Path, data: Any) -> None:
    """Serialize *data* as indented JSON and write to *path*, creating parent dirs."""
    p = ensure_parent_dir(path)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and return a dict.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If YAML is empty or root is not a mapping.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"YAML file not found: '{p}'.")
    try:
        with p.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in '{p}': {exc}") from exc
    if loaded is None:
        raise ValueError(f"YAML file '{p}' is empty.")
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML root must be a mapping in '{p}'.")
    return loaded


def write_yaml(path: str | Path, data: Mapping[str, Any]) -> None:
    """Write *data* as human-readable YAML, creating parent dirs as needed."""
    p = ensure_parent_dir(path)
    with p.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(data), fh, default_flow_style=False, allow_unicode=True)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file and return a list of dicts, skipping empty lines.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If a non-empty line is not a JSON object.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSONL file not found: '{p}'.")
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                raise ValueError(f"Line {lineno} in '{p}' is not a JSON object: {stripped!r}")
            records.append(parsed)
    return records


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Write *records* as JSONL (one JSON object per line), creating parent dirs."""
    p = ensure_parent_dir(path)
    with p.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(dict(record), ensure_ascii=False) + "\n")


def read_lines(path: str | Path) -> list[str]:
    """Read a UTF-8 text file and return non-empty, stripped lines.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Text file not found: '{p}'.")
    return [line for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def copy_file(src: str | Path, dst: str | Path) -> Path:
    """Copy *src* to *dst*, creating parent dirs of *dst* as needed.

    Returns:
        Path to the destination file.
    """
    import shutil

    src_path = Path(src)
    dst_path = ensure_parent_dir(dst)
    shutil.copy2(src_path, dst_path)
    return dst_path
