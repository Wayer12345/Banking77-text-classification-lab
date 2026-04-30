"""Tests for transferlab.utils.io generic file I/O helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from transferlab.utils.io import (
    ensure_parent_dir,
    read_json,
    read_jsonl,
    read_yaml,
    write_json,
    write_jsonl,
    write_yaml,
)


# ---------------------------------------------------------------------------
# ensure_parent_dir
# ---------------------------------------------------------------------------


def test_ensure_parent_dir(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "dir" / "file.txt"
    result = ensure_parent_dir(target)
    assert result == target
    assert target.parent.exists()
    assert target.parent.is_dir()


def test_ensure_parent_dir_existing(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    result = ensure_parent_dir(target)
    assert result == target
    assert tmp_path.exists()


# ---------------------------------------------------------------------------
# read_json / write_json
# ---------------------------------------------------------------------------


def test_write_and_read_json(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    data = {"key": "value", "num": 42, "nested": {"a": [1, 2, 3]}}
    write_json(path, data)
    assert path.exists()
    loaded = read_json(path)
    assert loaded == data


def test_write_json_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "nested" / "out.json"
    write_json(path, {"x": 1})
    assert path.exists()


def test_read_json_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_json(tmp_path / "nonexistent.json")


def test_write_json_ensure_ascii_false(tmp_path: Path) -> None:
    path = tmp_path / "unicode.json"
    write_json(path, {"msg": "привет"})
    raw = path.read_text(encoding="utf-8")
    assert "привет" in raw


def test_write_json_indented(tmp_path: Path) -> None:
    path = tmp_path / "indented.json"
    write_json(path, {"a": 1})
    raw = path.read_text(encoding="utf-8")
    # indent=2 means newline after opening brace
    assert "\n" in raw


# ---------------------------------------------------------------------------
# read_yaml / write_yaml
# ---------------------------------------------------------------------------


def test_write_and_read_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    data = {"model": {"name": "bert", "max_length": 128}, "seed": 42}
    write_yaml(path, data)
    assert path.exists()
    loaded = read_yaml(path)
    assert loaded == data


def test_read_yaml_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_yaml(tmp_path / "missing.yaml")


def test_read_yaml_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        read_yaml(path)


def test_read_yaml_non_mapping_root(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        read_yaml(path)


def test_write_yaml_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "dir" / "cfg.yaml"
    write_yaml(path, {"k": "v"})
    assert path.exists()


# ---------------------------------------------------------------------------
# read_jsonl / write_jsonl
# ---------------------------------------------------------------------------


def test_write_and_read_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    records = [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}]
    write_jsonl(path, records)
    assert path.exists()
    loaded = read_jsonl(path)
    assert loaded == records


def test_read_jsonl_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_jsonl(tmp_path / "missing.jsonl")


def test_read_jsonl_ignores_empty_lines(tmp_path: Path) -> None:
    path = tmp_path / "sparse.jsonl"
    path.write_text(
        '{"a": 1}\n\n{"b": 2}\n\n', encoding="utf-8"
    )
    loaded = read_jsonl(path)
    assert loaded == [{"a": 1}, {"b": 2}]


def test_read_jsonl_rejects_non_object_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"ok": true}\n[1, 2, 3]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        read_jsonl(path)


def test_write_jsonl_creates_parent_dirs(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "out.jsonl"
    write_jsonl(path, [{"x": 0}])
    assert path.exists()


def test_write_jsonl_unicode(tmp_path: Path) -> None:
    path = tmp_path / "unicode.jsonl"
    write_jsonl(path, [{"msg": "мир"}])
    raw = path.read_text(encoding="utf-8")
    assert "мир" in raw
