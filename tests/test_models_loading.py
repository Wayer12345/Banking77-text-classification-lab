"""Tests for transferlab.inference.loader — smart model loading helpers.

Covers is_peft_model_dir and load_sequence_classifier dispatch logic without
downloading any real models or requiring GPU.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from transferlab.inference.loader import is_peft_model_dir, load_sequence_classifier

# The module under test — used as the monkeypatch namespace.
_LOADER_MODULE = "transferlab.inference.loader"


# ---------------------------------------------------------------------------
# is_peft_model_dir
# ---------------------------------------------------------------------------


def test_is_peft_model_dir_true(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert is_peft_model_dir(tmp_path) is True


def test_is_peft_model_dir_false(tmp_path: Path) -> None:
    assert is_peft_model_dir(tmp_path) is False


def test_is_peft_model_dir_accepts_string(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert is_peft_model_dir(str(tmp_path)) is True


# ---------------------------------------------------------------------------
# load_sequence_classifier — missing directory
# ---------------------------------------------------------------------------


def test_load_sequence_classifier_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Model directory not found"):
        load_sequence_classifier(tmp_path / "does_not_exist")


# ---------------------------------------------------------------------------
# load_sequence_classifier — dispatches to PEFT loader
# ---------------------------------------------------------------------------


def test_load_sequence_classifier_uses_peft_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "peft_model"
    model_dir.mkdir()
    (model_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    fake_peft_cfg = MagicMock()
    fake_peft_cfg.base_model_name_or_path = "distilbert-base-uncased"
    fake_base_model = MagicMock()
    fake_peft_model = MagicMock()
    peft_model_calls: list[str] = []

    monkeypatch.setattr(
        f"{_LOADER_MODULE}.PeftConfig.from_pretrained",
        lambda path, **kw: fake_peft_cfg,
    )
    monkeypatch.setattr(
        f"{_LOADER_MODULE}.AutoConfig.from_pretrained",
        lambda path, **kw: MagicMock(),
    )
    monkeypatch.setattr(
        f"{_LOADER_MODULE}.AutoModelForSequenceClassification.from_pretrained",
        lambda *a, **kw: fake_base_model,
    )
    monkeypatch.setattr(
        f"{_LOADER_MODULE}.PeftModel.from_pretrained",
        lambda base, path, **kw: (peft_model_calls.append(str(path)), fake_peft_model)[1],
    )

    result = load_sequence_classifier(model_dir)

    assert result is fake_peft_model
    assert len(peft_model_calls) == 1, "PeftModel.from_pretrained must be called exactly once"
    assert peft_model_calls[0] == str(model_dir)


# ---------------------------------------------------------------------------
# load_sequence_classifier — dispatches to standard HF loader
# ---------------------------------------------------------------------------


def test_load_sequence_classifier_uses_standard_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "standard_model"
    model_dir.mkdir()
    # No adapter_config.json → plain HF checkpoint.

    fake_model = MagicMock()
    hf_calls: list[str] = []

    monkeypatch.setattr(
        f"{_LOADER_MODULE}.AutoModelForSequenceClassification.from_pretrained",
        lambda path, **kw: (hf_calls.append(str(path)), fake_model)[1],
    )

    result = load_sequence_classifier(model_dir)

    assert result is fake_model
    assert len(hf_calls) == 1, "Standard HF loader must be called exactly once"
    assert hf_calls[0] == str(model_dir)


# ---------------------------------------------------------------------------
# load_sequence_classifier — PEFT loader NOT called for plain checkpoints
# ---------------------------------------------------------------------------


def test_load_sequence_classifier_peft_loader_not_called_for_standard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "standard_model"
    model_dir.mkdir()

    peft_calls: list[str] = []
    monkeypatch.setattr(
        f"{_LOADER_MODULE}.PeftModel.from_pretrained",
        lambda base, path, **kw: peft_calls.append(str(path)),
    )
    monkeypatch.setattr(
        f"{_LOADER_MODULE}.AutoModelForSequenceClassification.from_pretrained",
        lambda path, **kw: MagicMock(),
    )

    load_sequence_classifier(model_dir)

    assert peft_calls == [], "PeftModel.from_pretrained must NOT be called for a plain checkpoint"
