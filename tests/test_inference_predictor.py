"""Tests for transferlab.inference.predictor.Predictor.

Covers __init__ validation, predict, and predict_batch without downloading
any real model artefacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from transferlab.inference.predictor import Predictor

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LABEL_MAPPING = {"business": 0, "sport": 1, "tech": 2}

# ---------------------------------------------------------------------------
# Fake model / tokenizer helpers
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    def __call__(self, text: str, **kwargs) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }


class _FakeModelOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _FakeModel:
    _DEFAULT_LOGITS = torch.tensor([[0.1, 2.0, 0.3]])

    def __init__(self, logits: torch.Tensor | None = None) -> None:
        self._logits = logits if logits is not None else self._DEFAULT_LOGITS

    def to(self, device):  # noqa: ANN001
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs) -> _FakeModelOutput:
        return _FakeModelOutput(self._logits)


def _patch_transformers(monkeypatch, fake_model: _FakeModel | None = None) -> None:
    """Replace AutoTokenizer and AutoModelForSequenceClassification with fakes."""
    tok = _FakeTokenizer()
    mdl = fake_model or _FakeModel()
    monkeypatch.setattr(
        "transferlab.inference.predictor.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: tok,
    )
    monkeypatch.setattr(
        "transferlab.inference.predictor.AutoModelForSequenceClassification.from_pretrained",
        lambda *args, **kwargs: mdl,
    )


def _write_label_mapping(directory: Path, mapping: dict) -> None:
    (directory / "label_mapping.json").write_text(json.dumps(mapping))


def _make_predictor(
    tmp_path: Path,
    monkeypatch,
    *,
    fake_model: _FakeModel | None = None,
    threshold: float = 0.5,
) -> Predictor:
    """Create a ready-to-use Predictor backed entirely by fakes."""
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    _patch_transformers(monkeypatch, fake_model)
    _write_label_mapping(model_dir, _LABEL_MAPPING)
    return Predictor(model_dir, abstention_threshold=threshold, device="cpu")


# ---------------------------------------------------------------------------
# __init__ – validation
# ---------------------------------------------------------------------------


def test_predictor_missing_model_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path / "no_such_dir")


def test_predictor_missing_label_mapping(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _patch_transformers(monkeypatch)
    with pytest.raises(FileNotFoundError):
        Predictor(model_dir, label_mapping_path=tmp_path / "missing.json")


def test_predictor_invalid_label_mapping_empty(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _patch_transformers(monkeypatch)
    _write_label_mapping(model_dir, {})
    with pytest.raises(ValueError):
        Predictor(model_dir)


def test_predictor_invalid_label_mapping_non_contiguous_ids(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _patch_transformers(monkeypatch)
    _write_label_mapping(model_dir, {"a": 0, "b": 2})
    with pytest.raises(ValueError):
        Predictor(model_dir)


def test_predictor_invalid_temperature(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _patch_transformers(monkeypatch)
    _write_label_mapping(model_dir, _LABEL_MAPPING)
    (model_dir / "temperature.json").write_text(json.dumps({"temperature": -1}))
    with pytest.raises(ValueError):
        Predictor(model_dir)


def test_predictor_rejects_invalid_threshold(tmp_path: Path) -> None:
    # ValueError is raised before tokenizer/model loading; no monkeypatching needed.
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    with pytest.raises(ValueError):
        Predictor(model_dir, abstention_threshold=-0.1)
    with pytest.raises(ValueError):
        Predictor(model_dir, abstention_threshold=1.1)


def test_predictor_rejects_invalid_max_length(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    with pytest.raises(ValueError):
        Predictor(model_dir, max_length=0)


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


def test_predict_success_with_monkeypatch(tmp_path: Path, monkeypatch) -> None:
    predictor = _make_predictor(tmp_path, monkeypatch)
    result = predictor.predict("some text")

    assert {
        "label",
        "raw_label",
        "confidence",
        "abstained",
        "probabilities",
        "model_dir",
        "temperature",
    }.issubset(result.keys())
    assert result["raw_label"] == "sport"
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert result["abstained"] is False
    assert result["label"] == "sport"


def test_predict_applies_abstention(tmp_path: Path, monkeypatch) -> None:
    # Near-uniform logits → top confidence well below 0.9 threshold → abstain.
    fake_model = _FakeModel(logits=torch.tensor([[1.0, 1.1, 1.0]]))
    predictor = _make_predictor(tmp_path, monkeypatch, fake_model=fake_model, threshold=0.9)
    result = predictor.predict("some text")
    assert result["abstained"] is True
    assert result["label"] == "ABSTAIN"


def test_predict_applies_temperature(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _patch_transformers(monkeypatch)
    _write_label_mapping(model_dir, _LABEL_MAPPING)
    (model_dir / "temperature.json").write_text(json.dumps({"temperature": 2.0}))
    predictor = Predictor(model_dir, device="cpu")
    result = predictor.predict("some text")
    assert result["temperature"] == 2.0


def test_predict_rejects_empty_text(tmp_path: Path, monkeypatch) -> None:
    predictor = _make_predictor(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        predictor.predict("")
    with pytest.raises(ValueError):
        predictor.predict("   ")


# ---------------------------------------------------------------------------
# predict_batch
# ---------------------------------------------------------------------------


def test_predict_batch_success(tmp_path: Path, monkeypatch) -> None:
    predictor = _make_predictor(tmp_path, monkeypatch)
    results = predictor.predict_batch(["text one", "text two"])
    assert len(results) == 2


def test_predict_batch_rejects_empty_list(tmp_path: Path, monkeypatch) -> None:
    predictor = _make_predictor(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        predictor.predict_batch([])


def test_predict_batch_rejects_invalid_text(tmp_path: Path, monkeypatch) -> None:
    predictor = _make_predictor(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        predictor.predict_batch(["valid", ""])
