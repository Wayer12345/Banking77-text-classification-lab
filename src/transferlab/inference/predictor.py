"""Runtime inference layer for BBC-news classification.

Loads a fine-tuned model, tokenizer, and optional calibration artefacts,
then exposes ``predict`` and ``predict_batch`` for single and bulk inference.
Used by both the CLI script ``scripts/predict.py`` and the FastAPI serving layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from transferlab.calibration.temperature_scaling import apply_temperature
from transferlab.inference.abstention import predict_with_abstention


class Predictor:
    """Load a fine-tuned sequence-classification model and run inference.

    Supports optional temperature calibration and confidence-based abstention.
    Thread safety: each ``Predictor`` instance owns its own model; do not share
    instances across threads without external locking.

    Args:
        model_dir: Directory that contains the saved model, tokenizer, and
            (optionally) ``label_mapping.json`` and ``temperature.json``.
        label_mapping_path: Explicit path to ``label_mapping.json``.  Falls back
            to ``model_dir / "label_mapping.json"`` when omitted.
        temperature_path: Explicit path to ``temperature.json``.  Falls back to
            ``model_dir / "temperature.json"`` when omitted; disabled when that
            file does not exist either.
        abstention_threshold: Minimum confidence required to emit a concrete
            label.  Must be in ``[0, 1]``.
        max_length: Maximum token sequence length passed to the tokenizer.
        device: Target device string (e.g. ``"cuda"``, ``"cpu"``).  Auto-selected
            when ``None``.
    """

    def __init__(
        self,
        model_dir: str | Path,
        label_mapping_path: str | Path | None = None,
        temperature_path: str | Path | None = None,
        abstention_threshold: float = 0.5,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"model_dir does not exist: {self.model_dir}")

        if not (0.0 <= abstention_threshold <= 1.0):
            raise ValueError(
                f"abstention_threshold must be in [0, 1], got {abstention_threshold!r}"
            )
        if max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {max_length!r}")

        self.abstention_threshold = abstention_threshold
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.eval()

        self.device = self._select_device(device)
        self.model.to(self.device)

        mapping_path = (
            Path(label_mapping_path)
            if label_mapping_path is not None
            else self.model_dir / "label_mapping.json"
        )
        self.label2id, self.id2label = self._load_label_mapping(mapping_path)

        temp_path: Path | None = Path(temperature_path) if temperature_path is not None else None
        self.temperature = self._load_temperature(temp_path)

        if self.temperature is not None and self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature!r}")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def predict(self, text: str) -> dict[str, Any]:
        """Run inference on a single text string.

        Args:
            text: Input text to classify.  Must be a non-empty string.

        Returns:
            Dict with keys:
                - ``label``: final predicted label (``"ABSTAIN"`` if abstained)
                - ``raw_label``: top label before abstention
                - ``confidence``: probability of the top label
                - ``abstained``: whether the model abstained
                - ``probabilities``: mapping from every label to its probability
                - ``model_dir``: string path of the loaded model
                - ``temperature``: temperature value used (or ``None``)
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding=False,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.inference_mode():
            output = self.model(**encoding)

        logits: np.ndarray = output.logits.cpu().numpy()  # shape (1, num_classes)

        if self.temperature is not None:
            logits = apply_temperature(logits, self.temperature)

        probs: np.ndarray = self._softmax(logits)[0]  # shape (num_classes,)
        probabilities: dict[str, float] = {
            self.id2label[i]: float(probs[i]) for i in range(len(probs))
        }

        result = predict_with_abstention(
            probabilities,
            threshold=self.abstention_threshold,
        )

        return {
            "label": result["label"],
            "raw_label": result["raw_label"],
            "confidence": result["confidence"],
            "abstained": result["abstained"],
            "probabilities": probabilities,
            "model_dir": str(self.model_dir),
            "temperature": self.temperature,
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run inference on a list of text strings.

        Processes each text individually via :meth:`predict`.  Batch-level GPU
        optimisation is intentionally omitted to keep the implementation simple
        and to reuse all single-sample validation logic.

        Args:
            texts: Non-empty list of non-empty strings to classify.

        Returns:
            List of result dicts in the same order as ``texts``.  Each dict has
            the same schema as the return value of :meth:`predict`.
        """
        if not texts:
            raise ValueError("texts must be a non-empty list")
        return [self.predict(text) for text in texts]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _select_device(device: str | None) -> torch.device:
        """Resolve the target device, auto-detecting when *device* is ``None``."""
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _load_label_mapping(
        path: Path,
    ) -> tuple[dict[str, int], dict[int, str]]:
        """Load and validate a label mapping JSON file.

        Expects a JSON object whose keys are label strings and values are
        integer class indices forming a contiguous range ``[0, n-1]``.

        Args:
            path: Path to ``label_mapping.json``.

        Returns:
            ``(label2id, id2label)`` dicts.

        Raises:
            FileNotFoundError: If *path* does not exist.
            ValueError: If the mapping is empty or ids are non-contiguous.
        """
        if not path.exists():
            raise FileNotFoundError(f"label_mapping not found: {path}")

        with path.open() as fh:
            raw: dict[str, int] = json.load(fh)

        if not raw:
            raise ValueError(f"label_mapping is empty: {path}")

        label2id: dict[str, int] = {str(k): int(v) for k, v in raw.items()}
        num_labels = len(label2id)
        expected_ids = set(range(num_labels))
        actual_ids = set(label2id.values())

        if actual_ids != expected_ids:
            raise ValueError(
                f"label_mapping ids must be contiguous integers [0, {num_labels - 1}], "
                f"got {sorted(actual_ids)}"
            )

        id2label: dict[int, str] = {v: k for k, v in label2id.items()}
        return label2id, id2label

    def _load_temperature(self, path: Path | None) -> float | None:
        """Load the temperature scalar from a JSON file, if available.

        Resolution order:
        1. *path* when explicitly provided (raises if the file is missing).
        2. ``model_dir / "temperature.json"`` when it exists.
        3. ``None`` (calibration disabled).

        Args:
            path: Explicit temperature file path, or ``None`` for auto-detection.

        Returns:
            Temperature as a float, or ``None`` if calibration is disabled.

        Raises:
            FileNotFoundError: If an explicit *path* was given but does not exist.
            ValueError: If the loaded value is not a positive number.
        """
        if path is not None:
            if not path.exists():
                raise FileNotFoundError(f"temperature_path not found: {path}")
            return self._read_temperature_file(path)

        default_path = self.model_dir / "temperature.json"
        if default_path.exists():
            return self._read_temperature_file(default_path)

        return None

    @staticmethod
    def _read_temperature_file(path: Path) -> float:
        """Parse a temperature JSON file and return the scalar value."""
        with path.open() as fh:
            data = json.load(fh)

        # Accept {"temperature": 1.23} or bare scalar 1.23
        if isinstance(data, dict):
            if "temperature" not in data:
                raise ValueError(
                    f"temperature.json must contain a 'temperature' key, got: {list(data.keys())}"
                )
            value = data["temperature"]
        elif isinstance(data, (int, float)):
            value = data
        else:
            raise ValueError(
                f"temperature.json must be a number or dict with 'temperature' key, got {type(data)}"
            )

        temperature = float(value)
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature!r}")
        return temperature

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        """Compute numerically stable softmax along the last axis."""
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=-1, keepdims=True)
