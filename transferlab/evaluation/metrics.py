"""Classification metrics for Hugging Face Trainer's ``compute_metrics`` hook."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _extract_logits_and_labels(
    eval_pred: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits, labels) numpy arrays from a Trainer eval_pred."""
    if isinstance(eval_pred, tuple):
        logits, labels = eval_pred
    else:
        logits = eval_pred.predictions
        labels = eval_pred.label_ids

    # Some models return a tuple of tensors (e.g. (logits, hidden_states)).
    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    logits = np.asarray(logits, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    return logits, labels


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _safe_metric(fn: Callable[[], float], default: float = float("nan")) -> float:
    """Call fn(); return default on any exception."""
    try:
        return float(fn())
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_classification_metrics(eval_pred: Any) -> dict[str, float]:
    """Compute a comprehensive set of classification metrics for HF Trainer.

    Designed to be passed directly as ``compute_metrics`` to
    ``transformers.Trainer``. Handles both tuple ``(logits, labels)`` and
    ``EvalPrediction`` objects.

    ROC-AUC and log-loss are computed with a safe fallback to ``nan`` because
    they can fail when not all classes appear in the evaluation split.

    Args:
        eval_pred: Either a ``(logits, labels)`` tuple or a
            ``transformers.EvalPrediction`` with ``.predictions`` and
            ``.label_ids`` attributes.

    Returns:
        Dictionary mapping metric names to scalar float values.
    """
    logits, labels = _extract_logits_and_labels(eval_pred)
    predictions = np.argmax(logits, axis=-1)
    probabilities = _softmax(logits)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision_macro": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "recall_weighted": float(
            recall_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "f1_micro": float(f1_score(labels, predictions, average="micro", zero_division=0)),
        "matthews_corrcoef": _safe_metric(lambda: matthews_corrcoef(labels, predictions)),
        "cohen_kappa": _safe_metric(lambda: cohen_kappa_score(labels, predictions)),
        "log_loss": _safe_metric(lambda: log_loss(labels, probabilities)),
        "roc_auc_ovr_macro": _safe_metric(
            lambda: roc_auc_score(
                labels,
                probabilities,
                multi_class="ovr",
                average="macro",
            )
        ),
        "roc_auc_ovr_weighted": _safe_metric(
            lambda: roc_auc_score(
                labels,
                probabilities,
                multi_class="ovr",
                average="weighted",
            )
        ),
    }
    return metrics
