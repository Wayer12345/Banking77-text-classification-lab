"""Pure-numpy calibration metrics: ECE, MCE, and per-bin statistics."""

from __future__ import annotations

import math

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert 2-D logit array to probabilities via numerically stable softmax."""
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got shape {logits.shape}")
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def get_confidences_and_predictions(
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (max-probability confidence, argmax prediction) for each sample."""
    if probabilities.ndim != 2:
        raise ValueError(f"probabilities must be 2D, got shape {probabilities.shape}")
    if probabilities.min() < 0.0 or probabilities.max() > 1.0:
        raise ValueError("probabilities must be in [0, 1]")
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    return confidences, predictions


def _validate_inputs(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int,
) -> None:
    if probabilities.ndim != 2:
        raise ValueError(f"probabilities must be 2D, got shape {probabilities.shape}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {labels.shape}")
    if len(labels) == 0:
        raise ValueError("labels must not be empty")
    if len(labels) != probabilities.shape[0]:
        raise ValueError(
            f"labels length {len(labels)} does not match "
            f"probabilities rows {probabilities.shape[0]}"
        )
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")


def _bin_indices(confidences: np.ndarray, n_bins: int) -> np.ndarray:
    """Map each confidence value to a bin index in [0, n_bins - 1].

    Confidence == 1.0 is clamped into the last bin.
    """
    indices = np.floor(confidences * n_bins).astype(int)
    return np.clip(indices, 0, n_bins - 1)


def compute_ece(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE).

    ECE = sum over bins of (bin_size / n_samples) * |bin_accuracy - bin_confidence|.
    """
    _validate_inputs(probabilities, labels, n_bins)
    confidences, predictions = get_confidences_and_predictions(probabilities)
    correct = (predictions == labels).astype(float)
    n_samples = len(labels)
    bin_idx = _bin_indices(confidences, n_bins)

    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        bin_accuracy = correct[mask].mean()
        bin_confidence = confidences[mask].mean()
        weight = mask.sum() / n_samples
        ece += weight * abs(bin_accuracy - bin_confidence)
    return float(ece)


def compute_mce(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Maximum Calibration Error (MCE).

    MCE = max over non-empty bins of |bin_accuracy - bin_confidence|.
    """
    _validate_inputs(probabilities, labels, n_bins)
    confidences, predictions = get_confidences_and_predictions(probabilities)
    correct = (predictions == labels).astype(float)
    bin_idx = _bin_indices(confidences, n_bins)

    mce = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        bin_accuracy = correct[mask].mean()
        bin_confidence = confidences[mask].mean()
        gap = abs(bin_accuracy - bin_confidence)
        if gap > mce:
            mce = gap
    return float(mce)


def compute_calibration_bins(
    probabilities: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> list[dict[str, float | int]]:
    """Return per-bin statistics suitable for drawing a reliability diagram.

    Each bin dict contains: bin_lower, bin_upper, count, accuracy, confidence, gap.
    Empty bins are included with count=0 and NaN values.
    """
    _validate_inputs(probabilities, labels, n_bins)
    confidences, predictions = get_confidences_and_predictions(probabilities)
    correct = (predictions == labels).astype(float)
    bin_idx = _bin_indices(confidences, n_bins)
    bin_width = 1.0 / n_bins

    result: list[dict[str, float | int]] = []
    for b in range(n_bins):
        lower = b * bin_width
        upper = lower + bin_width
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            result.append(
                {
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "count": 0,
                    "accuracy": math.nan,
                    "confidence": math.nan,
                    "gap": math.nan,
                }
            )
        else:
            bin_accuracy = float(correct[mask].mean())
            bin_confidence = float(confidences[mask].mean())
            result.append(
                {
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "count": count,
                    "accuracy": bin_accuracy,
                    "confidence": bin_confidence,
                    "gap": abs(bin_accuracy - bin_confidence),
                }
            )
    return result


def compute_calibration_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute ECE, MCE, average confidence, and accuracy from raw logits.

    Returns a flat dict with keys: ece, mce, avg_confidence, accuracy.
    """
    probabilities = softmax(logits)
    confidences, predictions = get_confidences_and_predictions(probabilities)
    ece = compute_ece(probabilities, labels, n_bins)
    mce = compute_mce(probabilities, labels, n_bins)
    avg_confidence = float(confidences.mean())
    accuracy = float((predictions == labels).mean())
    return {
        "ece": ece,
        "mce": mce,
        "avg_confidence": avg_confidence,
        "accuracy": accuracy,
    }
