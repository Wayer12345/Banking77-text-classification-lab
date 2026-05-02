"""Post-hoc calibration via temperature scaling.

Fits a single scalar temperature T on validation logits so that
CrossEntropyLoss(logits / T, labels) is minimised. No model weights
are touched; only the output logits are rescaled.

Typical usage
-------------
temperature = fit_temperature(val_logits, val_labels)
calibrated_logits = apply_temperature(test_logits, temperature)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from transferlab.calibration.ece import compute_calibration_metrics


def apply_temperature(
    logits: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Return a copy of logits scaled by 1 / temperature.

    Args:
        logits: 2-D array of shape (n_samples, n_classes).
        temperature: Positive scalar divisor.

    Returns:
        New array of the same shape with values logits / temperature.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got shape {logits.shape}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return logits / temperature


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    initial_temperature: float = 1.0,
    max_iter: int = 50,
) -> float:
    """Learn the optimal temperature scalar that minimises cross-entropy on validation data.

    Optimises log(T) with LBFGS so that T stays strictly positive throughout.

    Args:
        logits: Validation logits, shape (n_samples, n_classes).
        labels: Integer class labels, shape (n_samples,).
        initial_temperature: Starting value for T (must be > 0).
        max_iter: Maximum number of LBFGS iterations.

    Returns:
        Learned temperature as a Python float.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got shape {logits.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("logits contain NaN or infinity.")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {labels.shape}")
    if len(labels) == 0:
        raise ValueError("Validation set is empty.")
    if len(labels) != logits.shape[0]:
        raise ValueError(
            f"labels length {len(labels)} does not match logits rows {logits.shape[0]}"
        )
    if initial_temperature <= 0:
        raise ValueError(f"initial_temperature must be > 0, got {initial_temperature}")
    if max_iter <= 0:
        raise ValueError(f"max_iter must be > 0, got {max_iter}")

    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()

    # Parameterise as log(T) so exp(log_T) is always positive.
    log_temperature = torch.tensor(
        [float(np.log(initial_temperature))],
        dtype=torch.float32,
        requires_grad=True,
    )

    optimizer = torch.optim.LBFGS([log_temperature], max_iter=max_iter, lr=1.0)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_temperature)
        scaled_logits = logits_t / temperature
        loss = F.cross_entropy(scaled_logits, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        return float(torch.exp(log_temperature).item())


def calibrate_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> dict[str, object]:
    """Fit temperature scaling and report calibration metrics before and after.

    Args:
        logits: Raw model logits, shape (n_samples, n_classes).
        labels: Integer class labels, shape (n_samples,).
        n_bins: Number of confidence bins for ECE / MCE computation.

    Returns:
        Dict with keys:
            "temperature": learned scalar (float),
            "before": calibration metrics on the original logits,
            "after":  calibration metrics on the temperature-scaled logits.
    """
    metrics_before = compute_calibration_metrics(logits, labels, n_bins)
    temperature = fit_temperature(logits, labels)
    calibrated = apply_temperature(logits, temperature)
    metrics_after = compute_calibration_metrics(calibrated, labels, n_bins)

    return {
        "temperature": temperature,
        "before": metrics_before,
        "after": metrics_after,
    }
