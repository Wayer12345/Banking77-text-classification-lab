"""Device selection and human-readable naming for PyTorch."""

from __future__ import annotations

import torch


def select_device(device: str | None = None) -> torch.device:
    """Return a torch.device, auto-detecting the best available when *device* is None.

    Priority order for auto-detection: CUDA → MPS → CPU.
    """
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_name(device: torch.device | str | None = None) -> str:
    """Return a human-readable name for *device*.

    Uses select_device() when *device* is None or a string.
    Returns the CUDA device name for CUDA devices, "mps", "cpu",
    or str(device) for unrecognised types.
    """
    if isinstance(device, torch.device):
        resolved = device
    else:
        resolved = select_device(device)

    if resolved.type == "cuda":
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(resolved)
        return "cuda"
    if resolved.type == "mps":
        return "mps"
    if resolved.type == "cpu":
        return "cpu"
    return str(resolved)
