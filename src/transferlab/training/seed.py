"""Reproducibility seed utilities for training runs."""

import os
import random

import numpy as np
import torch
from transformers import set_seed as hf_set_seed


def set_seed(
    seed: int,
    deterministic: bool = True,
    warn_only: bool = True,
) -> None:
    """Fix random seeds across all relevant libraries to improve reproducibility.

    Sets seeds for Python's random, NumPy, PyTorch (CPU and CUDA), and
    Hugging Face Transformers. When ``deterministic=True``, also enables
    cuDNN deterministic mode and attempts to enable PyTorch's deterministic
    algorithm enforcement.

    Note: This improves reproducibility but does not guarantee bit-for-bit
    identical results across different hardware, CUDA versions, or PyTorch
    builds, because some operations have inherently non-deterministic
    implementations on certain devices.

    Args:
        seed: Integer seed value.
        deterministic: If True, configure cuDNN and PyTorch for deterministic
            behaviour at the cost of potential performance reduction.
        warn_only: Passed to ``torch.use_deterministic_algorithms``. When
            True, non-deterministic operations emit a warning instead of
            raising an error. Ignored when ``deterministic=False``.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    hf_set_seed(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=warn_only)
            except TypeError:
                # Older PyTorch versions do not accept warn_only.
                try:
                    torch.use_deterministic_algorithms(True)
                except RuntimeError as exc:
                    if not warn_only:
                        raise RuntimeError(
                            f"Could not enable deterministic algorithms: {exc}"
                        ) from exc
            except RuntimeError as exc:
                if not warn_only:
                    raise RuntimeError(f"Could not enable deterministic algorithms: {exc}") from exc
