"""Tests for transferlab.utils.device helpers.

Only CPU behaviour is tested to avoid requiring CUDA or MPS hardware.
"""

from __future__ import annotations

import torch

from transferlab.utils.device import get_device_name, select_device


# ---------------------------------------------------------------------------
# select_device
# ---------------------------------------------------------------------------


def test_select_device_explicit_cpu() -> None:
    device = select_device("cpu")
    assert device == torch.device("cpu")


def test_select_device_explicit_cuda_string() -> None:
    # Just check that it wraps the string without validation (no GPU required).
    device = select_device("cuda")
    assert device.type == "cuda"


def test_select_device_none_returns_torch_device() -> None:
    device = select_device(None)
    assert isinstance(device, torch.device)
    assert device.type in {"cuda", "mps", "cpu"}


def test_select_device_auto_cpu_when_no_accelerator(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    device = select_device(None)
    assert device == torch.device("cpu")


# ---------------------------------------------------------------------------
# get_device_name
# ---------------------------------------------------------------------------


def test_get_device_name_cpu() -> None:
    name = get_device_name("cpu")
    assert name == "cpu"


def test_get_device_name_torch_device_cpu() -> None:
    name = get_device_name(torch.device("cpu"))
    assert name == "cpu"


def test_get_device_name_none_returns_string(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    name = get_device_name(None)
    assert isinstance(name, str)
    assert name == "cpu"
