"""Torch-FL on Ascend 910C. CPU and CUDA imports don't load the plugin."""

from importlib import import_module

import torch

from ._native import is_ascend_device


def register():
    """Register the private-use device before parsing flagos[:index]."""
    try:
        import_module("torch_fl")
    except ImportError as exc:
        raise RuntimeError("Install Torch-FL for Ascend and source CANN set_env.sh.") from exc
    device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    if not is_ascend_device(device):
        raise RuntimeError(f"Expected Torch-FL on Ascend, found {device}.")
