"""Torch-FL on Ascend 910C. CPU and CUDA imports don't load the plugin."""

import torch

from ._native import is_ascend_device


def register():
    """Register the private-use device before parsing flagos[:index]."""
    try:
        import torch_fl  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install Torch-FL for Ascend and source CANN set_env.sh.") from exc
    device = torch.accelerator.current_accelerator(check_available=True)
    if not is_ascend_device(device):
        raise RuntimeError(f"Expected Torch-FL on Ascend, found {device}.")
