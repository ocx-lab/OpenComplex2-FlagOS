"""Power-of-two value normalization for the attention kernel.

Both V families use the same per-head factor. Torch autograd carries input
division and output multiplication around the attention boundary.
"""

import torch

from .._native import all_true


def scale_pair(vi, vj, *, heads=16, dim=64):
    if any(t.shape[-1] != heads * dim for t in (vi, vj)):
        raise ValueError("value head/channel layout mismatch")
    with torch.no_grad():
        bounds = [
            t.detach().reshape(-1, heads, dim).float().abs().amax(dim=(0, 2)) for t in (vi, vj)
        ]
        maximum = torch.maximum(*bounds)
        if not bool(all_true(torch.isfinite(maximum))):
            raise ValueError("nonfinite V cannot be rescaled")
        exponent = torch.ceil(torch.log2((maximum / 16).clamp(min=1)))
        factor = torch.pow(2.0, exponent).to(vi.dtype)
        if not bool(all_true(torch.isfinite(factor))):
            raise ValueError("nonfinite power-of-two factor")
        if bool(all_true(factor == 1)):
            return vi, vj, None
    outputs = []
    for tensor in (vi, vj):
        value = (
            tensor.reshape(*tensor.shape[:-1], heads, dim)
            / factor.reshape(*((1,) * (tensor.ndim - 1)), heads, 1)
        ).reshape_as(tensor)
        with torch.no_grad():
            restored = (value.detach().reshape(-1, heads, dim) * factor[None, :, None]).reshape_as(
                tensor
            )
            matches = (
                all_true(restored == tensor.detach())
                if restored.device.type == "flagos"
                else torch.equal(restored, tensor.detach())
            )
            if not matches:
                raise ValueError("V power-of-two roundtrip is not exact; no native call")
        outputs.append(value)
    return (*outputs, factor)


def restore_output(output, factor, *, heads=16, dim=64):
    if factor is None:
        return output
    return (output.reshape(-1, heads, dim) * factor[None, :, None]).reshape_as(output)
