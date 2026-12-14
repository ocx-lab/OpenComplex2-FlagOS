"""Packed short-batch and bounded head-group long attention dispatch."""

import torch
import torch.nn.functional as F

from .._native import copy_device_view, current_acl_stream_handle, is_ascend_device
from .kernels import LongKernel, ShortKernel
from .layout import CHANNELS, HEAD_DIM, HEADS, AttentionLayout, sample_views
from .packing import (
    DomainGuard,
    GuardPack,
    NaturalNZPrepare,
    NaturalPaddedNZ,
    SamplePadder,
    ValueRangeError,
)


def use_split_accumulator(layout):
    # The split C0 pipeline avoids accumulator stalls for this Ascend 910C tile grid.
    return layout.sp_size == 4 and layout.lengths == ((376, 376, 1504),)


class AttentionForward:
    def __init__(self):
        if not is_ascend_device(torch.accelerator.current_accelerator()):
            raise ValueError("Packed attention requires an Ascend accelerator")
        self.short = ShortKernel()
        self.padder = SamplePadder()
        self.pack = GuardPack()
        self.guard = DomainGuard()
        self.device = torch.accelerator.current_device_index()
        self.stream = current_acl_stream_handle()
        self.long = {}
        self.nz = None
        self.nz_padded = None
        self.pending = None

    def check(self, families, layout, mask, save_stats):
        self.pending = None
        if not isinstance(layout, AttentionLayout) or (layout.heads, layout.dim) != (
            HEADS,
            HEAD_DIM,
        ):
            raise ValueError("Attention requires 16 heads of dimension 64")
        if any(i > 1024 or k > 1024 or j > 4096 for i, k, j in layout.lengths):
            raise ValueError("Supported local I/K <= 1024 and stored J <= 4096")
        if len(families) != 5 or any(len(f) != len(layout.lengths) for f in families):
            raise ValueError("Five aligned per-sample tensor families are required")
        device = families[0][0].device
        if (
            not is_ascend_device(device)
            or device.index != self.device
            or torch.accelerator.current_device_index() != self.device
            or current_acl_stream_handle(device) != self.stream
        ):
            raise ValueError("Construct and use attention on one current NPU device and stream")
        if (
            not torch.is_autocast_enabled(device.type)
            or torch.get_autocast_dtype(device.type) != torch.bfloat16
        ):
            raise ValueError("Packed model attention requires BF16 autocast")
        for family, axes in zip(families, (0, 1, 1, 2, 2), strict=True):
            for tensor, (i, k, j) in zip(family, layout.lengths, strict=True):
                shape = ((i, k), (i, j), (j, k))[axes]
                if (
                    tensor.shape != (*shape, CHANNELS)
                    or tensor.device != device
                    or tensor.dtype != torch.bfloat16
                    or not tensor.is_contiguous()
                ):
                    raise ValueError("Attention input shape, device, dtype or stride mismatch")
        if (
            mask.shape != (layout.ij_offsets[-1],)
            or mask.device != device
            or mask.dtype != torch.bool
            or not mask.is_contiguous()
        ):
            raise ValueError("A contiguous packed invalid-IJ mask is required")
        all_short = all(max(i, k) <= 256 and j <= 1024 for i, k, j in layout.lengths)
        self.group = 4
        if all_short:
            packed, flags = self.pack(families)
            if flags.cpu().max().item() != 0:
                del packed
                raise ValueRangeError("Attention requires finite inputs and value magnitudes <= 16")
            self.pending = layout, packed
        else:
            for sample in range(len(layout.lengths)):
                self.guard(tuple(t[sample].reshape(-1) for t in families))

    def _short_batch(self, inputs, mask, layout, save_stats):
        b, h, d = len(layout.lengths), HEADS, HEAD_DIM
        i, k, j = layout.lengths[0]
        uniform = (
            0 < i <= 256
            and 0 < k <= 256
            and 0 < j <= 1024
            and i % 32 == k % 32 == j % 128 == 0
            and all(shape == (i, k, j) for shape in layout.lengths)
            and len(set(layout.scales)) == len(set(layout.normalization_extent)) == 1
        )
        if uniform:
            tensors = tuple(
                t.view(b, h, *axes, d)
                for t, axes in zip(inputs, ((i, k), (i, j), (i, j), (j, k), (j, k)), strict=True)
            )
            y = torch.empty_like(inputs[0])
            maximum = torch.empty(b * h * i * k, device=y.device, dtype=torch.float32)
            denominator = torch.empty_like(maximum)
            self.short.raw(
                tensors,
                mask.view(b, 1, i, 1, j),
                layout.scales[0],
                layout.normalization_extent[0],
                (i, k, j),
                outputs=(
                    maximum.view(b, h, i, k),
                    denominator.view(b, h, i, k),
                    y.view(b, h, i, k, d),
                ),
            )
            return (
                y,
                maximum if save_stats else None,
                denominator if save_stats else None,
            )
        y, maximum, denominator = self._outputs(inputs[0], layout, save_stats)
        for sample, (i, k, j) in enumerate(layout.lengths):
            if not i * k:
                continue
            if not j:
                self._empty_sample(y, maximum, denominator, layout, sample)
                continue
            tensors = sample_views(inputs, layout, sample)
            local_mask = mask[layout.ij_offsets[sample] : layout.ij_offsets[sample + 1]]
            padded, padded_mask = self.padder(tensors, local_mask, i, k, j)
            m, denom, result = self.short.raw(
                padded,
                padded_mask,
                layout.scales[sample],
                layout.normalization_extent[sample],
                (i, k, j),
            )
            self._copy_sample(y, maximum, denominator, result[0], m[0], denom[0], layout, sample)
            del padded, padded_mask, result, m, denom
        return y, maximum, denominator

    @staticmethod
    def _outputs(q, layout, save_stats):
        y = torch.empty(layout.tensor_numels[0], device=q.device, dtype=q.dtype)
        maximum = (
            torch.empty(layout.q_offsets[-1] * 16, device=q.device, dtype=torch.float32)
            if save_stats
            else None
        )
        return y, maximum, torch.empty_like(maximum) if save_stats else None

    @staticmethod
    def _empty_sample(y, maximum, denominator, layout, sample):
        start, end = layout.q_offsets[sample : sample + 2]
        y[start * 1024 : end * 1024].zero_()
        if maximum is not None:
            maximum[start * 16 : end * 16].fill_(-torch.finfo(torch.float32).max)
            denominator[start * 16 : end * 16].fill_(layout.normalization_extent[sample])

    @staticmethod
    def _copy_sample(y, maximum, denominator, result, m, denom, layout, sample):
        i, k, _ = layout.lengths[sample]
        start, end = layout.q_offsets[sample : sample + 2]
        copy_device_view(y[start * 1024 : end * 1024].view(16, i, k, 64), result[:, :i, :k])
        if maximum is not None:
            copy_device_view(maximum[start * 16 : end * 16].view(16, i, k), m[:, :i, :k])
            copy_device_view(denominator[start * 16 : end * 16].view(16, i, k), denom[:, :i, :k])

    def raw(self, families, mask, layout, save_stats):
        pending, self.pending = self.pending, None
        if pending is not None:
            if pending[0] is not layout:
                raise RuntimeError("Attention layout changed after input validation")
            return self._short_batch(pending[1], mask, layout, save_stats)
        y, maximum, denominator = self._outputs(families[0][0], layout, save_stats)
        for sample, (i, k, j) in enumerate(layout.lengths):
            if not i * k:
                continue
            if not j:
                self._empty_sample(y, maximum, denominator, layout, sample)
                continue
            tensors = tuple(family[sample] for family in families)
            local_mask = mask[layout.ij_offsets[sample] : layout.ij_offsets[sample + 1]]
            if max(i, k) <= 256 and j <= 1024:
                heads = tuple(
                    t.view(*t.shape[:2], 16, 64).permute(2, 0, 1, 3).contiguous() for t in tensors
                )
                padded, padded_mask = self.padder(heads, local_mask, i, k, j)
                m, denom, result = self.short.raw(
                    padded,
                    padded_mask,
                    layout.scales[sample],
                    layout.normalization_extent[sample],
                    (i, k, j),
                )
                self._copy_sample(
                    y, maximum, denominator, result[0], m[0], denom[0], layout, sample
                )
                del heads, padded, padded_mask, result, m, denom
                continue
            split = use_split_accumulator(layout)
            if split not in self.long:
                self.long[split] = LongKernel(split=split)
            if self.nz is None:
                self.nz, self.nz_padded = NaturalNZPrepare(), NaturalPaddedNZ()
            ip, kp, jp = (
                (i + 31) // 32 * 32,
                (k + 31) // 32 * 32,
                (j + 255) // 256 * 256,
            )
            padded_mask = (
                F.pad(local_mask.view(i, j), (0, jp - j, 0, ip - i), value=True)
                if (ip, jp) != (i, j)
                else local_mask.view(i, j)
            )
            start, end = layout.q_offsets[sample : sample + 2]
            destination = y[start * 1024 : end * 1024].view(16, i, k, 64)
            for head in range(0, 16, self.group):
                group = min(self.group, 16 - head)
                packed = (
                    self.nz(tensors, head)
                    if group == 4 and (ip, kp, jp) == (i, k, j)
                    else self.nz_padded(tensors, head, group)
                )
                m, denom, result = self.long[split].run_prepared(
                    packed,
                    padded_mask,
                    ip,
                    kp,
                    jp,
                    layout.scales[sample],
                    layout.normalization_extent[sample],
                    save_stats,
                )
                copy_device_view(destination[head : head + group], result[0, :, :i, :k])
                if save_stats:
                    maximum[start * 16 : end * 16].view(16, i, k)[head : head + group].copy_(
                        m[0, :, :i, :k]
                    )
                    denominator[start * 16 : end * 16].view(16, i, k)[head : head + group].copy_(
                        denom[0, :, :i, :k]
                    )
                del packed, m, denom, result
        return y, maximum, denominator
