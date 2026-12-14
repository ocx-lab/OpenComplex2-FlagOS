"""Host metadata for independent packed pair tensors."""

import math
import struct
from dataclasses import dataclass

HEADS, HEAD_DIM = 16, 64
CHANNELS = HEADS * HEAD_DIM


def offsets(counts):
    result = [0]
    for count in counts:
        result.append(result[-1] + count)
    return tuple(result)


@dataclass(frozen=True)
class AttentionLayout:
    lengths: tuple[tuple[int, int, int], ...]
    heads: int = HEADS
    dim: int = HEAD_DIM
    scales: tuple[float, ...] = ()
    normalization_extent: tuple[int, ...] = ()
    sp_size: int = 1
    sp_row: int = 0
    sp_col: int = 0

    def __post_init__(self):
        if not self.lengths or self.heads <= 0 or self.dim <= 0:
            raise ValueError("A nonempty layout and positive head dimensions are required")
        lengths = tuple(tuple(shape) for shape in self.lengths)
        if any(
            len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape) for shape in lengths
        ):
            raise ValueError("Lengths must contain positive integer I, K, J triples")
        count = len(lengths)
        scales = self.scales or (0.0625,) * count
        extents = self.normalization_extent or tuple(max(1, j) for _, _, j in lengths)
        if len(scales) != count or any(not math.isfinite(s) for s in scales):
            raise ValueError("One finite score scale is required per sample")
        if len(extents) != count or any(
            type(n) is not int or n < max(1, j) or n >= 2**24
            for n, (_, _, j) in zip(extents, lengths, strict=True)
        ):
            raise ValueError("Normalization extents must bound J and fit FP32 exactly")
        if (
            self.sp_size < 1
            or not 0 <= self.sp_row < self.sp_size
            or not 0 <= self.sp_col < self.sp_size
        ):
            raise ValueError("Invalid SP grid coordinates")
        object.__setattr__(self, "lengths", lengths)
        object.__setattr__(
            self,
            "scales",
            tuple(struct.unpack("f", struct.pack("f", s))[0] for s in scales),
        )
        object.__setattr__(self, "normalization_extent", tuple(extents))

    @property
    def q_offsets(self):
        return offsets(i * k for i, k, _ in self.lengths)

    @property
    def ij_offsets(self):
        return offsets(i * j for i, _, j in self.lengths)

    @property
    def jk_offsets(self):
        return offsets(j * k for _, k, j in self.lengths)

    @property
    def tensor_numels(self):
        q, ij, jk = self.q_offsets[-1], self.ij_offsets[-1], self.jk_offsets[-1]
        return tuple(n * self.heads * self.dim for n in (q, ij, ij, jk, jk))


def sample_views(buffers, layout, sample):
    i, k, j = layout.lengths[sample]
    starts = (
        layout.q_offsets,
        layout.ij_offsets,
        layout.ij_offsets,
        layout.jk_offsets,
        layout.jk_offsets,
    )
    shapes = ((i, k), (i, j), (i, j), (j, k), (j, k))
    h, d = layout.heads, layout.dim
    return tuple(
        t[start[sample] * h * d : start[sample + 1] * h * d].view(h, *shape, d)
        for t, start, shape in zip(buffers, starts, shapes, strict=True)
    )
