"""OC2 adapter for open-complex-hw's fused projections and AscendC forward kernels."""

import torch
from torch.nn import functional as F

from .attention.forward import AttentionForward
from .attention.layout import AttentionLayout
from .attention.packing import ValueRangeError
from .attention.scaling import restore_output, scale_pair


class Pivotal:
    """One inference stream, one unpadded pivot axis, one output tile per rank."""

    def __init__(self, model):
        self.forward = AttentionForward()
        self.calls = 0
        self.rescaled = 0
        self.layout = None
        self.weights = {
            layer: torch.cat(
                [
                    proj.weight
                    for proj in (
                        layer.q_proj,
                        layer.k1_proj,
                        layer.v1_proj,
                        layer.k2_proj,
                        layer.v2_proj,
                    )
                ]
            ).detach()
            for layer in (block.attn for block in model.blocks)
        }

    def _run(self, tensors):
        assert self.layout is not None
        families = tuple((x,) for x in tensors)
        with torch.autocast("flagos", dtype=torch.bfloat16):
            self.forward.check(families, self.layout, self.mask, False)
            out, _, _ = self.forward.raw(families, self.mask, self.layout, False)
        i, k, _ = self.layout.lengths[0]
        return out.view(16, i, k, 64).permute(1, 2, 0, 3).flatten(-2)

    def __call__(self, layer, y, grid):
        if torch.is_grad_enabled() or y.dtype != torch.bfloat16:
            raise ValueError("AscendC inference requires no_grad and BF16 projections")
        b = grid.block
        if self.layout is None or self.layout.lengths != ((b, b, grid.n),):
            size = grid.mesh.size(0) if grid.mesh is not None else 1
            # gather() trims duplicate tokens on J. Native padding is masked by the kernel.
            self.layout = AttentionLayout(
                ((b, b, grid.n),),
                scales=(layer.scale,),
                normalization_extent=((grid.n + 127) // 128 * 128,),
                sp_size=size,
                sp_row=grid.rank // size,
                sp_col=grid.rank % size,
            )
            self.mask = torch.zeros(b * grid.n, dtype=torch.bool, device=y.device)
        projected = F.linear(y, self.weights[layer])
        # K and V for a given leg are adjacent. Gather once per axis and
        # restore the five independent contiguous buffers for the kernel.
        q, row, col = projected.split((1024, 2048, 2048), dim=-1)
        ki, vi = grid.gather(row, 1, 1).chunk(2, dim=-1)
        kj, vj = grid.gather(col, 0, 0).chunk(2, dim=-1)
        tensors = tuple(t.contiguous() for t in (q, ki, vi, kj, vj))
        del projected, q, row, col, ki, vi, kj, vj
        self.calls += 1
        try:
            return self._run(tensors)
        except ValueRangeError:
            vi, vj, factor = scale_pair(tensors[2], tensors[4])
            if factor is None:
                raise
        self.rescaled += 1
        return restore_output(self._run((tensors[0], tensors[1], vi, tensors[3], vj)), factor)
