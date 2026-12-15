"""Native local geometry objective and first derivatives."""

import ctypes

import torch
import torch.nn.functional as F

from ._native import current_acl_stream_handle, is_ascend_device, load_library, record_stream


class UnsupportedGeometryShape(ValueError):
    pass


class GeometryKernel:
    def __init__(
        self,
        col_mask,
        row_mask,
        target_normalized,
        target_scale,
        weight,
        *,
        eps=1e-4,
        power=2.0,
        single_row=False,
        repel_threshold=None,
        repel=0.0,
        repel_distance=3.0,
        tile=128,
    ):
        if col_mask.ndim != 2 or row_mask.ndim != 2 or target_normalized.ndim != 4:
            raise ValueError("Expected column/row masks and an IJM4 target")
        self.j, self.a = col_mask.shape
        self.i, row_copies = row_mask.shape
        self.m = target_normalized.shape[2]
        if min(self.i, self.j, self.a, self.m) <= 0 or row_copies != self.a:
            raise ValueError("Geometry requires positive axes and matching copy dimensions")
        if (
            target_normalized.shape != (self.i, self.j, self.m, 4)
            or weight.shape != target_normalized.shape
            or target_scale.shape != (self.i, self.j, self.m, 1)
        ):
            raise ValueError("Geometry target, scale or weight shape mismatch")
        self.device = col_mask.device
        if not is_ascend_device(self.device):
            raise ValueError("GeometryKernel requires NPU inputs")
        tensors = (col_mask, row_mask, target_normalized, target_scale, weight)
        if any(x.dtype != torch.float32 for x in tensors):
            raise TypeError("GeometryKernel requires FP32 tensors")
        if any(x.device != self.device for x in tensors):
            raise ValueError("Geometry tensors must share one NPU device")
        if repel_threshold is not None:
            if repel_threshold.shape != (self.i, self.j, self.m):
                raise ValueError("Repulsion threshold must have shape IJM")
            if repel_threshold.dtype != torch.float32:
                raise TypeError("Repulsion threshold must be FP32")
            if repel_threshold.device != self.device:
                raise ValueError("Repulsion threshold must share the geometry device")
        self.single = single_row
        self.b = 1 if single_row else row_copies
        if single_row:
            row_mask = row_mask.sum(-1, keepdim=True)
        self.lib = load_library("oc_geometry")
        self.lib.oc_ub_bytes.restype = ctypes.c_uint64
        self.lib.oc_vector_cores.restype = ctypes.c_uint32
        self.blocks = self.lib.oc_vector_cores()
        tile = self.select_tile(self.a, self.b, self.lib.oc_ub_bytes(), tile)
        self.tile = tile
        self.length = ((self.j * self.m + tile - 1) // tile) * tile
        self.nt = self.length // tile
        self.eps = float(eps)
        self.power = float(power)
        self.repel = float(repel)
        self.rd = float(repel_distance)
        self.calls = {"value": 0, "gradient": 0}

        def packed(x):
            return F.pad(x, (0, self.length - x.shape[-1])).contiguous()

        self.cm = packed(col_mask.T[:, :, None].expand(-1, -1, self.m).reshape(self.a, -1))
        self.rm = row_mask.contiguous()
        self.y = packed(target_normalized.permute(0, 3, 1, 2).flatten(2))
        self.s = F.pad(
            target_scale[..., 0].flatten(1),
            (0, self.length - self.j * self.m),
            value=1.0,
        ).contiguous()
        self.w = packed(weight.permute(0, 3, 1, 2).flatten(2))
        if self.repel == 0.0:
            self.r = torch.empty(
                1, device=self.device, dtype=torch.float32
            )  # kernel never reads this pointer
        else:
            threshold = (
                torch.full(
                    (self.i, self.j, self.m),
                    -float("inf"),
                    device=self.device,
                    dtype=torch.float32,
                )
                if repel_threshold is None
                else repel_threshold
            )
            self.r = F.pad(
                threshold.flatten(1),
                (0, self.length - self.j * self.m),
                value=-float("inf"),
            ).contiguous()
        self.fn = self.lib.launch_geometry
        self.fn.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p]
            + [ctypes.c_void_p] * 12
            + [ctypes.c_uint32] * 5
            + [ctypes.c_float] * 4
            + [ctypes.c_bool]
        )
        self.fn.restype = None

    @staticmethod
    def select_tile(copies, row_copies, ub_bytes, tile=128):
        """Validate the native UB contract before allocating or optimizing."""
        if min(copies, row_copies) < 1 or tile < 128 or tile % 64:
            raise ValueError("Positive copy counts and a tile multiple of 64 >= 128 are required")
        tile = min(tile, 1024)
        while (5 * copies * row_copies + 39) * tile * 4 > ub_bytes and tile > 128:
            tile = max(128, (tile // 2 // 64) * 64)
        if (
            not 128 <= tile <= 1024
            or tile % 64 != 0
            or tile < row_copies * 12
            or (5 * copies * row_copies + 39) * tile * 4 > ub_bytes
        ):
            raise UnsupportedGeometryShape(
                f"Native geometry UB limit: copies={copies}, row_copies={row_copies}, UB={ub_bytes} bytes"
            )
        return tile

    @classmethod
    def check_capacity(cls, copies, row_copies, tile=128):
        lib = load_library("oc_geometry")
        lib.oc_ub_bytes.restype = ctypes.c_uint64
        return cls.select_tile(copies, row_copies, lib.oc_ub_bytes(), tile)

    def __call__(self, coords, transform, *, grad=False):
        if coords.shape != (self.j, self.a, self.m, 3) or transform.shape != (
            self.i,
            self.a,
            3,
            4,
        ):
            raise ValueError("Geometry coordinate or transform shape mismatch")
        if coords.dtype != torch.float32 or transform.dtype != torch.float32:
            raise TypeError("Geometry coordinates and transforms must be FP32")
        if coords.device != self.device or transform.device != self.device:
            raise ValueError("Geometry inputs must share the construction device")
        self.calls["gradient" if grad else "value"] += 1
        c = F.pad(
            coords.permute(1, 3, 0, 2).flatten(2), (0, self.length - self.j * self.m)
        ).contiguous()
        t = transform[:, :1].contiguous() if self.single else transform.contiguous()
        pred = torch.empty((self.i, 4, self.length), device=self.device, dtype=torch.float32)
        loss = torch.empty((self.i * self.nt, 2), device=self.device, dtype=torch.float32)
        dc = (
            torch.empty(
                (self.i, self.a, 3, self.length),
                device=self.device,
                dtype=torch.float32,
            )
            if grad
            else torch.empty(1, device=self.device, dtype=torch.float32)
        )
        dt = (
            torch.empty((self.i, self.nt, self.b, 3, 4), device=self.device, dtype=torch.float32)
            if grad
            else torch.empty(1, device=self.device, dtype=torch.float32)
        )
        args = [
            c,
            t,
            self.cm,
            self.rm,
            self.y,
            self.s,
            self.w,
            self.r,
            pred,
            loss,
            dc,
            dt,
        ]
        self._launch(args, grad)
        # Associate these allocations with the stream used by the raw launch.
        record_stream(args)
        value = loss[:, 0].sum()
        bad = loss[:, 1].sum() > 0
        value = torch.where(bad, torch.full_like(value, float("inf")), value)
        pred = (
            pred[:, :, : self.j * self.m]
            .reshape(self.i, 4, self.j, self.m)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        if not grad:
            return value, pred, bad
        dc = (
            dc.sum(0)[:, :, : self.j * self.m]
            .reshape(self.a, 3, self.j, self.m)
            .permute(2, 0, 3, 1)
            .contiguous()
        )
        dt = dt.sum(1)
        if self.single and self.a > 1:
            dt = torch.cat(
                (
                    dt,
                    torch.zeros(
                        (self.i, self.a - 1, 3, 4),
                        device=self.device,
                        dtype=torch.float32,
                    ),
                ),
                1,
            )
        return value, pred, bad, dc, dt

    def _launch(self, args, grad):
        self.fn(
            self.blocks,
            current_acl_stream_handle(self.device),
            *[x.data_ptr() for x in args],
            self.i,
            self.a,
            self.b,
            self.length,
            self.tile,
            self.eps,
            self.power,
            self.repel,
            self.rd,
            grad,
        )

    def stats(self):
        return dict(self.calls)

    def value(self, c, t):
        return self(c, t, grad=False)

    def value_and_grad(self, c, t):
        return self(c, t, grad=True)

    def autograd_result(self, c, t):
        return _FusedLoss.apply(c, t, self)


class _FusedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, t, owner):
        value, pred, bad, dc, dt = owner.value_and_grad(c, t)
        ctx.save_for_backward(dc, dt)
        ctx.mark_non_differentiable(pred, bad)
        return value, pred, bad

    @staticmethod
    def backward(ctx, *grad_outputs):
        if torch.is_grad_enabled():
            raise RuntimeError("First derivatives only")
        g = grad_outputs[0]
        dc, dt = ctx.saved_tensors
        return dc * g, dt * g, None
