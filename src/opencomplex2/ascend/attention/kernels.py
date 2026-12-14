"""Typed launchers for the supported short and long attention kernels."""

import ctypes

import torch

from .._native import current_acl_stream_handle, load_cann_dependencies, load_library, record_stream


class KernelBase:
    def __init__(self, name):
        load_cann_dependencies()
        self.lib = load_library(name)
        self.tiles = {}
        self.lib.pivotal_cube_cores.restype = ctypes.c_uint32
        self.blocks = int(self.lib.pivotal_cube_cores())
        self.lib.pivotal_bmm_tiling_bytes.restype = ctypes.c_uint64
        self.lib.pivotal_system_workspace_bytes.restype = ctypes.c_uint64
        self.lib.pivotal_dual_score_tiling.argtypes = [ctypes.c_void_p] + [ctypes.c_uint32] * 4
        self.lib.pivotal_dual_value_tiling.argtypes = [ctypes.c_void_p] + [ctypes.c_uint32] * 4
        if hasattr(self.lib, "pivotal_dual_score_tiling_tile"):
            self.lib.pivotal_dual_score_tiling_tile.argtypes = [ctypes.c_void_p] + [
                ctypes.c_uint32
            ] * 6
        self.lib.pivotal_softmax_tiling.argtypes = [ctypes.c_uint32] * 3 + [
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        self.lib.pivotal_softmax_tiling.restype = ctypes.c_uint32
        self.ws = torch.empty(
            self.lib.pivotal_system_workspace_bytes(),
            device=torch.accelerator.current_accelerator(),
            dtype=torch.uint8,
        )


class ShortKernel(KernelBase):
    def __init__(self):
        super().__init__("oc_pivotal_short")
        self.lib.launch_pivotal_stream_heads.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p]
            + [ctypes.c_void_p] * 16
            + [ctypes.c_uint32] * 11
            + [ctypes.c_float]
            + [ctypes.c_uint32] * 4
        )
        self.scratch = None
        self.scratch_stream = None

    def raw(
        self,
        ts,
        mask,
        scale,
        normalization_extent=None,
        logical_shape=None,
        outputs=None,
    ):
        q, ki, vi, kj, vj = ts
        b, h, i, k, d = q.shape
        j = ki.shape[3]
        iv, kv, jv = logical_shape or (i, k, j)
        assert b >= 1 and h == 16 and (d == 64) and (i % 32 == k % 32 == j % 128 == 0)
        assert 0 < iv <= i <= 256 and 0 < kv <= k <= 256 and (0 < jv <= j <= 1024)
        key = (i, k, j, q.dtype)
        if key not in self.tiles:
            size = self.lib.pivotal_bmm_tiling_bytes()
            dt = 0 if q.dtype == torch.float16 else 1
            score = ctypes.create_string_buffer(2 * size)
            value = ctypes.create_string_buffer(2 * size)
            assert (
                self.lib.pivotal_dual_score_tiling(score, i, k, j, dt) == 0
                and self.lib.pivotal_dual_value_tiling(value, k, j, dt, 8) == 0
            )
            raw = score.raw[size:] + score.raw[:size] + value.raw[size:] + value.raw[:size]
            soft = ctypes.create_string_buffer(256)
            nbytes = self.lib.pivotal_softmax_tiling(32, 128, 8 * 32 * 128 + 4096, soft, 256)
            assert nbytes
            self.tiles[key] = (
                torch.tensor(list(raw), device=q.device, dtype=torch.uint8),
                torch.tensor(list(soft.raw[:nbytes]), device=q.device, dtype=torch.uint8),
            )
        tiles, soft = self.tiles[key]
        heads = b * h
        rows = 1024
        grid = heads * (i // 32) * (k // 32)
        blocks = min(self.blocks, grid)
        stride = 6 * rows * 128 + 4 * rows * 64 + 64 * rows
        stream = current_acl_stream_handle(q.device)
        if self.scratch is None:
            self.scratch = torch.zeros(2 * self.blocks * stride, device=q.device, dtype=torch.uint8)
            self.scratch_stream = stream
        if self.scratch_stream != stream:
            raise ValueError("Attention workspace belongs to its construction stream")
        acc = torch.empty((heads, i, k, 64), device=q.device, dtype=torch.float32)
        state = torch.empty((2, heads, i, k), device=q.device, dtype=torch.float32)
        out, maximum, sums = (
            (outputs[2], outputs[0], outputs[1])
            if outputs is not None
            else (
                torch.empty_like(q),
                torch.empty((b, h, i, k), device=q.device, dtype=torch.float32),
                torch.empty((b, h, i, k), device=q.device, dtype=torch.float32),
            )
        )
        args = (
            q,
            q,
            ki,
            kj,
            vi,
            vj,
            mask,
            out,
            acc,
            state,
            self.scratch,
            self.ws,
            tiles,
            soft,
            maximum,
            sums,
        )
        self.lib.launch_pivotal_stream_heads(
            blocks,
            stream,
            *[t.data_ptr() for t in args],
            i,
            k,
            j,
            64,
            32,
            32,
            128,
            0 if q.dtype == torch.float16 else 1,
            8,
            heads,
            h,
            float(scale),
            int(j if normalization_extent is None else normalization_extent),
            iv,
            kv,
            jv,
        )
        record_stream(args)
        return (maximum, sums, out)


class LongKernel(KernelBase):
    def __init__(self, *, split=False):
        super().__init__("oc_pivotal_long_split" if split else "oc_pivotal_long")
        self.lib.launch_pivotal_stream.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p]
            + [ctypes.c_void_p] * 16
            + [ctypes.c_uint32] * 9
            + [ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32]
        )

    def run_prepared(self, prepared, mask, i, k, j, scale, normalization_extent, save_stats):
        if len(prepared) != 6 or i % 32 or k % 32 or j % 256:
            raise ValueError("Aligned six-layout long attention inputs required")
        q = prepared[0][None]
        g = q.shape[1]
        if g not in (1, 2, 4) or q.shape != (1, g, i, k, 64):
            raise ValueError("Invalid long attention head group")
        return self._run(prepared, mask, i, k, j, scale, normalization_extent, save_stats)

    def _run(self, prepared, mask, i, k, j, scale, normalization_extent, save_stats):
        q = prepared[0][None]
        b, h, _, _, d = q.shape
        ti, tk, tj, nb = 32, 32, 256, 8
        key = (i, k, j, d, ti, tk, tj, q.dtype, nb)
        if key not in self.tiles:
            arrays = []
            size = self.lib.pivotal_bmm_tiling_bytes()
            dt = 0 if q.dtype == torch.float16 else 1
            buf = ctypes.create_string_buffer(2 * size)
            ret = self.lib.pivotal_dual_score_tiling_tile(buf, i, k, j, dt, nb, tj)
            assert ret == 0
            arrays.extend((buf.raw[size:], buf.raw[:size]))
            buf = ctypes.create_string_buffer(2 * size)
            ret = self.lib.pivotal_dual_value_tiling(buf, k, j, dt, nb)
            assert ret == 0
            arrays.extend((buf.raw[size:], buf.raw[:size]))
            soft_rows = 16
            soft = ctypes.create_string_buffer(256)
            nbytes = self.lib.pivotal_softmax_tiling(
                soft_rows, tj, 8 * soft_rows * tj + 4096, soft, 256
            )
            assert nbytes
            self.tiles[key] = (
                torch.tensor(list(b"".join(arrays)), device=q.device, dtype=torch.uint8),
                torch.tensor(list(soft.raw[:nbytes]), device=q.device, dtype=torch.uint8),
            )
        tiles, soft = self.tiles[key]
        nblocks = min(self.blocks, i // ti * (k // tk))
        rows = ti * tk
        private_stride = 6 * rows * tj + 4 * rows * d + 64 * rows
        scratch = torch.empty(2 * nblocks * private_stride, device=q.device, dtype=torch.uint8)
        acc = torch.empty((i, k, d), device=q.device, dtype=torch.float32)
        state = torch.empty((2, i, k), device=q.device, dtype=torch.float32)
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        maximum = (
            torch.empty((b, h, i, k), device=q.device, dtype=torch.float32)
            if save_stats
            else torch.empty((b, h, 1), device=q.device)
        )
        sums = torch.empty_like(maximum)
        for bi in range(b):
            local_mask = mask.view(i, j)
            for hi in range(h):
                q1, qt, kib, kjt, vib, vjt = (x[hi] for x in prepared)
                args = (
                    q1,
                    qt,
                    kib,
                    kjt,
                    vib,
                    vjt,
                    local_mask,
                    out[bi, hi],
                    acc,
                    state,
                    scratch,
                    self.ws,
                    tiles,
                    soft,
                    maximum[bi, hi],
                    sums[bi, hi],
                )
                self.lib.launch_pivotal_stream(
                    nblocks,
                    current_acl_stream_handle(q.device),
                    *[x.data_ptr() for x in args],
                    i,
                    k,
                    j,
                    d,
                    ti,
                    tk,
                    tj,
                    0 if q.dtype == torch.float16 else 1,
                    nb,
                    float(scale),
                    int(normalization_extent),
                    int(save_stats),
                )
                record_stream(args)
                del args, q1, qt, kib, kjt, vib, vjt
        return (maximum, sums, out)
