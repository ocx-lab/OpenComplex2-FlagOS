"""Layout packing and fresh input-domain checks on the current NPU stream."""

import ctypes

import torch

from .._native import current_acl_stream_handle, is_ascend_device, load_library


class ValueRangeError(ValueError):
    pass


class DomainGuard:
    def __init__(self):
        self.lib = load_library("oc_pivotal_guard")
        self.lib.pad_vector_cores.restype = ctypes.c_uint32
        self.cores = self.lib.pad_vector_cores()
        self.lib.pad_ub_bytes.restype = ctypes.c_uint64
        if self.lib.pad_ub_bytes() < 165408:
            raise ValueError("8192-element guard requires165408B SDK UB")
        self.lib.launch_domain_guard.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 2 + [ctypes.c_uint32]
        )
        self.key = None
        self.meta = None

    def __call__(self, tensors):
        if not tensors:
            return
        device = tensors[0].device
        if any(
            t.device != device
            or not t.is_contiguous()
            or t.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            for t in tensors
        ):
            raise ValueError("domain scan layout/dtype mismatch")
        descriptor = tuple(
            (
                t.data_ptr(),
                t.numel(),
                0 if t.dtype == torch.bfloat16 else 1 if t.dtype == torch.float16 else 2,
                int(i in (2, 4)),
            )
            for i, t in enumerate(tensors)
        )
        key = (device.index, descriptor)
        if self.meta is None or key != self.key:
            self.meta = torch.tensor(descriptor, device=device, dtype=torch.int64)
            self.key = key
        out = torch.empty((self.cores, 8), device=device, dtype=torch.float32)
        self.lib.launch_domain_guard(
            self.cores,
            current_acl_stream_handle(device),
            self.meta.data_ptr(),
            out.data_ptr(),
            len(tensors),
        )
        if out.cpu().max().item() != 0:
            raise ValueRangeError("Attention requires finite inputs and value magnitudes <= 16")


class GuardPack:
    def __init__(self):
        self.lib = load_library("oc_pivotal_pack")
        self.lib.pack_vector_cores.restype = ctypes.c_uint32
        self.cores = self.lib.pack_vector_cores()
        self.lib.pack_ub_bytes.restype = ctypes.c_uint64
        if not self.cores or self.lib.pack_ub_bytes() < 133152:
            raise RuntimeError("insufficient SDK AIV/UB")
        self.lib.launch_varlen_pack_guard.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        self.descriptor_key = None
        self.descriptor = None
        self.descriptor_builds = 0

    def raw(self, families):
        if len(families) != 5 or not families[0]:
            raise ValueError("five nonempty equal-count families plus X/four parameters required")
        B = len(families[0])
        ts = tuple(t for family in families for t in family)
        first = ts[0]
        device = first.device
        if not is_ascend_device(device) or device.index != torch.accelerator.current_device_index():
            raise ValueError("current NPU required")
        if any(len(family) != B for family in families) or any(
            t.ndim != 3
            or t.shape[-1] != 1024
            or t.device != device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            for t in ts
        ):
            raise ValueError("same-device contiguous natural BF16 per-sample triples required")
        outputs = tuple(
            torch.empty(sum(t.numel() for t in family), device=device, dtype=torch.bfloat16)
            for family in families
        )
        flag = torch.empty((self.cores, 8), device=device, dtype=torch.float32)
        records = []
        for f, (family, dest) in enumerate(zip(families, outputs, strict=True)):
            off = 0
            for t in family:
                records.append(
                    (
                        t.data_ptr(),
                        dest.data_ptr() + off * 2,
                        t.numel() // 1024,
                        0,
                        int(f in (2, 4)),
                        0,
                        0,
                        0,
                    )
                )
                off += t.numel()
        stream = current_acl_stream_handle(device)
        key = (device, stream, tuple(records))
        if self.descriptor is None or key != self.descriptor_key:
            self.descriptor = torch.tensor(records, dtype=torch.int64, device=device)
            self.descriptor_key = key
            self.descriptor_builds += 1
        self.lib.launch_varlen_pack_guard(
            self.cores,
            stream,
            self.descriptor.data_ptr(),
            flag.data_ptr(),
            len(records),
        )
        return outputs, flag

    def __call__(self, families):
        return self.raw(families)


class SamplePadder:
    def __init__(self, j_align=128):
        self.j_align = j_align
        self.lib = load_library("oc_pivotal_pad")
        self.lib.pad_vector_cores.restype = ctypes.c_uint32
        self.lib.pad_ub_bytes.restype = ctypes.c_uint64
        self.cores = self.lib.pad_vector_cores()
        self.ub_bytes = self.lib.pad_ub_bytes()
        self.tile_bytes = min(32768, self.ub_bytes // 2) // 32 * 32
        assert self.cores and self.tile_bytes >= 32768
        self.lib.launch_pivotal_pad_sample.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 13 + [ctypes.c_uint32]
        )
        self.cache = {}
        self.calls = 0

    def __call__(self, ts, mask, i, k, j):
        q = ts[0]
        h, d = q.shape[0], q.shape[-1]
        ip = (i + 31) // 32 * 32
        kp = (k + 31) // 32 * 32
        jp = (j + self.j_align - 1) // self.j_align * self.j_align
        if (ip, kp, jp) == (i, k, j):
            return tuple(t[None] for t in ts), mask.view(1, 1, i, 1, j)
        target_shapes = (
            (h, ip, kp, d),
            (h, ip, jp, d),
            (h, ip, jp, d),
            (h, jp, kp, d),
            (h, jp, kp, d),
        )
        outs = tuple(torch.empty(shape, device=q.device, dtype=q.dtype) for shape in target_shapes)
        omask = torch.empty((ip, jp), device=q.device, dtype=torch.bool)
        key = (h, d, i, k, j, q.device.index)
        if key not in self.cache:
            entries = []
            tasks = 0
            for heads, a, b, ap, bp, element_size in (
                (h, i, k * d, ip, kp * d, 2),
                (h, i, j * d, ip, jp * d, 2),
                (h, i, j * d, ip, jp * d, 2),
                (h, j, k * d, jp, kp * d, 2),
                (h, j, k * d, jp, kp * d, 2),
                (1, i, j, ip, jp, 1),
            ):
                units = self.tile_bytes // element_size
                step = max(1, units // bp)
                nr = (ap + step - 1) // step
                nc = (bp + units - 1) // units
                entries.append((heads, a, b, ap, bp, step, nr, nc))
                tasks = max(tasks, heads * nr * nc)
            self.cache[key] = (
                torch.tensor(entries, device=q.device, dtype=torch.int64),
                min(self.cores, tasks),
            )
        meta, blocks = self.cache[key]
        self.lib.launch_pivotal_pad_sample(
            blocks,
            current_acl_stream_handle(q.device),
            *[t.data_ptr() for t in (*ts, mask, *outs, omask, meta)],
            self.tile_bytes,
        )
        self.calls += 1
        return tuple(x[None] for x in outs), omask.view(1, 1, ip, 1, jp)


class NaturalNZPrepare:
    def __init__(self):
        self.lib = load_library("oc_pivotal_nz")
        self.lib.pack_vector_cores.restype = ctypes.c_uint32
        self.cores = self.lib.pack_vector_cores()
        self.lib.pack_ub_bytes.restype = ctypes.c_uint64
        if self.lib.pack_ub_bytes() < 4 * 64 * 256 * 2:
            raise ValueError("four DMA buffers exceed SDK UB")
        self.lib.launch_natural_nz_prepare.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 5
        )

    def __call__(self, ts, first):
        q, ki, vi, kj, vj = ts
        i, k, c = q.shape
        j = ki.shape[1]
        if (
            c != 1024
            or i % 32
            or k % 32
            or j % 256
            or min(i, k, j) == 0
            or first not in (0, 4, 8, 12)
        ):
            raise ValueError("strictly aligned H16D64 natural source")
        if (
            any(
                t.shape != shape
                or not t.is_contiguous()
                or t.dtype != q.dtype
                or t.device != q.device
                for t, shape in zip(
                    ts,
                    [
                        (i, k, 1024),
                        (i, j, 1024),
                        (i, j, 1024),
                        (j, k, 1024),
                        (j, k, 1024),
                    ],
                    strict=True,
                )
            )
            or q.dtype not in (torch.bfloat16, torch.float16)
            or not is_ascend_device(q.device)
        ):
            raise ValueError("uniform IEEE16 natural axes")
        if max(i, k) > 1024 or j > 4096:
            raise ValueError("Supported attention axis bounds exceeded")
        shapes = [
            (4, i, k, 64),
            (4, k // 4, i, 4, 64),
            (4, i, 4, j // 16, 16, 16),
            (4, k, 4, j // 16, 16, 16),
            (4, i, j // 16, 4, 16, 16),
            (4, k, j // 16, 4, 16, 16),
        ]
        out = tuple(torch.empty(shape, device=q.device, dtype=q.dtype) for shape in shapes)
        stream = current_acl_stream_handle(q.device)
        for f, t in enumerate(ts):
            outer = k if f >= 3 else i
            inner = k if f == 0 else j
            tasks = outer * ((inner + 63) // 64)
            dest = out[[0, 2, 4, 3, 5][f]]
            self.lib.launch_natural_nz_prepare(
                min(self.cores, tasks),
                stream,
                t.data_ptr(),
                dest.data_ptr(),
                out[1].data_ptr() if f == 0 else None,
                i,
                k,
                j,
                f,
                first,
            )
        return out


class NaturalPaddedNZ:
    def __init__(self):
        self.lib = load_library("oc_pivotal_nz_padded")
        self.lib.pack_vector_cores.restype = ctypes.c_uint32
        self.cores = self.lib.pack_vector_cores()
        self.lib.pack_ub_bytes.restype = ctypes.c_uint64
        if self.lib.pack_ub_bytes() < 4 * 64 * 256 * 2:
            raise ValueError("four maximum-G DMA buffers exceed UB")
        self.lib.launch_natural_nz_padded.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 9
        )

    def __call__(self, ts, first, group=4):
        q, ki, vi, kj, vj = ts
        i, k, c = q.shape
        j = ki.shape[1]
        if (
            min(i, k, j) <= 0
            or c != 1024
            or max(i, k) > 1024
            or j > 4096
            or group not in (1, 2, 4)
            or first < 0
            or first + group > 16
            or first % group
        ):
            raise ValueError("nonempty bounded source axes/H16D64, aligned G1/G2/G4")
        if (
            any(
                t.shape != shape
                or not t.is_contiguous()
                or t.dtype != q.dtype
                or t.device != q.device
                for t, shape in zip(
                    ts,
                    [
                        (i, k, 1024),
                        (i, j, 1024),
                        (i, j, 1024),
                        (j, k, 1024),
                        (j, k, 1024),
                    ],
                    strict=True,
                )
            )
            or q.dtype not in (torch.bfloat16, torch.float16)
            or not is_ascend_device(q.device)
        ):
            raise ValueError("uniform natural IEEE16 source")
        ip = (i + 31) // 32 * 32
        kp = (k + 31) // 32 * 32
        jp = (j + 255) // 256 * 256
        shapes = [
            (group, ip, kp, 64),
            (group, kp // 4, ip, 4, 64),
            (group, ip, 4, jp // 16, 16, 16),
            (group, kp, 4, jp // 16, 16, 16),
            (group, ip, jp // 16, 4, 16, 16),
            (group, kp, jp // 16, 4, 16, 16),
        ]
        out = tuple(torch.empty(shape, device=q.device, dtype=q.dtype) for shape in shapes)
        stream = current_acl_stream_handle(q.device)
        for f, t in enumerate(ts):
            outer = kp if f >= 3 else ip
            inner = kp if f == 0 else jp
            tasks = outer * ((inner + 63) // 64)
            dest = out[[0, 2, 4, 3, 5][f]]
            self.lib.launch_natural_nz_padded(
                min(self.cores, tasks),
                stream,
                t.data_ptr(),
                dest.data_ptr(),
                out[1].data_ptr() if f == 0 else None,
                i,
                k,
                j,
                ip,
                kp,
                jp,
                f,
                first,
                group,
            )
        return out
