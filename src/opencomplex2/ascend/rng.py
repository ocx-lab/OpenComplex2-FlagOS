"""CANN 9.0 Philox draws matching the 910C evaluation stream."""

import ctypes
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from threading import Lock

import torch

from ._native import acl_tensor, current_acl_stream_handle, load_cann_dependencies


@lru_cache(maxsize=1)
def _normal_operator():
    library = load_cann_dependencies()
    name, real = "aclnnInplaceNormal", ctypes.c_float
    pointer, size, integer = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64
    query = getattr(library, f"{name}GetWorkspaceSize")
    query.argtypes = [
        pointer,
        real,
        real,
        integer,
        integer,
        ctypes.POINTER(size),
        ctypes.POINTER(pointer),
    ]
    query.restype = ctypes.c_int
    launch = getattr(library, name)
    launch.argtypes = [pointer, size, pointer, pointer]
    launch.restype = ctypes.c_int
    return name, query, launch


class CANNRandomStream:
    def __init__(self, seed):
        self.seed = seed
        self.offset = 0
        self._lock = Lock()

    def draw(self, size, *, device):
        with torch.accelerator.device_index(device.index):
            result = torch.empty(size, device=device, dtype=torch.float32)
            # The original generator reserves 10 counters, rounded to
            # a multiple of four. Empty draws advance this counter too.
            with self._lock:
                offset = self.offset
                self.offset += 12
            if result.numel() == 0:
                return result
            name, query, launch = _normal_operator()
            with acl_tensor(result) as descriptor:
                workspace_size, executor = ctypes.c_uint64(), ctypes.c_void_p()
                status = query(
                    descriptor,
                    0.0,
                    1.0,
                    self.seed,
                    offset,
                    ctypes.byref(workspace_size),
                    ctypes.byref(executor),
                )
                if status != 0:
                    raise RuntimeError(f"{name}GetWorkspaceSize failed with status {status}")
                workspace = torch.empty(workspace_size.value, device=device, dtype=torch.uint8)
                status = launch(
                    workspace.data_ptr(),
                    workspace_size.value,
                    executor,
                    current_acl_stream_handle(device),
                )
                if status != 0:
                    raise RuntimeError(f"{name} failed with status {status}")
            return result


def randn(shape, device):
    stream = _active.get()
    if stream is None:
        raise RuntimeError("Missing per-sample CANN random stream")
    return stream.draw(shape, device=device)


_active = ContextVar("oc2_philox", default=None)


@contextmanager
def use_stream(stream):
    """Scope one rank's RNG and FP32 policy to the current request."""
    token = _active.set(stream)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        _active.reset(token)
