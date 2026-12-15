"""Load package-local native libraries without changing Python import paths."""

import ctypes
import os
from contextlib import AbstractContextManager, contextmanager
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import torch

_ACL_DTYPES = {torch.float32: 0, torch.float16: 1, torch.bool: 12, torch.bfloat16: 27}
_ACL_FORMAT_ND = 2


@lru_cache(maxsize=1)
def _flagos_is_ascend() -> bool:
    return import_module("torch_fl._platform").detect_platform() == "ascend"


def is_ascend_device(device: torch.device | None) -> bool:
    return device is not None and device.type == "flagos" and _flagos_is_ascend()


def device_index(index: int | None) -> AbstractContextManager:
    """Look up the FlagOS device guard lazily since PyTorch 2.6 lacks it."""
    guard = getattr(torch.accelerator, "device_index", None)
    if guard is None:
        raise RuntimeError("FlagOS requires PyTorch 2.10 or newer")
    return guard(index)


def current_acl_stream_handle(device: torch.device | None = None) -> int:
    """Use the same CANN stream as the surrounding Torch-FL operators."""
    acl = import_module("torch_fl.accelerator.ascend.acl_stream")
    return acl.current_acl_raw_stream(None if device is None else device.index)


def all_true(mask: torch.Tensor) -> torch.Tensor:
    """Avoid a host fallback for the Boolean all reduction."""
    return torch.logical_not(mask).sum(dtype=torch.float32) == 0


@lru_cache
def load_library(name):
    directory = Path(__file__).resolve().parent / "lib"
    path = directory / f"lib{name}.so"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Ascend library {path}. Build with "
            "python tools/ascend/build.py in the configured CANN environment."
        )
    return ctypes.CDLL(str(path))


@lru_cache(maxsize=1)
def load_cann_dependencies():
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("Source the CANN set_env.sh before using native Ascend operators")
    # Load opapi before the attention libraries, as required by CANN's runtime.
    return ctypes.CDLL(str(Path(home) / "lib64/libopapi.so"), mode=ctypes.RTLD_GLOBAL)


@lru_cache(maxsize=1)
def _acl_tensor_functions():
    library = load_cann_dependencies()
    pointer = ctypes.c_void_p
    sizes = ctypes.POINTER(ctypes.c_int64)
    create = library.aclCreateTensor
    create.argtypes = [
        sizes,
        ctypes.c_uint64,
        ctypes.c_int,
        sizes,
        ctypes.c_int64,
        ctypes.c_int,
        sizes,
        ctypes.c_uint64,
        pointer,
    ]
    create.restype = pointer
    destroy = library.aclDestroyTensor
    destroy.argtypes = [pointer]
    destroy.restype = ctypes.c_int
    return create, destroy


@contextmanager
def acl_tensor(tensor, *, strided=False):
    """Describe an ND tensor or a strided view of its storage."""
    create, destroy = _acl_tensor_functions()
    rank = tensor.ndim
    shape = (ctypes.c_int64 * rank)(*tensor.shape)
    strides = (ctypes.c_int64 * rank)(*tensor.stride())
    storage_shape, storage_rank = shape, rank
    data, offset = tensor.data_ptr(), 0
    if strided:
        storage = tensor.untyped_storage()
        storage_shape = (ctypes.c_int64 * 1)(storage.nbytes() // tensor.element_size())
        storage_rank = 1
        data, offset = storage.data_ptr(), tensor.storage_offset()
    descriptor = create(
        shape,
        rank,
        _ACL_DTYPES[tensor.dtype],
        strides,
        offset,
        _ACL_FORMAT_ND,
        storage_shape,
        storage_rank,
        data,
    )
    if not descriptor:
        raise RuntimeError("aclCreateTensor failed")
    try:
        yield descriptor
    finally:
        destroy(descriptor)


@lru_cache(maxsize=1)
def _copy_operator():
    library = load_cann_dependencies()
    pointer, size = ctypes.c_void_p, ctypes.c_uint64
    query = library.aclnnInplaceCopyGetWorkspaceSize
    query.argtypes = [pointer, pointer, ctypes.POINTER(size), ctypes.POINTER(pointer)]
    query.restype = ctypes.c_int
    launch = library.aclnnInplaceCopy
    launch.argtypes = [pointer, size, pointer, pointer]
    launch.restype = ctypes.c_int
    return query, launch


def copy_device_view(destination, source):
    """Copy equal-shaped Ascend views on the active device stream."""
    device = destination.device
    if source.device != device or source.shape != destination.shape:
        raise ValueError("CANN copy requires matching devices and shapes")
    if not destination.numel():
        return
    query, launch = _copy_operator()
    with (
        device_index(device.index),
        acl_tensor(destination, strided=True) as dst,
        acl_tensor(source, strided=True) as src,
    ):
        size, executor = ctypes.c_uint64(), ctypes.c_void_p()
        status = query(dst, src, ctypes.byref(size), ctypes.byref(executor))
        if status != 0:
            raise RuntimeError(f"aclnnInplaceCopyGetWorkspaceSize failed with status {status}")
        workspace = (
            torch.empty(size.value, device=device, dtype=torch.uint8) if size.value else None
        )
        status = launch(
            workspace.data_ptr() if workspace is not None else None,
            size.value,
            executor,
            current_acl_stream_handle(device),
        )
        if status != 0:
            raise RuntimeError(f"aclnnInplaceCopy failed with status {status}")
        record_stream((destination, source))


def record_stream(tensors):
    stream = torch.accelerator.current_stream(tensors[0].device)
    for tensor in tensors:
        tensor.record_stream(stream)
