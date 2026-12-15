"""FlagCX tensor collectives ordered on the current Torch-FL compute stream."""

import ctypes
import weakref
from importlib import import_module

import torch
import torch.distributed as dist

from ._native import current_acl_stream_handle


class Collective:
    """One per grid axis. The PyTorch group bootstraps the native communicator."""

    def __init__(self, group, device):
        flagcx = import_module("flagcx.api")
        self.api = api = flagcx.FLAGCXLibrary()
        self.data_type = flagcx.flagcxDataTypeEnum
        self.red_op = flagcx.flagcxRedOpTypeEnum
        self.device = device
        self.size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if self.rank == 0:
            uid = bytes(api.flagcxGetUniqueId())
            buffer = torch.tensor(list(uid), dtype=torch.uint8, device=device)
        else:
            buffer = torch.empty(flagcx.FLAGCX_UNIQUE_ID_BYTES, dtype=torch.uint8, device=device)
        torch.accelerator.synchronize()
        dist.broadcast(buffer, group=group, group_src=0)
        unique = api.unique_id_from_bytes(bytes(buffer.cpu().tolist()))
        self.comm = api.flagcxCommInitRank(self.size, unique, self.rank)
        weakref.finalize(self, api.flagcxCommDestroy, self.comm)
        self.handle = current_acl_stream_handle(device)
        self.stream = ctypes.c_void_p()
        api.FLAGCX_CHECK(api.devHandle.contents.streamCopy(ctypes.byref(self.stream), self.handle))
        weakref.finalize(self, api.adaptor_stream_free, self.stream)

    def _check(self, tensor):
        if tensor.device != self.device or not tensor.is_contiguous():
            raise ValueError("FlagCX requires a contiguous tensor on the grid device")
        if current_acl_stream_handle(self.device) != self.handle:
            raise RuntimeError("Use the grid on the Torch-FL stream that created it")

    def gather(self, x):
        self._check(x)
        out = x.new_empty((x.shape[0] * self.size, *x.shape[1:]))
        self.api.flagcxAllGather(
            x.data_ptr(),
            out.data_ptr(),
            x.numel(),
            self.data_type.from_torch(x.dtype),
            self.comm,
            self.stream,
        )
        return out

    def reduce(self, x):
        self._check(x)
        self.api.flagcxAllReduce(
            x.data_ptr(),
            x.data_ptr(),
            x.numel(),
            self.data_type.from_torch(x.dtype),
            self.red_op.flagcxSum,
            self.comm,
            self.stream,
        )

    def exchange(self, x):
        self._check(x)
        y = torch.empty_like(x)
        args = (
            x.numel(),
            self.data_type.from_torch(x.dtype),
            1 - self.rank,
            self.comm,
            self.stream,
        )
        if self.rank == 0:
            self.api.flagcxSend(x.data_ptr(), *args)
            self.api.flagcxRecv(y.data_ptr(), *args)
        else:
            self.api.flagcxRecv(y.data_ptr(), *args)
            self.api.flagcxSend(x.data_ptr(), *args)
        return y
