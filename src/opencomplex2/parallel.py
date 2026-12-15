"""Partition ordered token pairs over a square process grid."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Protocol, cast

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

if TYPE_CHECKING:
    from .ascend.collectives import Collective


class _FlagOSMesh(Protocol):
    """Extra communicators attached by setup_grid on FlagOS ranks."""

    collectives: tuple[Collective, ...]
    transpose_pair: Collective  # Only off-diagonal ranks exchange tiles.


class PairGrid:
    """Rank (r, c) owns the (i, k) pair tile. Only the pivot j spans the full sequence."""

    def __init__(self, n: int, device: torch.device, mesh: DeviceMesh | None = None) -> None:
        self.n, self.mesh = n, mesh
        size = mesh.size(0) if mesh is not None else 1
        coordinate = mesh.get_coordinate() if mesh is not None else (0, 0)
        if coordinate is None:
            raise RuntimeError("This rank does not belong to the OC2 process grid")
        r, c = coordinate
        self.rank, self.peer = r * size + c, c * size + r
        self.block = b = (n + size - 1) // size
        self.rows, self.cols = slice(r * b, (r + 1) * b), slice(c * b, (c + 1) * b)
        # Repeat the last token for equal-size collectives. Gather trims it before softmax.
        ids = torch.arange(b * size, device=device).clamp_max_(n - 1)
        self.i, self.j = ids[self.rows], ids[self.cols]

    def local_msa(self, msa: torch.Tensor, axis: int) -> torch.Tensor:
        """Take the contiguous row or column interval, repeating the last token for padding."""
        interval = self.rows if axis == 0 else self.cols
        part = msa[:, interval]
        missing = self.block - part.shape[1]
        if missing:
            tail = msa[:, -1:].expand(-1, missing, -1)
            return torch.cat((part, tail), dim=1)
        return part.contiguous()

    def gather(self, x: torch.Tensor, axis: int, dim: int) -> torch.Tensor:
        if self.mesh is None:
            return x
        x = x.movedim(dim, 0).contiguous()
        if x.device.type == "flagos":
            full = cast(_FlagOSMesh, self.mesh).collectives[axis].gather(x)
        else:
            full = x.new_empty((self.block * self.mesh.size(axis), *x.shape[1:]))
            dist.all_gather_into_tensor(full, x, group=self.mesh.get_group(axis))
        return full[: self.n].movedim(0, dim)

    def transpose(self, z: torch.Tensor) -> torch.Tensor:
        if self.rank != self.peer:
            if z.device.type == "flagos":
                assert self.mesh is not None
                return cast(_FlagOSMesh, self.mesh).transpose_pair.exchange(z).transpose(0, 1)
            other = torch.empty_like(z)
            ops = [dist.P2POp(dist.isend, z, self.peer), dist.P2POp(dist.irecv, other, self.peer)]
            requests = dist.batch_isend_irecv(ops)
            for req in requests:
                req.wait()
            z = other
        return z.transpose(0, 1)


def grid_device(device: torch.device, sp_size: int) -> torch.device:
    """Resolve the launch size and local device without joining a process group."""
    world = 1
    if dist.is_initialized():
        world = dist.get_world_size()
    elif dist.is_torchelastic_launched():
        world = int(os.environ["WORLD_SIZE"])
    if world != sp_size**2:
        raise ValueError(
            f"sp_size={sp_size} requires {sp_size**2} processes launched with torchrun"
        )
    if device.type == "flagos":
        index = (
            int(os.environ["LOCAL_RANK"])
            if world > 1 and "LOCAL_RANK" in os.environ
            else device.index
        )
        if index is None:
            index = torch.accelerator.current_device_index()
        torch.accelerator.set_device_index(index)
        device = torch.device("flagos", index)
    if world > 1 and device.type == "cuda" and "LOCAL_RANK" in os.environ:
        return torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    return device


def setup_grid(device: torch.device, sp_size: int) -> DeviceMesh | None:
    """Join torchrun's world, or reuse an initialized group owned by the application."""
    if sp_size == 1:
        return None

    if device.type == "cuda":
        torch.cuda.set_device(device)
    if not dist.is_initialized():
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device)
        elif device.type == "flagos":
            dist.init_process_group("flagos")
        else:
            dist.init_process_group("gloo")
    if device.type == "flagos" and dist.get_backend() != "flagos":
        raise RuntimeError("FlagOS sequence parallelism requires the FlagCX flagos backend.")
    mesh = dist.device_mesh.init_device_mesh(device.type, (sp_size, sp_size))
    if device.type == "flagos":
        from .ascend.collectives import Collective

        flag_mesh = cast(_FlagOSMesh, mesh)
        flag_mesh.collectives = tuple(Collective(mesh.get_group(i), device) for i in (0, 1))
        # Every rank creates the subgroups in the same order, once per load.
        for row in range(sp_size):
            for col in range(row + 1, sp_size):
                peers = [row * sp_size + col, col * sp_size + row]
                group = dist.new_group(peers)
                if dist.get_rank() in peers:
                    flag_mesh.transpose_pair = Collective(group, device)
    dist.barrier()
    return mesh
