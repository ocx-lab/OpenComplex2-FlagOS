# Adapted from open-complex-hw b711ca7 for standalone OC2 inference.
"""Pack independent WAVE candidates' scalar losses and complete gradients.

The model parameters are replicated across a 2-D SP grid. Each local geometric
objective contributes once, while the replicated COM objective contributes 1/P.
Summing this packet on row then column yields the global loss and its derivative.
No autograd context spans a greenlet switch.
"""

import collections
from typing import Any, TypedDict

import torch


def valid_on_all_ranks(valid: torch.Tensor, grid) -> torch.Tensor:
    """Check one flag per candidate over both grid axes on the active FlagCX stream."""
    if grid.mesh is None:
        return valid
    failures = torch.logical_not(valid).float().contiguous()
    for axis in (1, 0):
        grid.mesh.collectives[axis].reduce(failures)
    return failures == 0


class SolverRequest(TypedDict):
    """One scalar loss and full parameter gradients on a shared device/stream."""

    local_loss: torch.Tensor
    gradients: list[torch.Tensor]
    groups: list[Any]
    diagnostics: dict[str, Any]
    global_loss: torch.Tensor | None


_stats = collections.Counter()


def reset_stats():
    _stats.clear()


def stats():
    return dict(_stats)


def make_request(loss, params, backward, manager, lane, diagnostics) -> SolverRequest:
    assert loss.numel() == 1
    gradients = []
    if backward:
        for p in params:
            if p.numel() == 0:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            assert p.grad.shape == p.shape and p.grad.dtype == loss.dtype
            gradients.append(p.grad.detach())
    return {
        "local_loss": loss.detach(),
        "gradients": gradients,
        "groups": []
        if manager is None
        else [
            lane.pg_row if lane is not None else manager.pg_row,
            lane.pg_col if lane is not None else manager.pg_col,
        ],
        "diagnostics": diagnostics,
        "global_loss": None,
    }


@torch.no_grad()
def reduce_requests(requests: list[SolverRequest]):
    assert requests
    groups = requests[0]["groups"]
    assert all(q["groups"] == groups for q in requests), (
        "Private communicator lanes cannot be coalesced"
    )
    pieces = []
    for q in requests:
        tensors = [q["local_loss"], *q["gradients"]]
        pieces.extend(t.reshape(-1) for t in tensors)
    packed = torch.cat(pieces)
    for group in groups:
        group.reduce(packed)
    cursor = 0
    for q in requests:
        q["global_loss"] = packed[cursor].clone()
        cursor += 1
        for grad in q["gradients"]:
            count = grad.numel()
            grad.copy_(packed[cursor : cursor + count].view_as(grad))
            cursor += count
        d = q["diagnostics"].setdefault(
            "batch_communication", {"requests": 0, "gradient_requests": 0}
        )
        d["requests"] += 1
        d["gradient_requests"] += bool(q["gradients"])
    assert cursor == packed.numel()
    _stats["batches"] += 1
    _stats["candidate_requests"] += len(requests)
    _stats["multi_candidate_batches"] += len(requests) > 1
    _stats["collective_calls"] += len(groups)
    _stats["local_packed_bytes"] += packed.numel() * packed.element_size()


def callback_packet(local_loss, com_loss, params, backward, manager, lane, yield_fn, diagnostics):
    replicas = 1 if manager is None else manager.sp_size**2
    with torch.set_grad_enabled(backward):
        distributed_loss = local_loss + com_loss / replicas
        if backward:
            distributed_loss.backward()
    request = make_request(distributed_loss, params, backward, manager, lane, diagnostics)
    if yield_fn is None:
        reduce_requests([request])
    else:
        yield_fn(("batch_reduce", request))
    assert request["global_loss"] is not None, "Scheduler resumed an unreduced candidate"
    return request["global_loss"]
