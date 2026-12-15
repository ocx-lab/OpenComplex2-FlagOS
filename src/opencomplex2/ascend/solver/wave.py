"""Two-candidate rolling WAVE scheduler adapted from open-complex-hw b711ca7."""

import math
from types import SimpleNamespace

import torch
from greenlet import getcurrent, greenlet

from .._native import all_true
from ..geometry import GeometryKernel
from .communication import callback_packet, reduce_requests, reset_stats, stats, valid_on_all_ranks
from .lbfgs_device_scalar import LBFGS
from .numerics import InvalidCandidate
from .optimization import run_phase


def geometry(target, w_xyz, w_d, copies):
    # The archive describes an asymmetric unit. Every column copy contributes
    # to one reference frame per row. Its inverse-distance exponent is four.
    ni, nj = target.shape[:2]
    weights = torch.stack((w_xyz, w_xyz, w_xyz, w_d), dim=-1)
    return GeometryKernel(
        target.new_ones(nj, copies),
        target.new_full((ni, copies), 1.0 / copies),
        target,
        torch.ones_like(target[..., :1]),
        weights,
        power=4.0,
        eps=1e-4,
        single_row=True,
        tile=512,
    )


def _orbit(coords, rotations):
    if len(rotations) == 1:
        return coords[:, None]
    return torch.einsum("gab,jmb->jgma", rotations, coords)


def local_objective(kernel, params, rotations, grid, quat_to_rotmat, backward):
    coords, quat = params
    orbit = _orbit(coords, rotations)
    if kernel is None:
        # Padding has no local geometry, but still contributes its replica's
        # share of the center penalty and participates in every reduction.
        return coords.new_zeros(()), orbit[:, :, 0].mean(dim=(0, 1)).square().sum()
    rot = quat_to_rotmat(quat[grid.rows])
    origin = coords[grid.rows, 0]
    frames = torch.cat((rot, -(rot * origin[:, None, :]).sum(-1, keepdim=True)), dim=-1)
    transform = frames[:, None].expand(-1, len(rotations), -1, -1)
    fn = kernel.autograd_result if backward else kernel.value
    loss, _, _ = fn(orbit[grid.cols], transform)
    center = orbit[:, :, 0].mean(dim=(0, 1))
    return loss, center.square().sum()


def _candidate(kernel, params, rotations, grid, quat_to_rotmat, manager, exchange):
    opt = LBFGS(params, line_search_fn="strong_wolfe", max_iter=1000, device_closure=True)
    diagnostics = {}

    def evaluate(backward):
        if backward:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(backward):
            loss, center = local_objective(
                kernel, params, rotations, grid, quat_to_rotmat, backward
            )
        return callback_packet(loss, center, params, backward, manager, None, exchange, diagnostics)

    try:
        loss = run_phase(
            opt,
            params,
            lambda: evaluate(True),
            lambda: evaluate(False),
            outer=3,
            rtol=1e-6,
            diagnostics=diagnostics,
        )
    except InvalidCandidate:
        return None
    return _orbit(params[0].detach(), rotations), loss


def _schedule(tasks, run):
    # Interleave two independent line searches. Issue their gradients, the
    # packed FlagCX reduction and both reads on one ordered Torch-FL stream.
    # An out-of-order scalar read lets ranks choose different Wolfe steps.
    parent = getcurrent()
    lanes: list[tuple[int, greenlet] | None] = [None] * min(2, len(tasks))
    results: list[tuple[torch.Tensor, float] | None] = [None] * len(tasks)
    next_idx = 0
    original_grad = torch.is_grad_enabled()
    try:
        while next_idx < len(tasks) or any(lanes):
            batch = []
            for i, lane in enumerate(lanes):
                if lane is None:
                    if next_idx == len(tasks):
                        continue
                    idx, task = next_idx, tasks[next_idx]
                    next_idx += 1
                    worker = greenlet(lambda t=task: run(t, parent.switch), parent=parent)
                    lanes[i] = idx, worker
                else:
                    idx, worker = lane
                torch.set_grad_enabled(True)
                event = worker.switch()
                if worker.dead:
                    lanes[i] = None
                    results[idx] = event
                else:
                    phase, request = event
                    if phase != "batch_reduce":
                        raise RuntimeError(f"Unknown WAVE event {phase}")
                    batch.append(request)
            if batch:
                reduce_requests(batch)
    finally:
        torch.set_grad_enabled(original_grad)
    return results


def solve(
    starts,
    target,
    w_xyz,
    w_d,
    exists_mask,
    grid,
    initial_coordinates,
    quat_to_rotmat,
    evidence=None,
):
    reset_stats()
    tasks = [
        (sym, rotations, initial_coordinates(grid.n, target.device, offset, grid))
        for sym, rotations, offset in starts
    ]
    if not tasks:
        raise ValueError("No compatible symmetry")
    kernel = geometry(target, w_xyz, w_d, len(tasks[0][1])) if target.numel() else None
    manager = None
    if grid.mesh is not None:
        manager = SimpleNamespace(
            sp_size=grid.mesh.size(0),
            pg_row=grid.mesh.collectives[1],
            pg_col=grid.mesh.collectives[0],
        )

    def run(task, exchange):
        _, rotations, params = task
        return _candidate(kernel, params, rotations, grid, quat_to_rotmat, manager, exchange)

    results = _schedule(tasks, run)
    # Keep one flag per start, including failures, so every rank reduces the
    # same packet and selects the same rotation group even on padding tiles.
    occupied = exists_mask[:, None, :, None].bool()
    checks = []
    for item in results:
        if item is None or not math.isfinite(item[1]):
            checks.append(target.new_zeros((), dtype=torch.bool))
        else:
            coords = item[0].masked_fill(~occupied, 0)
            checks.append(all_true(torch.isfinite(coords)))
    accepted = valid_on_all_ranks(torch.stack(checks), grid).cpu().tolist()
    valid = [
        (item[1], i, item[0]) for i, item in enumerate(results) if item is not None and accepted[i]
    ]
    if not valid:
        raise RuntimeError("All WAVE solver candidates failed")
    loss, idx, coords = min(valid)
    if evidence is not None:
        evidence.update(
            geometry_gradients=kernel.stats()["gradient"] if kernel is not None else 0,
            valid_candidates=len(valid),
            candidates=len(tasks),
            **stats(),
        )
    if evidence is not None and grid.rank == 0:
        print(
            f"[OC2] AscendC geometry={kernel.stats() if kernel is not None else {}} "
            f"WAVE={stats()} candidates={len(valid)}/{len(tasks)}",
            flush=True,
        )
    symmetry, rotations, _ = tasks[idx]
    return coords.masked_fill(~occupied, 0), loss, symmetry, rotations
