"""Torch-FL integration contracts that can also run on CPU-only CI."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from opencomplex2 import cli, load_model
from opencomplex2.ascend._native import all_true
from opencomplex2.ascend.pivotal import Pivotal
from opencomplex2.ascend.rng import CANNRandomStream, randn, use_stream
from opencomplex2.ascend.solver.communication import make_request, reduce_requests
from opencomplex2.ascend.solver.lbfgs_device_scalar import LBFGS, _strong_wolfe
from opencomplex2.network import PivotalAttention, pivotal_attention_chunk


def test_checkpoint_keeps_resolved_flagos_device(tmp_path):
    from opencomplex2.model import check_model_inputs

    checkpoint = tmp_path / "dummy.pt"
    checkpoint.touch()
    # The plugin registers a device type that CPU-only PyTorch cannot parse.
    local = SimpleNamespace(type="flagos", index=3)
    with (
        patch("opencomplex2.ascend.register") as register,
        patch("opencomplex2.model.torch.device", side_effect=[local, torch.device("cpu")]),
        patch("opencomplex2.model.grid_device", return_value=local) as resolve,
    ):
        _, backend = check_model_inputs(checkpoint, device="flagos", sp_size=2)
    register.assert_called_once_with()
    resolve.assert_called_once_with(local, 2)
    assert backend is local


def test_flagos_requires_optional_plugin():
    from opencomplex2.ascend import register

    with (
        patch.dict("sys.modules", {"torch_fl": None}),
        pytest.raises(RuntimeError, match="Torch-FL"),
    ):
        register()


def test_missing_device_guard_only_affects_flagos(monkeypatch):
    from opencomplex2.randomness import sample_randomness

    monkeypatch.delattr(torch.accelerator, "device_index", raising=False)
    with sample_randomness(42, 0, 0, torch.device("cpu"), world_size=1):
        assert torch.initial_seed() == 42
    device = SimpleNamespace(type="flagos", index=0)
    with pytest.raises(RuntimeError, match="PyTorch 2.10"):
        with sample_randomness(42, 0, 0, device, world_size=1):
            pass


def test_indexed_cann_stream_replays_per_rank():
    from opencomplex2.randomness import sample_randomness

    def draw(index, rank):
        device = SimpleNamespace(type="flagos", index=rank)
        with (
            patch("torch.accelerator.device_index", create=True) as select,
            patch("opencomplex2.ascend.rng.CANNRandomStream", wraps=CANNRandomStream) as stream,
            sample_randomness(42, index, rank, device, world_size=4) as rng,
        ):
            select.assert_called_once_with(rank)
            return stream.call_args.args[0], rng.random()

    assert draw(0, 3)[0] == 45
    seed, feature = draw(5, 0)
    assert draw(5, 3) == ((seed + 3) % 2**64, feature)
    assert draw(5, 0) == (seed, feature)


def test_cli_leaves_compile_default_to_loader(tmp_path):
    with patch("opencomplex2.model.load_model") as loader:
        cli.main(["--device", "flagos:3", "--protein", "AG", "--out-dir", str(tmp_path)])
        assert loader.call_args.kwargs == {"device": "flagos:3", "compile": None, "sp_size": 1}


@pytest.mark.parametrize("value", [1, "false", torch.tensor([0, 1])])
def test_flagos_checks_compile_type_before_backend_support(value):
    with pytest.raises(TypeError, match="compile must be a boolean"):
        load_model(device="flagos", compile=value)


def test_flagos_rejects_explicit_compile():
    with pytest.raises(ValueError, match="precompiled"):
        load_model(device="flagos", compile=True)


@patch("torch.accelerator.device_index", create=True)
def test_scoped_random_stream_and_precision(_select):
    device = torch.device("cpu")
    precision = torch.get_float32_matmul_precision()
    outer, inner = CANNRandomStream(10), CANNRandomStream(20)
    try:
        torch.set_float32_matmul_precision("medium")
        with use_stream(outer):
            assert torch.get_float32_matmul_precision() == "highest"
            # Empty calls advance the same counter without needing CANN libraries.
            randn((0, 1), device)
            with pytest.raises(RuntimeError, match="interrupted"), use_stream(inner):
                randn((0,), device)
                raise RuntimeError("interrupted")
            randn((1, 0), device)
        assert (outer.offset, inner.offset) == (24, 12)
        assert torch.get_float32_matmul_precision() == "medium"
        with pytest.raises(RuntimeError, match="Missing per-sample"):
            randn((0,), device)
    finally:
        torch.set_float32_matmul_precision(precision)


@torch.no_grad()
def test_fused_projection_order_and_padding():
    # Simulate a repeated tile on two ranks. Only five of the six pivots are real.
    class Grid:
        mesh = SimpleNamespace(size=lambda axis: 2)
        n, block, rank = 5, 3, 0
        calls = []

        def gather(self, x, axis, dim):
            self.calls.append((axis, dim, x.shape[-1]))
            return torch.cat((x, x), dim=dim).narrow(dim, 0, self.n)

    grid = Grid()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        layer = PivotalAttention(1024).bfloat16()
        x = torch.randn(3, 3, 1024, dtype=torch.bfloat16)
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=layer)])
    with patch("opencomplex2.ascend.pivotal.AttentionForward"):
        op = Pivotal(model)

    def reference(tensors):
        q, k1, v1, k2, v2 = [t.unflatten(-1, (16, 64)) for t in tensors]
        return pivotal_attention_chunk(q, k1, k2, v1, v2, layer.scale)

    op._run = reference
    actual = op(layer, x, grid)
    assert grid.calls == [(1, 1, 2048), (0, 0, 2048)]
    assert op.layout.lengths == ((3, 3, 5),)
    expected = torch.zeros_like(x)
    layer(x, grid, attn_fn=pivotal_attention_chunk, chunk_size=None, online_qkv=False, out=expected)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    layer.ascend_pivotal = op
    out = torch.ones_like(x)
    layer(x, grid, attn_fn=pivotal_attention_chunk, chunk_size=None, online_qkv=False, out=out)
    assert op.calls == 2
    torch.testing.assert_close(out, expected + 1, rtol=0, atol=0)


def test_fused_loss_uses_only_loss_gradient():
    from opencomplex2.ascend.geometry import _FusedLoss

    class Kernel:
        def value_and_grad(self, c, t):
            return c * t, c.clone(), t.clone(), t, c

    c = torch.tensor(2.0, requires_grad=True)
    t = torch.tensor(3.0, requires_grad=True)
    loss, pred, bad = _FusedLoss.apply(c, t, Kernel())
    assert not pred.requires_grad and not bad.requires_grad
    (4 * loss).backward()
    assert c.grad == 12 and t.grad == 8


def test_packed_solver_reduces_every_packet_once():
    class Group:
        def reduce(self, packet):
            packet.mul_(2)

    manager = SimpleNamespace(pg_row=Group(), pg_col=Group())
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    a.grad = torch.tensor([0.25, -0.5])
    first = make_request(torch.tensor(1.0), [a], True, manager, None, {})
    second = make_request(torch.tensor(3.0), [], False, manager, None, {})
    reduce_requests([first, second])
    assert first["global_loss"].item() == 4.0 and second["global_loss"].item() == 12.0
    torch.testing.assert_close(a.grad, torch.tensor([1.0, -2.0]))
    assert all_true(torch.isfinite(a.grad))
    assert not all_true(torch.tensor([True, False]))


def test_wave_filters_invalid_starts_on_all_ranks_and_returns_winning_rotations():
    pytest.importorskip("greenlet")
    from opencomplex2.ascend.solver import wave

    calls = []

    class Axis:
        def reduce(self, failures):
            calls.append(failures.tolist())
            failures[2] += 1  # A remote rank had an invalid third candidate.

    grid = SimpleNamespace(
        n=1, rank=3, mesh=SimpleNamespace(size=lambda dim: 2, collectives=(Axis(), Axis()))
    )
    good = torch.ones(1, 1, 2, 3)
    good[:, :, 1] = torch.nan  # An unoccupied atom must be zeroed before validation.
    bad = good.clone()
    bad[:, :, 0] = torch.inf
    results = [None, (bad, 0.1), (good, 0.2), (good, 0.3), (good, float("nan"))]
    starts = [(str(i), torch.eye(3)[None], 0) for i in range(len(results))]
    with patch.object(wave, "_schedule", return_value=results):
        coords, loss, symmetry, rotations = wave.solve(
            starts, torch.empty(0), None, None, torch.tensor([[1, 0]]), grid, lambda *_: (), None
        )
    assert calls == [[1, 1, 0, 0, 1], [1, 1, 1, 0, 1]]
    assert (loss, symmetry) == (0.3, "3")
    assert rotations is starts[3][1]
    assert torch.all(coords[:, :, 0] == 1) and torch.all(coords[:, :, 1] == 0)


def test_ordered_solver_batches_concurrent_candidates_and_restores_grad_mode():
    pytest.importorskip("greenlet")
    from opencomplex2.ascend.solver.wave import _schedule

    def evaluate(task, exchange):
        for _ in range(task):
            req = make_request(torch.tensor(float(task)), [], False, None, None, {})
            exchange(("batch_reduce", req))
            assert req["global_loss"].item() == task
        return torch.tensor(task), float(task)

    with torch.no_grad():
        results = _schedule([2, 1, 3], evaluate)
        assert not torch.is_grad_enabled()
    assert [r[1] for r in results] == [2.0, 1.0, 3.0]


@pytest.mark.parametrize(
    "step,budget,accepted,evaluations,reason",
    [
        (0.5, 0, 0.5, 1, "line_search_budget"),
        (4.0, 0, 0.0, 1, "line_search_budget"),
        (1.0, 4, 1.0, 1, "strong_wolfe"),
        (4.0, 4, 1.0, 2, "strong_wolfe"),
    ],
)
def test_line_search_endpoints(step, budget, accepted, evaluations, reason):
    # The minimum of (x - 1)^2 lies inside the bracket for an initial step of 4.
    def objective(x, t, direction):
        delta = x + t * direction - 1
        grad = 2 * delta
        slope = grad.dot(direction)
        return float(delta.square().sum()), grad, slope, float(slope)

    trace = {}
    loss, grad, t, count = _strong_wolfe(
        objective,
        torch.zeros(1),
        torch.tensor(step),
        torch.ones(1),
        1.0,
        torch.tensor([-2.0]),
        torch.tensor(-2.0),
        max_ls=budget,
        trace=trace,
    )
    assert t == accepted and loss == (accepted - 1) ** 2
    assert grad.item() == 2 * (accepted - 1)
    assert count == trace["function_evaluations"] == evaluations
    assert trace["exit_reason"] == reason


def test_lbfgs_tensor_step_preserves_fused_update():
    x = torch.tensor([0.1, -0.7], dtype=torch.float64)
    step = torch.tensor([0.3], dtype=x.dtype)
    delta = torch.tensor([-0.3, 2.3], dtype=x.dtype)
    expected = x.clone().add_(delta, alpha=float(step))
    opt = LBFGS([x])
    with pytest.raises(TypeError, match="closure"):
        opt.step()
    opt._add_grad(step, delta)
    assert torch.equal(x, expected)


def test_grouped_lbfgs_readback():
    x = torch.tensor([3.0, -2.0], requires_grad=True)
    opt = LBFGS([x], max_iter=20, line_search_fn="strong_wolfe", device_closure=True)

    def closure():
        opt.zero_grad()
        loss = ((x - 1) ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    torch.testing.assert_close(x, torch.ones_like(x), atol=1e-5, rtol=0)


@pytest.mark.parametrize("n,size", [(1, 2), (7, 2), (9, 4), (12, 4)])
def test_local_msa_matches_padded_grid_indices(n, size):
    from opencomplex2.parallel import PairGrid

    msa = torch.arange(2 * n * 3).reshape(2, n, 3)
    for row in range(size):
        for column in range(size):
            mesh = SimpleNamespace(
                size=lambda axis: size, get_coordinate=lambda r=row, c=column: (r, c)
            )
            grid = PairGrid(n, torch.device("cpu"), mesh)
            assert torch.equal(grid.local_msa(msa, 0), msa[:, grid.i])
            assert torch.equal(grid.local_msa(msa, 1), msa[:, grid.j])


def test_padding_only_solver_rank_participates_in_reduction():
    pytest.importorskip("greenlet")
    from opencomplex2.ascend.solver.wave import local_objective

    coords = torch.ones(9, 32, 3, requires_grad=True)
    quat = torch.ones(9, 4, requires_grad=True)
    params = [coords, quat]
    local, center = local_objective(None, params, torch.eye(3)[None], None, None, True)
    assert local == 0 and center == 3
    (local + center / 16).backward()
    request = make_request(local, params, True, None, None, {})
    assert len(request["gradients"]) == 2
    assert request["gradients"][1].count_nonzero() == 0
    assert torch.allclose(coords.grad[:, 0], torch.full((9, 3), 2 / (16 * 9)))


def test_solver_excludes_only_first_slot_on_self_pairs():
    from opencomplex2.constants import DENSE_ATOMS
    from opencomplex2.parallel import PairGrid
    from opencomplex2.solver import _geometry_target

    n = 7  # SP2 leaves a partial row and column on the second grid axis.
    xyzd = torch.ones(n, n, DENSE_ATOMS, 4)
    inputs = (
        torch.ones(n, DENSE_ATOMS),
        torch.zeros(n),
        torch.zeros(n, dtype=torch.bool),
        torch.arange(n),
    )
    excluded = torch.zeros(n, n, DENSE_ATOMS, dtype=torch.bool)
    excluded[torch.arange(n), torch.arange(n), 0] = True
    for row in range(2):
        for col in range(2):
            mesh = SimpleNamespace(size=lambda axis: 2, get_coordinate=lambda r=row, c=col: (r, c))
            grid = PairGrid(n, torch.device("cpu"), mesh)
            tile = grid.rows, grid.cols
            _, xyz, distance = _geometry_target(xyzd[tile], *inputs, grid)
            for weights in (xyz, distance):
                assert torch.equal(weights == 0, excluded[tile])
