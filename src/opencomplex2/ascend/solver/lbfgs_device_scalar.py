# Adapted from open-complex-hw b711ca7 with grouped scalar readback.
import math
import os

import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer, ParamsT

from .._native import all_true, is_ascend_device
from .numerics import NonFiniteTrial

__all__ = ["LBFGS"]

_WOLFE_CURVATURE = 0.9


def _to_scalar(value: float | Tensor) -> float | Tensor:
    """Keep single-element step sizes on device without private PyTorch helpers."""
    return value.squeeze() if isinstance(value, Tensor) and value.ndim else value


def _cubic_interpolate(x1, f1, g1, x2, f2, g2, bounds=None):
    if bounds is not None:
        xmin_bound, xmax_bound = bounds
    else:
        xmin_bound, xmax_bound = (x1, x2) if x1 <= x2 else (x2, x1)
    if not math.isfinite(float(f1)) or not math.isfinite(float(f2)) or x1 == x2:
        return (xmin_bound + xmax_bound) / 2.0
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1**2 - g1 * g2
    if d2_square >= 0:
        d2 = d2_square.sqrt()
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        if not math.isfinite(float(min_pos)):
            return (xmin_bound + xmax_bound) / 2.0
        return min(max(min_pos, xmin_bound), xmax_bound)
    else:
        return (xmin_bound + xmax_bound) / 2.0


def _strong_wolfe(
    obj_func,
    x,
    t,
    d,
    f,
    g,
    gtd,
    c1=0.0001,
    c2=_WOLFE_CURVATURE,
    tolerance_change=1e-09,
    max_ls=25,
    trace=None,
    curvature_bound=None,
):
    reuse_gradients = curvature_bound is not None
    if curvature_bound is None:
        curvature_bound = float(-c2 * gtd)

    def keep_gradient(grad):
        if reuse_gradients:
            return grad
        return grad.clone(memory_format=torch.contiguous_format)

    def evaluate(step):
        value, grad, slope, scalar = obj_func(x, step, d)
        if not math.isfinite(scalar):
            if trace is not None:
                trace["nonfinite_directional_derivatives"] = (
                    trace.get("nonfinite_directional_derivatives", 0) + 1
                )
            value = float("inf")
            slope = torch.zeros_like(slope)
            scalar = 0.0
        return value, grad, slope, scalar

    d_norm = d.abs().max()
    g = keep_gradient(g)
    f_new, g_new, gtd_new, slope = evaluate(t)
    ls_func_evals = 1
    t_prev, f_prev, g_prev, gtd_prev = (0, f, g, gtd)
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        if f_new > f + c1 * t * gtd or (ls_iter > 1 and f_new >= f_prev):
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [g_prev, keep_gradient(g_new)]
            bracket_gtd = [gtd_prev, gtd_new]
            break
        if abs(slope) <= curvature_bound:
            bracket = [t]
            bracket_f = [f_new]
            bracket_g = [g_new]
            done = True
            break
        if slope >= 0:
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [g_prev, keep_gradient(g_new)]
            bracket_gtd = [gtd_prev, gtd_new]
            break
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic_interpolate(
            t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step)
        )
        t_prev = tmp
        f_prev = f_new
        g_prev = keep_gradient(g_new)
        gtd_prev = gtd_new
        f_new, g_new, gtd_new, slope = evaluate(t)
        ls_func_evals += 1
        ls_iter += 1
    if ls_iter == max_ls:
        bracket = [0, t]
        bracket_f = [f, f_new]
        bracket_g = [g, g_new]
    insuf_progress = False
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)
    while not done and ls_iter < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break
        t = _cubic_interpolate(
            bracket[0],
            bracket_f[0],
            bracket_gtd[0],
            bracket[1],
            bracket_f[1],
            bracket_gtd[1],
        )
        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                if abs(t - max(bracket)) < abs(t - min(bracket)):
                    t = max(bracket) - eps
                else:
                    t = min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False
        f_new, g_new, gtd_new, slope = evaluate(t)
        ls_func_evals += 1
        ls_iter += 1
        if f_new > f + c1 * t * gtd or f_new >= bracket_f[low_pos]:
            bracket[high_pos] = t
            bracket_f[high_pos] = f_new
            bracket_g[high_pos] = keep_gradient(g_new)
            bracket_gtd[high_pos] = gtd_new
            low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(slope) <= curvature_bound:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                bracket[high_pos] = bracket[low_pos]
                bracket_f[high_pos] = bracket_f[low_pos]
                bracket_g[high_pos] = bracket_g[low_pos]
                bracket_gtd[high_pos] = bracket_gtd[low_pos]
            bracket[low_pos] = t
            bracket_f[low_pos] = f_new
            bracket_g[low_pos] = keep_gradient(g_new)
            bracket_gtd[low_pos] = gtd_new
    t = bracket[low_pos]
    f_new = bracket_f[low_pos]
    g_new = bracket_g[low_pos]
    if trace is not None:
        trace.update(
            line_search_iterations=ls_iter,
            function_evaluations=ls_func_evals,
            wolfe_satisfied=done,
            exit_reason="strong_wolfe"
            if done
            else "line_search_budget"
            if ls_iter >= max_ls
            else "small_bracket",
            accepted_step=float(t),
            accepted_loss=float(f_new),
        )
    return (f_new, g_new, t, ls_func_evals)


@torch.jit.script
def _ascend_direction(
    gradient: Tensor,
    dirs: list[Tensor],
    steps: list[Tensor],
    inverse_curvature: list[Tensor],
    diagonal: Tensor,
) -> tuple[Tensor, list[Tensor]]:
    q = gradient.neg()
    alphas = torch.jit.annotate(list[Tensor], [])
    count = len(dirs)
    for i in range(count - 1, -1, -1):
        alpha = steps[i].dot(q) * inverse_curvature[i]
        alphas.append(alpha)
        q.addcmul_(dirs[i], alpha, value=-1.0)
    direction = q.mul(diagonal)
    for i in range(count):
        beta = dirs[i].dot(direction) * inverse_curvature[i]
        direction.addcmul_(steps[i], alphas[count - 1 - i] - beta)
    return direction, alphas


class LBFGS(Optimizer):
    """Implements L-BFGS algorithm.

    Heavily inspired by `minFunc
    <https://www.cs.ubc.ca/~schmidtm/Software/minFunc.html>`_.

    .. warning::
        This optimizer doesn't support per-parameter options and parameter
        groups (there can be only one).

    .. warning::
        Right now all parameters have to be on a single device. This will be
        improved in the future.

    .. note::
        This is a very memory intensive optimizer (it requires additional
        ``param_bytes * (history_size + 1)`` bytes). If it doesn't fit in memory
        try reducing the history size, or use a different algorithm.

    Args:
        params (iterable): iterable of parameters to optimize. Parameters must be real.
        lr (float, optional): learning rate (default: 1)
        max_iter (int, optional): maximal number of iterations per optimization step
            (default: 20)
        max_eval (int, optional): maximal number of function evaluations per optimization
            step (default: max_iter * 1.25).
        tolerance_grad (float, optional): termination tolerance on first order optimality
            (default: 1e-7).
        tolerance_change (float, optional): termination tolerance on function
            value/parameter changes (default: 1e-9).
        history_size (int, optional): update history size (default: 100).
        line_search_fn (str, optional): either 'strong_wolfe' or None (default: None).
        device_closure (bool, optional): read back the scalar loss and gradient
            checks together. The closure returns a scalar tensor on the same
            device as the parameters (default: False).
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float | Tensor = 1,
        max_iter: int = 20,
        max_eval: int | None = None,
        tolerance_grad: float = 1e-07,
        tolerance_change: float = 1e-09,
        history_size: int = 100,
        line_search_fn: str | None = None,
        *,
        device_closure: bool = False,
    ) -> None:
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if max_eval is None:
            max_eval = max_iter * 5 // 4
        defaults = {
            "lr": lr,
            "max_iter": max_iter,
            "max_eval": max_eval,
            "tolerance_grad": tolerance_grad,
            "tolerance_change": tolerance_change,
            "history_size": history_size,
            "line_search_fn": line_search_fn,
        }
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("LBFGS doesn't support per-parameter options (parameter groups)")
        self._params = self.param_groups[0]["params"]
        self._numel_cache = None
        self._device_closure = device_closure

    def _numel(self):
        if self._numel_cache is None:
            self._numel_cache = sum(
                2 * p.numel() if torch.is_complex(p) else p.numel() for p in self._params
            )
        return self._numel_cache

    def _gather_flat_grad(self):
        views = []
        for p in self._params:
            if p.grad is None:
                view = p.new(p.numel()).zero_()
            elif p.grad.is_sparse:
                view = p.grad.to_dense().view(-1)
            else:
                view = p.grad.view(-1)
            if torch.is_complex(view):
                view = torch.view_as_real(view).view(-1)
            views.append(view)
        return torch.cat(views, 0)

    def _add_grad(self, step_size, update) -> None:
        step_size = _to_scalar(step_size)
        offset = 0
        for p in self._params:
            if torch.is_complex(p):
                p = torch.view_as_real(p)
            numel = p.numel()
            p.add_(update[offset : offset + numel].view_as(p), alpha=step_size)
            offset += numel
        if offset != self._numel():
            raise AssertionError(f"Expected offset {offset} to equal {self._numel()}")

    def _clone_param(self):
        return [p.clone(memory_format=torch.contiguous_format) for p in self._params]

    def _set_param(self, params_data) -> None:
        for p, pdata in zip(self._params, params_data, strict=True):
            p.copy_(pdata)

    def _evaluate_device_closure(self, closure, direction=None):
        loss = closure().detach()
        gradient = self._gather_flat_grad()
        finite = all_true(torch.isfinite(gradient)).to(loss.dtype)
        values = [loss, finite]
        slope = None
        if direction is not None:
            slope = gradient.dot(direction)
            values.append(slope)
        value, finite, *slopes = torch.stack(values).cpu().tolist()
        if not math.isfinite(value):
            raise NonFiniteTrial("nonfinite_global_loss_or_prediction")
        if not finite:
            raise NonFiniteTrial("nonfinite_reduced_gradient")
        return value, gradient, slope, slopes[0] if slopes else None

    def _directional_evaluate(self, closure, x, t, d):
        self._add_grad(t, d)
        try:
            if self._device_closure:
                return self._evaluate_device_closure(closure, d)
            loss = float(closure())
            flat_grad = self._gather_flat_grad()
            if not math.isfinite(loss) or not bool(all_true(torch.isfinite(flat_grad))):
                raise NonFiniteTrial("nonfinite_objective_or_gradient")
            slope = flat_grad.dot(d)
            return loss, flat_grad, slope, float(slope)
        except NonFiniteTrial as error:
            state = self.state[self._params[0]]
            state["_opt_invalid_trials"] = state.get("_opt_invalid_trials", 0) + 1
            reasons = state.setdefault("_opt_trial_failure_reasons", {})
            reasons[error.reason] = reasons.get(error.reason, 0) + 1
            return float("inf"), torch.zeros_like(d), d.new_zeros(()), 0.0
        finally:
            self._set_param(x)

    @torch.no_grad()
    def step(self, closure):
        """Perform a single optimization step.

        Args:
            closure (Callable): A closure that reevaluates the model
                and returns the loss.
        """
        if len(self.param_groups) != 1:
            raise AssertionError(
                f"Expected exactly one param_group, but got {len(self.param_groups)}"
            )
        closure = torch.enable_grad()(closure)
        group = self.param_groups[0]
        lr = _to_scalar(group["lr"])
        max_iter = group["max_iter"]
        max_eval = group["max_eval"]
        tolerance_grad = group["tolerance_grad"]
        tolerance_change = group["tolerance_change"]
        line_search_fn = group["line_search_fn"]
        history_size = group["history_size"]
        state = self.state[self._params[0]]
        state.setdefault("func_evals", 0)
        state.setdefault("n_iter", 0)
        state["_opt_line_searches"] = []
        state["_opt_invalid_trials"] = 0
        state["_opt_trial_failure_reasons"] = {}
        state["_taildiag_internal_exact_noop"] = False
        _internal_exact_noop = False
        if self._device_closure:
            loss, flat_grad, _, _ = self._evaluate_device_closure(closure)
            orig_loss = loss
        else:
            orig_loss = closure()
            loss = float(orig_loss)
            if not math.isfinite(loss):
                raise NonFiniteTrial("nonfinite_initial_loss")
            flat_grad = self._gather_flat_grad()
            if not bool(all_true(torch.isfinite(flat_grad))):
                raise NonFiniteTrial("nonfinite_initial_gradient")
        current_evals = 1
        state["func_evals"] += 1
        use_ascend_direction = (
            flat_grad.dtype == torch.float32
            and flat_grad.device.type == "flagos"
            and is_ascend_device(flat_grad.device)
            and os.environ.get("FLAGOS_OP_dot") == "ascend"
            and os.environ.get("FLAGOS_OP_addcmul_") == "ascend"
        )
        opt_cond = flat_grad.abs().max() <= tolerance_grad
        if opt_cond:
            state["_taildiag_final_loss"] = float(orig_loss)
            state["_taildiag_current_evals"] = current_evals
            state["_taildiag_stop_reason"] = "initial_opt_cond"
            return orig_loss
        d = state.get("d")
        t = state.get("t")
        old_dirs = state.get("old_dirs")
        old_stps = state.get("old_stps")
        ro = state.get("ro")
        H_diag = state.get("H_diag")
        prev_flat_grad = state.get("prev_flat_grad")
        prev_loss = state.get("prev_loss")
        n_iter = 0
        _taildiag_stop_reason = "unknown"
        while n_iter < max_iter:
            if current_evals >= max_eval:
                _taildiag_stop_reason = "max_eval"
                break
            n_iter += 1
            state["n_iter"] += 1
            if state["n_iter"] == 1:
                d = flat_grad.neg()
                old_dirs = []
                old_stps = []
                ro = []
                H_diag = 1
            else:
                y = flat_grad.sub(prev_flat_grad)
                s = d.mul(t)
                ys = y.dot(s)
                if ys > 1e-10:
                    if len(old_dirs) == history_size:
                        old_dirs.pop(0)
                        old_stps.pop(0)
                        ro.pop(0)
                    old_dirs.append(y)
                    old_stps.append(s)
                    ro.append(1.0 / ys)
                    H_diag = ys / y.dot(y)
                num_old = len(old_dirs)
                if "al" not in state:
                    state["al"] = [None] * history_size
                al = state["al"]
                if use_ascend_direction and isinstance(H_diag, Tensor):
                    d, reversed_alphas = _ascend_direction(
                        flat_grad, old_dirs, old_stps, ro, H_diag
                    )
                    al[:num_old] = reversed(reversed_alphas)
                else:
                    q = flat_grad.neg()
                    for i in range(num_old - 1, -1, -1):
                        al[i] = old_stps[i].dot(q) * ro[i]
                        q.add_(old_dirs[i] * -al[i])
                    d = r = torch.mul(q, H_diag)
                    for i in range(num_old):
                        be_i = old_dirs[i].dot(r) * ro[i]
                        r.add_(old_stps[i] * (al[i] - be_i))
            if self._device_closure:
                prev_flat_grad = flat_grad
            elif prev_flat_grad is None:
                prev_flat_grad = flat_grad.clone(memory_format=torch.contiguous_format)
            else:
                prev_flat_grad.copy_(flat_grad)
            prev_loss = loss
            if state["n_iter"] == 1:
                t = min(1.0, 1.0 / flat_grad.abs().sum()) * lr
            else:
                t = lr
            gtd = flat_grad.dot(d)
            direction_finite = all_true(torch.isfinite(d))
            direction_small = gtd > -tolerance_change
            curvature_bound = None
            if self._device_closure:
                values = torch.stack(
                    (
                        gtd,
                        direction_finite.to(gtd.dtype),
                        direction_small.to(gtd.dtype),
                        -_WOLFE_CURVATURE * gtd,
                    )
                )
                gtd_value, direction_finite, direction_small, curvature_bound = (
                    values.cpu().tolist()
                )
            else:
                gtd_value = float(gtd)
            if not direction_finite or not math.isfinite(gtd_value):
                raise NonFiniteTrial("nonfinite_search_direction")
            if direction_small:
                _taildiag_stop_reason = "directional_derivative"
                break
            ls_func_evals = 0
            if line_search_fn is not None:
                if line_search_fn != "strong_wolfe":
                    raise RuntimeError("only 'strong_wolfe' is supported")
                else:
                    x_init = self._clone_param()

                    def obj_func(x, t, d):
                        return self._directional_evaluate(closure, x, t, d)

                    remaining = max_eval - current_evals
                    trace = {
                        "remaining_function_budget": remaining,
                        "iteration_cap": 25,
                    }
                    loss, flat_grad, t, ls_func_evals = _strong_wolfe(
                        obj_func,
                        x_init,
                        t,
                        d,
                        loss,
                        flat_grad,
                        gtd,
                        max_ls=max(0, min(25, remaining - 1)),
                        trace=trace,
                        curvature_bound=curvature_bound,
                    )
                    state["_opt_line_searches"].append(trace)
                self._add_grad(t, d)
                opt_cond = flat_grad.abs().max() <= tolerance_grad
            else:
                self._add_grad(t, d)
                if n_iter != max_iter:
                    with torch.enable_grad():
                        if self._device_closure:
                            loss, flat_grad, _, _ = self._evaluate_device_closure(closure)
                        else:
                            loss = float(closure())
                            flat_grad = self._gather_flat_grad()
                    opt_cond = flat_grad.abs().max() <= tolerance_grad
                    ls_func_evals = 1
            current_evals += ls_func_evals
            state["func_evals"] += ls_func_evals
            if n_iter == max_iter:
                _taildiag_stop_reason = "max_iter"
                break
            if current_evals >= max_eval:
                _taildiag_stop_reason = "max_eval"
                break
            if opt_cond:
                _taildiag_stop_reason = "opt_cond"
                break
            if d.mul(t).abs().max() <= tolerance_change:
                if n_iter == 1 and line_search_fn == "strong_wolfe" and (loss == prev_loss):
                    _internal_exact_noop = all(
                        (
                            bool(all_true(_p.detach() == _x.detach()))
                            for _p, _x in zip(self._params, x_init, strict=True)
                        )
                    )
                _taildiag_stop_reason = "step_change"
                break
            if abs(loss - prev_loss) < tolerance_change:
                if n_iter == 1 and line_search_fn == "strong_wolfe" and (loss == prev_loss):
                    _internal_exact_noop = all(
                        (
                            bool(all_true(_p.detach() == _x.detach()))
                            for _p, _x in zip(self._params, x_init, strict=True)
                        )
                    )
                _taildiag_stop_reason = "loss_change"
                break
        state["d"] = d
        state["t"] = t
        state["old_dirs"] = old_dirs
        state["old_stps"] = old_stps
        state["ro"] = ro
        state["H_diag"] = H_diag
        state["prev_flat_grad"] = prev_flat_grad
        state["prev_loss"] = prev_loss
        state["_taildiag_final_loss"] = float(loss)
        state["_taildiag_current_evals"] = current_evals
        state["_taildiag_stop_reason"] = _taildiag_stop_reason
        state["_taildiag_internal_exact_noop"] = bool(_internal_exact_noop)
        return orig_loss
