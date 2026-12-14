# Adapted from open-complex-hw b711ca7 for standalone OC2 inference.
"""Use actual accepted-state values while preserving optimizer.step's API."""

import math

import torch

from .numerics import InvalidCandidate, NonFiniteTrial


def run_phase(optimizer, params, gradient_closure, value_closure, *, outer, rtol, diagnostics):

    def value():
        result = value_closure()
        v = float(result.detach() if torch.is_tensor(result) else result)
        if not math.isfinite(v):
            raise NonFiniteTrial("nonfinite_current_parameter_loss")
        return v

    def snapshot():
        return [p.detach().clone() for p in params]

    def restore(saved):
        with torch.no_grad():
            for p, x in zip(params, saved, strict=True):
                p.copy_(x)

    try:
        initial = value()
    except NonFiniteTrial as error:
        raise InvalidCandidate(
            "invalid_initial_refinement_state",
            {"reason": error.reason, "details": error.diagnostics},
        ) from error
    best_value = initial
    best = snapshot()
    previous = initial
    steps = []
    exit_reason = "outer_cap"
    for index in range(outer):
        try:
            returned_value = optimizer.step(gradient_closure)
            returned = float(
                returned_value.detach() if torch.is_tensor(returned_value) else returned_value
            )
            actual = value()
        except NonFiniteTrial as error:
            restore(best)
            optimizer.state.clear()
            exit_reason = "numerical_rollback"
            diagnostics["rollback"] = {
                "reason": error.reason,
                "details": error.diagnostics,
                "outer_index": index,
            }
            break
        state = optimizer.state[params[0]]
        searches = state.get("_opt_line_searches", [])
        steps.append(
            {
                "outer_index": index,
                "returned_orig_loss": returned,
                "accepted_parameter_loss": actual,
                "optimizer_stop_reason": state.get("_taildiag_stop_reason"),
                "iterations_cumulative": int(state.get("n_iter", 0)),
                "function_evaluations_cumulative": int(state.get("func_evals", 0)),
                "invalid_trial_count": state.get("_opt_invalid_trials", 0),
                "invalid_trial_reasons": dict(state.get("_opt_trial_failure_reasons", {})),
                "line_searches": len(searches),
                "max_line_search_evaluations": max(
                    (x["function_evaluations"] for x in searches), default=0
                ),
                "line_search_budget_exits": sum(
                    x["exit_reason"] == "line_search_budget" for x in searches
                ),
                "longest_line_searches": sorted(
                    searches, key=lambda x: x["function_evaluations"], reverse=True
                )[:4],
            }
        )
        if actual < best_value:
            best_value = actual
            best = snapshot()
        if rtol > 0 and abs(previous - actual) <= rtol * max(abs(previous), 1e-12):
            exit_reason = "actual_loss_plateau"
            break
        previous = actual
    restore(best)
    try:
        final = value()
    except NonFiniteTrial as error:
        raise InvalidCandidate("restored_best_state_not_valid", {"reason": error.reason}) from error
    diagnostics.update(
        initial_parameter_loss=initial,
        steps=steps,
        exit_reason=exit_reason,
        best_visited_parameter_loss=best_value,
        final_parameter_loss=final,
    )
    return final
