"""Independent Hermitian density-MPO propagation for Algorithm I endpoints."""
from dataclasses import dataclass

import numpy as np

from factor_tdvp.tangent_solver import mpo, tn
from cp_accuracy_refinement import hermitian_round
from .davidson_mpo import _sum, davidson_step_mpo, davidson_witness_mpo
from .projected import _check_hermitian


def _rk4(density, rhs_mpo, step, bond):
    """Classical RK4, measuring the actual Frobenius change at every TT rounding."""
    state_moves, derivative_moves = [], []

    def rounded(value, moves):
        compressed = hermitian_round(value, bond)
        moves.append(tn.distance(value, compressed))
        return compressed

    def derivative(state):
        return rounded(rhs_mpo(state), derivative_moves)

    k1 = derivative(density)
    k2 = derivative(rounded(tn.add(density, k1, beta=step / 2), state_moves))
    k3 = derivative(rounded(tn.add(density, k2, beta=step / 2), state_moves))
    k4 = derivative(rounded(tn.add(density, k3, beta=step), state_moves))
    result = rounded(_sum([(1., density), (step/6, k1), (step/3, k2),
                           (step/3, k3), (step/6, k4)]), state_moves)
    # Derivatives have units of density/time. This indicator charges their
    # rounding in density units. It does not propagate errors through L.
    rounding = sum(state_moves) + step * max(derivative_moves)
    return result, rounding


def advance_density_mpo(density, rhs_mpo, dt, *, bond=16, rtol=1e-6, atol=1e-12, max_trials=32):
    """Advance an autonomous Lindblad path with RK4 step doubling at a fixed bond.

    Accept the two-half-step density after checking a local time-error
    estimate, the measured rounding moves and trace drift. On exhaustion,
    return the last accepted partial state with its elapsed time. The method
    neither preserves positivity by construction nor gives a global bound.
    """
    if (not np.isfinite([dt, rtol, atol]).all() or dt <= 0 or not 0 < rtol < 1 or atol < 0
            or any(int(i) != i or i < 1 for i in (bond, max_trials))):
        raise ValueError("Invalid physical time, tolerance, bond or trial budget")
    initial_norm = _check_hermitian(density)
    if abs(mpo.trace(density) - 1.) > max(atol, rtol):
        raise ValueError("Independent physical input must have unit trace within tolerance")
    current, elapsed, h, accepted = density, 0., dt, 0
    history = []
    for _ in range(max_trials):
        remaining = dt - elapsed
        h = min(h, remaining)
        full, coarse_round = _rk4(current, rhs_mpo, h, bond)
        half, first_round = _rk4(current, rhs_mpo, h / 2, bond)
        fine, second_round = _rk4(half, rhs_mpo, h / 2, bond)
        temporal = tn.distance(fine, full) / 15
        rounding = first_round + second_round
        allowance = (atol + rtol * max(initial_norm, tn.norm(fine))) * (h / dt)
        trace_move = abs(mpo.trace(fine) - mpo.trace(current))
        passed = max(temporal, rounding, coarse_round, trace_move) <= allowance
        history.append(dict(start=elapsed, step=h, time_estimate=temporal, fine_rounding=rounding,
                            coarse_rounding=coarse_round, trace_change=float(trace_move),
                            allowance=allowance, accepted=bool(passed)))
        if passed:
            current, elapsed, accepted = fine, dt if h == remaining else elapsed + h, accepted + 1
            if elapsed >= dt:
                break
            h *= 2
        else:
            h /= 2
            if h <= np.finfo(float).eps * dt:
                break
    return current, dict(status="reached" if elapsed >= dt else "physical_budget_exhausted",
                         elapsed=elapsed, accepted_steps=accepted, attempts=len(history),
                         trace_error=float(abs(mpo.trace(current) - 1.)), history=history)


@dataclass(frozen=True)
class MPOCheckpoint:
    time: float
    density: object
    root: object
    witness: object


def davidson_interval(checkpoint, rhs_mpo, dt, chi, *, physical_options=None, solver_options=None,
                      corrections=3, witness_updates=4, density_tolerance=1e-5,
                      witness_tolerance=1e-5):
    """Advance density, root and witness together or return the input checkpoint.

    Acceptance uses the independent physical path and the endpoint density
    defect. The witness tolerance labels the positivity diagnostic only.
    """
    if (not np.isfinite([checkpoint.time, density_tolerance, witness_tolerance]).all()
            or min(density_tolerance, witness_tolerance) < 0):
        raise ValueError("Invalid checkpoint time or endpoint accuracy limits")
    target, audit = advance_density_mpo(checkpoint.density, rhs_mpo, dt, **(physical_options or {}))
    info = dict(status=audit["status"], physical=audit)
    if audit["status"] != "reached":
        return checkpoint, info
    opts = solver_options or {}
    x, predictor = davidson_step_mpo(checkpoint.root, rhs_mpo, dt, chi, target,
                                     corrections=corrections, **opts)
    h, witness = davidson_witness_mpo(x, checkpoint.witness, chi, updates=witness_updates, **opts)
    info.update(predictor=predictor, witness=witness,
                positivity_within_tolerance=bool(witness["witness_distance"] <= witness_tolerance))
    if predictor["density_residuals"][-1] <= density_tolerance:
        info["status"] = "accepted"
        return MPOCheckpoint(checkpoint.time + dt, target, x, h), info
    info["status"] = "endpoint_unresolved"
    return checkpoint, info
