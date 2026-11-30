"""Retractions, force correction, and the matched finite-chain experiments."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from factor_tdvp.baseline import _legacy_module
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, mpo, tn
from cp_accuracy_refinement import hermitian_round
from .davidson import davidson_force, fit_witness, herm
from .projected import projected_force, projected_witness


def psd_root(a):
    """Principal root at density resolution; only for initialization and scoring."""
    values, vectors = np.linalg.eigh(herm(a))
    floor = 4 * np.finfo(float).eps * max(abs(values))
    if values[0] < -max(1e-12, floor):
        raise ValueError("Input to the finite-channel root has a negative eigenvalue")
    return (vectors * np.sqrt(np.where(values > floor, values, 0.))) @ vectors.conj().T


def advance_density(model, rho, dt):
    """Independent physical path via adaptive ODE integration, without model.reference."""
    if dt == 0:
        return rho.copy()
    shape = rho.shape
    sol = solve_ivp(lambda _, v: model.rhs(v.reshape(shape)).ravel(), (0., dt),
                    rho.ravel(), method="DOP853", atol=2e-15, rtol=2e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    return herm(sol.y[:, -1].reshape(shape))


def retracted(x, chi, normalize=False):
    return hermitian_round(x, chi, normalize=normalize)


def projected_midpoint(x, rhs_mpo, dt, chi, *, rtol=1e-8, maxiter=80, on_stage=None):
    """One MPO-only Method II step. rhs_mpo acts on a density MPO."""
    if not np.isfinite(dt) or dt <= 0 or not isinstance(chi, (int, np.integer)) or chi < 1:
        raise ValueError("expected a positive step and a positive integer state bond")

    def stage(root):
        # Exact products reduced to their available ranks before constructing
        # the local generator's larger MPO. No dense density is needed here.
        square = mpo.multiply(root, root)
        square = tn.compress(square, square.bond_dimension())[0]
        rhs = rhs_mpo(square)
        rhs = tn.compress(rhs, rhs.bond_dimension())[0]
        force, audit = projected_force(root, rhs, rtol=rtol, maxiter=maxiter)
        if on_stage is not None:
            on_stage(root, audit)
        return force, audit
    k1, a = stage(x)
    mid = retracted(tn.add(x, k1, beta=.5 * dt), chi, True)
    k2, b = stage(mid)
    out = retracted(tn.add(x, k2, beta=dt), chi, True)
    return out, [a, b]


class _DensityAction:
    """Column-vector convention of the repository's Method A force provider."""
    def __init__(self, model):
        self.model = model

    def __matmul__(self, vector):
        dim = 2**self.model.n
        return self.model.rhs(vector.reshape((dim, dim), order="F")).ravel(order="F")


def method_a_step(model, x, dt, chi):
    legacy = _legacy_module()
    backend = legacy.DenseForce(x.n, _DensityAction(model), clock="physical")
    out, info = legacy.tn.midpoint_step(x, 0., dt, backend, chi,
                                        retract=legacy.polar_retractor(x.n, chi), mode="two")
    return out, [info["force1"], info["force2"]]


def davidson_step(model, x, dt, chi, target, *, rtol, maxiter, corrections=3, precondition=True):
    """Refine the two midpoint forces and then the interval-averaged force.

    target is an independently advanced physical density. An endpoint update
    contributes dt*delta_F to X and uses the post-retraction density residual.
    """
    solves = []
    def force(_, root):
        a = matrix(root)
        f, info = davidson_force(a, model.rhs(a @ a), rtol=rtol, maxiter=maxiter,
                                 precondition=precondition)
        solves.append(info)
        return matrix_to_mpo(f, root.n), info
    def retract(raw):
        return retracted(raw, chi, True), {}
    out, _ = tn.midpoint_step(x, 0., dt, force, chi, retract=retract, mode="two")
    a = matrix(out)
    defect = target - a @ a
    norms = [float(np.linalg.norm(defect))]
    for _ in range(corrections):
        if norms[-1] <= max(1e-12, rtol * np.linalg.norm(target)):
            break
        update, info = davidson_force(a, herm(defect / dt), rtol=rtol, maxiter=maxiter,
                                     precondition=precondition)
        solves.append(info)
        direction = tn.tangent_project_two(out, matrix_to_mpo(update, x.n))
        for length in (1., .5, .25, .125, .0625):
            trial = retracted(tn.add(out, direction, beta=length * dt), chi, True)
            b = matrix(trial)
            r = target - b @ b
            size = float(np.linalg.norm(r))
            if size < norms[-1] * (1 - 1e-12):
                a, out, defect = b, trial, r
                norms.append(size)
                break
        else:
            break
    return out, solves, norms


@dataclass(frozen=True)
class Settings:
    method: str
    chi: int
    rtol: float = 1e-7
    maxiter: int = 100
    witness_steps: int = 3
    corrections: int = 3
    precondition: bool = True

    def __post_init__(self):
        if self.method not in ("A", "I", "II") or not 0 < self.rtol < 1:
            raise ValueError("invalid method or relative tolerance")
        counts = (self.chi, self.maxiter, self.witness_steps, self.corrections)
        if any(not isinstance(k, (int, np.integer)) for k in counts):
            raise ValueError("bond and solver budgets must be integers")
        if min(self.chi, self.maxiter) < 1 or min(self.witness_steps, self.corrections) < 0:
            raise ValueError("invalid bond or solver budget")


def evolve(model, times, settings, on_step=None, *, bridge=True):
    """Benchmark driver with a shared, independent finite-channel startup.

    At t=0 an occupied kernel block of L(rho) triggers a bridge across the
    first interval. bridge=False exposes the underlying singular force for
    diagnostics. A positive first time always requests a finite seed there.
    Inexact force solves and witness fits remain visible in the step history.
    """
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] < 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("provide a finite, increasing grid with at least two times")
    cfg = settings
    rho0 = model.initial_density
    opening = None
    if times[0] == 0 and bridge:
        eigenvalues, basis = np.linalg.eigh(herm(rho0))
        kernel = basis[:, eigenvalues <= 4 * np.finfo(float).eps * max(abs(eigenvalues))]
        if kernel.shape[1]:
            derivative = model.rhs(rho0)
            size = float(np.linalg.norm(kernel.conj().T @ derivative @ kernel))
            if size > 64 * len(rho0) * np.finfo(float).eps * np.linalg.norm(derivative):
                opening = size
                times = times[1:]
    physical = advance_density(model, rho0, times[0])
    initial = psd_root(physical)
    x = retracted(matrix_to_mpo(initial, model.n), cfg.chi, True)
    h = retracted(matrix_to_mpo(psd_root(initial), model.n), cfg.chi) if cfg.method != "A" else None
    steps = []
    if opening is not None:
        info = dict(time=float(times[0]), startup="finite_channel_root", null_forcing=opening,
                    solves=[], correction_residuals=[], witness={})
        if h is not None:
            info["witness"]["witness_distance"] = tn.distance(x, mpo.multiply(h, mpo.adjoint(h)))
        steps.append(info)
        if on_step is not None:
            on_step(x, info)
    for j, dt in enumerate(np.diff(times)):
        witness, residuals = {}, []
        if cfg.method == "A":
            x, solves = method_a_step(model, x, dt, cfg.chi)
        elif cfg.method == "I":
            physical = advance_density(model, physical, dt)
            x, solves, residuals = davidson_step(model, x, dt, cfg.chi, physical,
                rtol=cfg.rtol, maxiter=cfg.maxiter, corrections=cfg.corrections,
                precondition=cfg.precondition)
            def factor_retraction(a):
                return matrix(retracted(matrix_to_mpo(a, model.n), cfg.chi))
            hd, witness = fit_witness(matrix(x), matrix(h), factor_retraction, rtol=cfg.rtol,
                                      maxiter=cfg.maxiter, updates=cfg.witness_steps)
            h = matrix_to_mpo(hd, model.n)
        else:
            x, solves = projected_midpoint(x, model.mpo_rhs, dt, cfg.chi,
                                           rtol=cfg.rtol, maxiter=cfg.maxiter)
            h, witness = projected_witness(x, h, cfg.chi, rtol=cfg.rtol, maxiter=cfg.maxiter,
                                           max_newton=cfg.witness_steps)
        info = dict(time=float(times[j+1]), solves=solves, witness=witness,
                    correction_residuals=residuals)
        steps.append(info)
        if on_step is not None:
            on_step(x, info)
    return x, steps
