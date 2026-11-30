"""MPO-only SWSSB interval with an analytic one-walker reference on the ring."""
import argparse
import json
from pathlib import Path

import numpy as np

from factor_tdvp.tangent_solver import tn
from .physical_mpo import MPOCheckpoint, davidson_interval
from .swssb import make_swssb


def one_walker(weights):
    """Diagonal MPO with a specified weight for the configuration occupied at j."""
    n = len(weights)
    state = tn.MPS(n, max_bond=2)
    state.tensors = []
    for j, weight in enumerate(weights):
        core = np.zeros((2, 4, 2))
        core[:, 0, :] = np.eye(2)
        core[0, 3, 1] = weight
        if j == 0:
            core = core[:1]
        if j == n - 1:
            core = core[:, :, -1:]
        state.tensors.append(core)
    state.center = n - 1
    return state


def check(n=8, dt=.25):
    model = make_swssb(n, 0.)
    p = np.full(n, 1. / n)
    p[[0, -1]] += [-model.kick/n, model.kick/n]
    initial = MPOCheckpoint(0., one_walker(p), one_walker(np.sqrt(p)), one_walker(p**.25))
    # At alpha=0 the only noise on a single walker is a unit-rate hop to
    # the preceding site. Its Fourier multiplier gives an independent score.
    rates = np.exp(2j * np.pi * np.arange(n) / n) - 1
    exact = np.fft.ifft(np.fft.fft(p) * np.exp(dt * rates)).real
    physical = dict(bond=4, rtol=1e-8, max_trials=48)
    solver = dict(work_bond=4, space=5, maxiter=30, rtol=1e-8)
    final, audit = davidson_interval(initial, model.mpo_rhs, dt, 4, physical_options=physical,
                                     solver_options=solver, density_tolerance=1e-7,
                                     witness_tolerance=1e-7)
    row = dict(model="swssb", alpha=0., kick=model.kick, n=n, dt=dt, status=audit["status"],
               reached=final.time, physical_options=physical, solver_options=solver,
               physical_attempts=audit["physical"]["history"], trace_error=audit["physical"]["trace_error"])
    if row["status"] == "accepted":
        row.update(physical_target_error=tn.distance(final.density, one_walker(exact)),
                   cp_error=tn.distance(final.root, one_walker(np.sqrt(exact))),
                   density_residuals=audit["predictor"]["density_residuals"],
                   force_status=[s["status"] for s in audit["predictor"]["solves"]],
                   witness_distance=audit["witness"]["witness_distance"],
                   positivity_within_tolerance=audit["positivity_within_tolerance"])
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        json.dump(check(), out, indent=2, allow_nan=False)
        out.write("\n")
