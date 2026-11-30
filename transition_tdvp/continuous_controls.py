"""Unpreconditioned force-budget controls for the four-site S120 branch crossing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .benchmarks import get_model, score
from .evolution import (advance_density, matrix, matrix_to_mpo, projected_midpoint,
                        projected_witness, psd_root, retracted)


def control(options):
    maxiter, rtol = options
    model = get_model("s120", 4, None)
    chi, steps = 16, 48
    times = np.geomspace(.001, .5, steps+1)
    seed = psd_root(advance_density(model, model.initial_density, times[0]))
    x = retracted(matrix_to_mpo(seed, model.n), chi, True)
    h = retracted(matrix_to_mpo(psd_root(seed), model.n), chi)
    checkpoints = []

    def diagnostics(t, x, h):
        a, factor = matrix(x), matrix(h)
        s = score(model, t, a, chi)
        e, v = np.linalg.eigh((a+a.conj().T)/2)
        principal = psd_root(model.reference(t))
        return dict(time=t, root_min=float(e[0]), true_root_min=float(np.linalg.eigvalsh(principal)[0]),
                    root_negative_norm=s["negative_root_norm"], cp_error=s["cp_error"],
                    absolute_root_error=float(np.linalg.norm((v*abs(e)) @ v.conj().T-principal)),
                    density_error=s["density_error"], cmi_error_max=s["cmi_error_max"],
                    witness_distance=float(np.linalg.norm(a-factor @ factor.conj().T)))

    for i, dt in enumerate(np.diff(times)):
        stages = []
        def observe(root, force_info):
            # The witness belongs to the preceding accepted state until the
            # endpoint fit. A midpoint distance therefore uses a lagged factor.
            t = times[i] if not stages else times[i] + dt/2
            sample = diagnostics(t, root, h)
            sample["witness_time"] = times[i]
            sample["force"] = force_info
            stages.append(sample)

        x, _ = projected_midpoint(x, model.mpo_rhs, dt, chi, rtol=rtol,
                                   maxiter=maxiter, on_stage=observe)
        h, audit = projected_witness(x, h, chi, rtol=rtol, maxiter=maxiter, max_newton=3)
        end = diagnostics(times[i+1], x, h)
        end["witness_status"] = audit["status"]
        end["witness_force_status"] = [s["status"] for s in audit["linear_solves"]]
        checkpoints.append(dict(stages=stages, endpoint=end))
    return dict(model="s120", method="II", n=4, chi=chi, steps=steps, start=.001, stop=.5,
                maxiter=maxiter, rtol=rtol, witness_steps=3, checkpoints=checkpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("w") as stream:
        for result in pool.map(control, ((100,1e-7), (240,1e-7), (800,1e-9))):
            stream.write(json.dumps(result, allow_nan=False)+"\n")
            stream.flush()


if __name__ == "__main__":
    main()
