# Reproduce the transition tests

Run from the root of the repository on the research branch. It builds on the existing Galerkin tangent frame at commit `23fbd4c`. The upstream Method A overview has the same Git blob as the copy on this branch. The measurements were generated with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4 on arm64 macOS. Pytest 8.4.2 was used for validation. Low-rank SVD choices and the onset of a sign change can depend on the numerical library near a degeneracy.

## Use the solvers

The finite-chain driver below starts at the pure input, detects kernel forcing, and takes the first interval as a finite-channel bridge. The returned history includes force residuals, iteration-limit flags, endpoint force refinements and witness distances. The small-system driver continues through finite flagged updates to measure their effects.

```python
from transition_tdvp.coherent import make_fermion
from transition_tdvp.evolution import Settings, evolve

model = make_fermion(4)
for method in ("A", "I", "II"):
    root, history = evolve(model, [0., .001, .002, .003],
                           Settings(method, chi=16, rtol=1e-7, maxiter=240))
    print(method, history[-1]["time"], history[-1]["witness"])
```

For MPO inputs, II uses `projected_midpoint(X, model.mpo_rhs, dt, chi)` followed by `projected_witness(X_new, H, chi)`. I's `physical_mpo.davidson_interval` carries the independent density, root, witness and time together. It estimates the density-propagation error by step doubling. The witness distance only labels proximity to the positive cone. General singular startup still requires a finite-channel seed or a model-specific opening direction. An eight-site check starts, evolves and scores entirely in MPO form. [MPO backend and limitations](mpo_davidson.md) · [MPO example](physical_mpo_check.py)

## Run the experiments

The example commands write separate reproduction outputs. Compare numerics with the committed results directory. Wall time is per run and depends on the host and concurrent workers. The table and discussion use measured accuracy and counts of solver iterations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=run_outputs/transition_tdvp
mkdir -p "$out"
python3 -m pytest -q transition_tdvp galerkin_sylvester_tdvp/tests/test_frame.py galerkin_sylvester_tdvp/tests/test_solver.py

for group in swssb coherent onset swssb_size swssb_size_controls
do
  python3 -m transition_tdvp.benchmarks "$group" "$out/$group.jsonl" --workers 2
done
python3 -m transition_tdvp.swssb_relaxation "$out/swssb_relaxation.jsonl" --workers 2
python3 -m transition_tdvp.swssb_relaxation "$out/swssb_relaxation_controls.jsonl" --workers 2 --controls
python3 -m transition_tdvp.coherent_sizes "$out/coherent_size.jsonl"
python3 -m transition_tdvp.auxiliary_spin_runs "$out/auxiliary_spin.jsonl"
python3 -m transition_tdvp.continuous "$out/continuous.jsonl"
python3 -m transition_tdvp.continuous_controls "$out/continuous_controls.jsonl" --workers 2
python3 -m transition_tdvp.davidson_mpo_check "$out/davidson_mpo.jsonl"
python3 -m transition_tdvp.physical_mpo_check "$out/physical_mpo.json"
python3 -m transition_tdvp.swssb_stationary_scan --output "$out/swssb_stationary.csv"
python3 -m transition_tdvp.coherent_reference "$out/coherent_reference.csv"
python3 -m transition_tdvp.plot_results
```

The plotting command uses the committed result files and writes the figure beside them. The primary grids vary bond, physical step size, solver tolerance and iteration budget. The single-seed continuous runs use a geometric physical-time mesh from 0.001 to 0.5. Each isolated positive-time window instead starts with a fresh seed from the common input. Native spin sizes count qubits. Each complete cell contains one physical and one auxiliary qubit. For S120 the reference is an interval of the infinite chain. The open-chain fermion size runs and the separate infinite-chain CMI references have different boundaries.

## Interpret the numerical records

- `cp_error` is the Frobenius distance to the independent positive root. `density_error` compares the represented physical state to the independent density. `negative_root_norm` measures the Frobenius norm of the negative part of the Hermitian component of the actual stored amplitude.
- `chi_error_floor` is the maximum omitted Schmidt-tail norm across cuts at the stored bond cap. A zero tail is compatible with time error, Sylvester-solve error, or choosing an incorrect root.
- `observed.cmi` and `reference.cmi` are in nats. Width keys are strings. The SWSSB widths count sites on each side of the center with the entire complement retained. The coherent models use single-site or single-cell ends and a centered buffer.
- `history[].force` contains the original stage diagnostics and any averaged-force corrections. In I, `null_forcing` measures incompatible source in a numerical kernel. In II, `projected_residual` and `full_residual` distinguish convergence of the reduced problem from fidelity to the ambient equation. A’s direct force backend reports null forcing and polar-branch discrepancy. Its iterative flags count is always zero.
- `endpoint_density_defects` contains the measured density error against I’s independently propagated numerical target before and after each accepted correction. `witness_distance` is the measured upper bound on the negative-part norm. Witness fit convergence and actual root error are independently recorded.
- A missed residual tolerance and a physically inaccurate endpoint are separate outcomes. The unbridged comparisons record deliberate failures. Timing profiles include witness work for I and II, and independent density evolution for I. They do not constitute a matched-runtime scaling study. [Measurement files](results/)
