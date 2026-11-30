# Algorithm I with an MPO force

`davidson_force_mpo(X, R, ...)` refines the ambient force before the two-site TDVP projection. The three-model benchmark grid also has a finite-chain matrix implementation that divides residual entries directly by $X_{ii}+X_{jj}$ and removes the kernel-kernel block using rank-revealing QR. The MPO implementation approximates the same Jacobi division with tensor contractions and audits the full Sylvester residual at each update.

Let $D=\mathrm{diag}(X)$, and let $J(V)=DV+VD$. In the computational matrix-unit basis, $J$ is exactly the diagonal of the Sylvester operator. For $m$ polynomial terms and $s\geq 2\max_i |D_{ii}|$, the unnormalized expansion is

$$
p=\sum_{k=0}^{m-1}(I-J/s)^k r,\qquad r=R-XF-FX.
$$

One can compute the recurrence with the diagonal MPO formed by zeroing the two off-diagonal physical components at each site of $X$. The code bounds $s$ using the smaller of a Frobenius bound and a backwards triangle bound over the diagonal cores, including a factor of two. For positive $D$, an eigencomponent with Jacobi value $d>0$ receives a weight $s[1-(1-d/s)^m]/d$. Small or vanishing $d$ has a bounded weight of at most $m$. An exactly zero scale uses the raw residual. For indefinite $X$ the polynomial is a search heuristic and the original residual decides progress.

When $X$ has a kernel, the computational diagonal can mix its range and kernel. The Sylvester residual cannot see a force component supported on two kernel indices. With `range_preserving=True` the proposed direction is $S_X p_m(J)^2 r$, where $S_X(V)=XV+VX$ and $p_m$ is the polynomial above. For diagonal $X$, dividing out a common scalar makes this an approximation of the same inverse. For a general Hermitian $X$, the final $S_X$ places each proposal in the range of the actual Sylvester operator before MPO rounding. Bond truncation can reintroduce a kernel component. This option requires two polynomial applications and an extra Sylvester application per expansion. `precondition=False` selects the raw-residual Krylov search.

Each step reorthogonalizes the proposed direction twice and rounds it to the work bond. A common-prefix QR sweep contracts the exact operator images into a small rectangular least-squares problem. The solver rounds the fitted force and measures its ambient residual from fresh products. On a restart it retains the best actual force and expands from its residual. The default work bond is 16, restart size 8, maximum iteration count 60, and polynomial length 4. The comparison grid below uses 40 iterations. Increasing these controls costs time and memory. At fixed work bond $w$, coefficient bond $c$ and restart size $k$, the temporary image bond is at most $2cw$. The QR panel has at most $4(2kcw+r)^2$ entries for target bond $r$ within the block, so costs are polynomial in these quantities and linear in chain length per sweep. The audited residual includes force truncation. On a singular coefficient, the MPO search may return a force with a kernel-kernel component. On singular inputs `stationary_unresolved` reports a large actual residual together with a small normal residual. Incompatible forcing and working precision can both contribute.

`davidson_step_mpo(X, rhs_mpo, dt, chi, target)` evaluates two midpoint forces at their current states. It optionally improves the interval force by solving with right-hand side $(\rho_{\rm target}-X^2)/dt$, backtracking and measuring the post-retraction density defect. The supplied target is an independently propagated physical density MPO. `davidson_witness_mpo(X, H, chi)` then fits the witness at the fixed endpoint. Every accepted witness update decreases $\|X-HH^\dagger\|_F$.

The three-model check uses a dense finite-channel seed and independently propagated density for testing. Every force, TDVP update, endpoint correction and witness fit runs on MPOs. The error is the Frobenius distance to the independent model root. Each row records all force status flags and relative residuals, endpoint density errors before and after corrections, and witness distances. Regenerate the rows from the repository root.

```sh
VECLIB_MAXIMUM_THREADS=1 python3 -m transition_tdvp.davidson_mpo_check transition_tdvp/results/davidson_mpo.jsonl
```

For four spins, the S120 step from $t=0.02$ to $0.03$ gave a CP error of $1.24\times10^{-7}$ with raw residuals and $1.55\times10^{-10}$ with plain Jacobi. Force residual checks still flagged iterations in both runs. The SWSSB step at $\alpha=0.44$ from 0 to 0.1 gave $1.62\times10^{-8}$ for either choice. In the open fermion chain the initial dark block is independently measured with the spectral projector of the actual finite-channel root.

| Four-site open fermion step | Raw residual CP error | Plain Jacobi CP error | Range-preserving CP error |
| --- | ---: | ---: | ---: |
| 0.02 to 0.03 | 1.22e-11 | 1.86e-5 | 2.18e-5 |
| 0.4 to 0.5 | 6.80e-11 | 2.64e-4 | 6.81e-11 |

At the later start the range-preserving solve placed only $6.3\times10^{-15}$ of the first force's Frobenius norm in the dark block and passed every force check. At the earlier start the same block had norm $1.5\times10^{-14}$, but all five force solves hit the 40-iteration limit. Removing the kernel component resolved one source of error. The raw-residual search converged within the same budget at both starts.

[Measured runs](results/davidson_mpo.jsonl) · [MPO implementation](davidson_mpo.py) · [Regression tests](tests/test_davidson_mpo.py)

## Independent physical propagation

`physical_mpo.davidson_interval` advances a checkpoint containing the physical density, root, witness and time using a generator callback on MPOs. It computes the physical target by Hermitian TT-rounded RK4. Comparing a full step with two half steps supplies the time-error estimate. The integrator also measures the Frobenius movement of every TT rounding and the trace drift. The accepted endpoint uses the two half steps. When the physical attempt budget is exhausted or the endpoint density defect exceeds its tolerance, the interval returns the previous checkpoint and numerical diagnostics. The witness tolerance labels the positivity diagnostic and does not affect the checkpoint or the root. Each RHS must admit polynomial-bond MPO contraction for polynomial cost.

These checks estimate local errors. RK4 and bond truncation can create negative density eigenvalues. Hermiticity and a trace near unity alone cannot establish positivity. The reported root-density residual measures agreement with this numerical target.

An eight-site SWSSB control uses the single-walker sector at $\alpha=0$. A local kick moves probability from site 0 to its neighbor. The initial physical density, root and witness have explicit bond-two representations. The exact endpoint follows from Fourier evolution of a directed walker on the ring. With bond four and $\Delta t=0.25$, the measured physical target error was $4.99\times10^{-10}$, the root error was $7.03\times10^{-10}$ and the witness distance was $7.93\times10^{-10}$. A regression disables dense chain export and the model’s dense evolution/reference callbacks throughout this check. [Numerical record](results/physical_mpo.json) · [Interval implementation](physical_mpo.py)

```sh
VECLIB_MAXIMUM_THREADS=1 python3 -m transition_tdvp.physical_mpo_check transition_tdvp/results/physical_mpo.json
```
