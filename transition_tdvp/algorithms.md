# Evolving the root and monitoring its sign

Let $X=\sqrt{\rho}$, $R=\mathcal L(X^2)$ and $S_C(V)=CV+VC$. Vectorizing operators in site order pairs each spin with its reference, giving local dimension four. The common physical-time integration rule uses an explicit midpoint and a two-site variation space that permits bond growth. The state bond is $\chi$.

## Method A and rank opening

Differentiating the positive square root on a smooth segment gives $S_X(F)=R$. The original implementation obtains the ambient force using the singular spectrum of the current amplitude, projects it onto two-site variations, removes the radial component, integrates, and splits the result by SVD. Our baseline calls the repository’s original dense force provider, midpoint routine and polar retractor. The latter normalizes, takes the positive polar factor and recompresses. The separate full-rank positive-witness extension in the source can correct the candidate through a fitted factor and may require an inverse-density bound. The baseline comparisons in this branch use the original root TDVP. [Method A, pinned upstream](https://github.com/yijian-physics/canonical-purification-dynamics/blob/4af4c9f9d9f5dbc03e896508592563abb2a74839/two_ways_to_evolve_canonical_purification.md) · [Original numerical implementation](../cp_tdvp/cp_tdvp_evolution.py)

If $P_0$ is the kernel projector, then $P_0S_X(F)P_0=0$ for every finite $F$. A nonzero $B=P_0RP_0$ gives an opening increment of order $\sqrt{\Delta t}\sqrt B$. At zero starting time the finite-chain driver detects this obstruction and spends the first interval advancing the physical density under the specified generator before taking its positive root. A positive starting time requests this finite-channel seed directly from the original input. For a protected kernel with $B=0$, evolution proceeds on the compatible sector. The finite benchmark uses a high-accuracy density ODE and an eigensolver at startup. Eigenvalues at density roundoff are removed. Scoring functions and exact future roots are independent of this preparation. The experiment with the bridge disabled explicitly tests the singular equation.

## I. Davidson force refinement

Davidson expands a search space with a diagonally preconditioned residual and solves a small problem in the expanded space. For a Sylvester linear equation the shift is fixed at zero. In the computational matrix-unit basis the exact operator diagonal is $D_{ij}=X_{ii}+X_{jj}$. [Davidson, J. Comput. Phys. 17, 87–94 (1975)](https://doi.org/10.1016/0021-9991(75)90065-0)

1. At the current stage start with $F=0$, evaluate $r=R-S_X(F)$ and form a trial direction $r_{ij}/D_{ij}$. A signed denominator floor stabilizes this direction. The finite-chain backend removes the kernel–kernel component using rank-revealing QR. It reports any incompatible forcing in that block.
2. Orthogonalize the direction twice against the stored directions $V_j$. Cache $S_X(V_j)$. Fit real coefficients minimizing the true Frobenius residual of $F_0+\sum_j c_j V_j$ against $R$. Restart from the current fitted force when the subspace fills. Recompute the residual with the original $X$. The dense finite-chain backend stores $2^N\times 2^N$ operators. The MPO backend stores bounded-bond search directions, approximates the same Jacobi division by a short polynomial, and audits the force after rounding. [MPO derivation and dark-mode controls](mpo_davidson.md)
3. Use the two midpoint forces to predict the endpoint. Independently advance the physical density to $\rho_{n+1}$. Refine the **interval-averaged force** by solving a fresh Sylvester equation at the stored endpoint,

$$
S_X(\delta F)=\frac{\rho_{n+1}-X^2}{\Delta t}.
$$

   Project $\delta F$ onto the two-site space and try $X_{\rm trial}=\operatorname{Retr}_{\chi}(X+\eta\,\Delta t\,P_T\delta F)$. Retraction rounds in a Hermitian Pauli basis and normalizes. Backtrack and accept a trial only when the recomputed density defect strictly decreases. Each accepted update changes $X$ through the refined force. Steps can reach the roundoff floor, the bond limit, or a different Hermitian square-root branch.
4. At the stored $X$, fit a Hermitian factor $H$ by linearizing $H^2$ and solving $S_H(\delta H)=X-H^2$. Accept factor updates that reduce the actual witness distance. Carry the factor to the next step for monitoring. Turning off witness updates leaves every root in the trajectory unchanged.

The independent physical density is an additional computational input to I. In the main comparisons it comes from DOP853 applied only to the model generator. The force-correction ablation measures how much this additional information contributes. Tight endpoint density agreement can coexist with a large canonical-root error. [Finite-chain force solve](davidson.py) · [Evolution and endpoint update](evolution.py)

## II. Project before solving

At $C=X$ or $H$ construct an isometric frame $B_C$ for the active MPS tangent or two-site variation space in real Pauli coordinates. Real coefficients enforce Hermiticity. The projected equation for $Y=B_C v$ is

$$
K_C v=b_C,\qquad K_C=B_C^*S_C B_C,\qquad b_C=B_C^*R_C.
$$

The solver minimizes $\|K_Cv-b_C\|_2$ with zero-start, unpreconditioned LSMR. Left and adjoint actions coincide because $K_C$ is real symmetric. On convergence the zero-start solution selects the minimum coordinate norm in the singular least-squares problem, up to numerical resolution. The objective measures the residual **after projection**. In particular, $\|K_Cv-b_C\|$ may vanish while $\|S_C(B_Cv)-R_C\|_F$ is large. Both are recomputed on the returned MPO. Solving the ambient least-squares objective $\min_v\|S_C B_Cv-R_C\|_F$ would give a different projected operator.

For the force use $C=X$ and $R_C=\mathcal L(X^2)$ at both midpoint stages. Retract and normalize each stage in the Hermitian basis. At the new $X$, use $C=H$ and $R_C=X-H^2$ for a damped Newton fit of the witness. Rebuild the witness frame after every accepted change to $H$ and evaluate $\|X-HH^\dagger\|_F$ after truncation. The algorithm uses the local generator, the initial root and an initialized witness. The physical density trajectory used by I enters only the shared small-system startup for II.

The tangent coordinate dimension is $O(Nd^2\chi^2)$ for two-site variations at fixed local dimension $d=4$. Applications of $B_C$, $B_C^*$ and the Sylvester operator contract MPOs or MPS environments. Setup, matvecs, residual checks and tensor retractions are polynomial in $N$ and the input and intermediate bonds. The total cost also depends on the inner iteration count, the Newton iterations, and the bond needed for the desired accuracy. A 32-site fixed-bond regression disables dense export during the projected solve. The dense finite-size oracles, entropy scoring and general rank-opening seed have separate scaling. [Projected force and witness](projected.py) · [Frame](../galerkin_sylvester_tdvp/tangent_frame.py) · [Tests](test_projected.py)

## Reading a failure

For either new method, the measured witness distance $w=\|X-HH^\dagger\|_F$ bounds $\|X_-\|_F$ from above, since $HH^\dagger$ is positive semidefinite and the nearest positive semidefinite operator to Hermitian $X$ is its positive part. A small $w$ certifies proximity to the positive cone in exact arithmetic. A large $w$ can also come from a poor fit. The small-chain benchmarks independently diagonalize the stored $X$ to measure its negative part. CMI is computed from the physical state $XX^\dagger/\mathrm{Tr}(XX^\dagger)$ and cannot see a sign flip that leaves the square unchanged.

The benchmark runner deliberately follows finite inexact iterates and retains their diagnostics. Reaching the last time is a measure of coverage. Force convergence, sign, endpoint error and the irreducible Schmidt-tail floor are separate quantities. The results include examples where these checks disagree.
