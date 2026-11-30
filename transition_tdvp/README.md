# When does canonical-purification TDVP fail near a transition?

The clearest failures were **wrong signs in the stored root**. On a six-spin SWSSB ring near the reported transition, Algorithm I converged in every force solve and still ended with root error 1.423 at bond four. On the S120 spin chain, Algorithm II ended with root error 0.400 while its largest CMI error was only $5.94\times10^{-6}$ nats. In both cases direct diagonalization confirmed the sign loss, and the independent witness ceased to give a small positivity bound. Increasing the bond rescued the first trajectory. Increasing the unpreconditioned solve budget rescued the second. The finite systems show no common failure threshold set by Markov length.

| Method | How the state changes | Additional information |
|---|---|---|
| A, original root TDVP | Solve the ambient Sylvester equation, project the force, take a two-site midpoint step and apply the original polar retraction | Dense small-chain force and polar factor |
| I, Davidson force refinement | Expand the force space using a diagonal-preconditioned residual. Refine the interval force against the physical endpoint and update $X$ directly | Independently propagated density. $H$ monitors positivity |
| II, tangent-space Sylvester | Project the force and witness equations first. Solve both projected systems with unpreconditioned LSMR and retract the resulting updates | MPO environments. $H$ monitors positivity |

The primary error below is $\|X-\sqrt{\rho_{\rm ref}}\|_F$, using the stored root including its sign. CMI errors compare the normalized physical density $XX^\dagger$ with an independently computed physical reference. The Schmidt tail at any cut provides a lower bound for every bond-limited root approximation. The distinction matters whenever the density and the root give different verdicts. [Algorithm derivations and Method A review](algorithms.md) · [Reproduction and raw data](reproduce.md)

![Finite-size SWSSB representation floors and root errors, coherent trajectories and independent CMI profiles](results/transition_comparison.png)

## A. SWSSB transition on a periodic chain

We used Zhang’s odd-parity sector in the physical $X$ basis, with the absorbing pair update at rate $1-\alpha$ and the nonvacuum, parity-preserving triple scramble at rate $\alpha$ per site. The paper estimates $\alpha_c\simeq0.44$ from defect-density scaling. We prepared the same uniform odd ensemble at each rate and evolved it toward the steady state. A second experiment relaxed the same 10% local perturbation of each rate’s own stationary distribution. Populations came from the sparse classical generator, independent of all three TDVP methods. The data include defect density, antipodal two-flip fidelity and CMI with a buffer on both sides of the test site. [Zhang, Eqs. (1)–(3) and Fig. 1](https://arxiv.org/pdf/2605.29113) · [Generator and observables](swssb.py)

**Preparation from a common initial state.** At $N=6,\alpha=0.44$, the exact distribution’s trace-norm distance to stationarity fell from 1.0555 to 0.000996 by $t=8$. The table uses the same 40 steps of size 0.2 throughout.

| Bond | Root error A | Root error I | Root error II | Negative-part norm I / II |
|---:|---:|---:|---:|---:|
| 4 | 0.0524 | **1.423** | 0.0796 | 0.715 / 0.0538 |
| 8 | $2.39\times10^{-5}$ | $2.93\times10^{-13}$ | $2.39\times10^{-5}$ | below $3\times10^{-14}$ each |

At bond four, I’s squared-density error was only 0.0123 and its measured CMI at buffer radius two was 0.47570 versus 0.47189 nats. Its witness distance was 1.184. The independent root spectrum establishes that the large witness distance really accompanied a negative root in this run. At the same bond and step, I’s root errors at $\alpha=0.15,0.44,0.80$ were 0.202, 1.423 and 0.614. The most severe of these three failures occurred at the reported transition. Halving the critical-point step reduced I’s error to 0.0651. A further halving gave 0.0670 and left a negative-part norm of 0.0437. The finite bond continued to matter. [Preparation trajectories](results/swssb_relaxation.jsonl) · [Step and off-critical controls](results/swssb_relaxation_controls.jsonl)

**Local relaxation near the steady state.** At $N=8,\alpha=0.44,t=0.5$ the A/I/II errors were 0.0760/0.0734/0.0744 at bond four and 0.00626/0.00600/0.00626 at bond eight. The two representation floors were 0.0646 and 0.005998. At bond 16 the state fits to roundoff. Halving the step reduced the A and II errors from 0.00150 to 0.000251. The worst projected-solve budget pressure in the bond-eight rate scan occurred on the absorbing side at 0.15. Raising the iteration cap from 100 to 500 cleared all four flagged force stages there and shifted the root error by only $2.4\times10^{-6}$. [Eight-site runs](results/swssb_size.jsonl) · [Refinement controls](results/swssb_size_controls.jsonl)

The 63 stationary controls extend through $N=16$. At that size the bond-four lower bound is 0.0562 at $\alpha=0.15$, 0.1109 at 0.44, 0.1201 at 0.50, and 0.0698 at 0.80. This is a broad region of enhanced representation cost. At $\alpha=1$ the uniform odd distribution has a bond-two root and a two-sided full-exterior CMI of $\log 2$ even at the widest measured buffer. Global parity therefore affects a Markov-length interpretation of this ring observable. [Stationary scan](results/swssb_stationary.csv)

## B. Coherent fermion pump and its native local spin realization

The main-text pump starts in vacuum and has open-chain jumps $c_j^\dagger+c_{j+1}^\dagger$. A dark fermionic mode remains empty. In the infinite chain the paper proves algebraic lower bounds on CMI for every finite $t>0$. We tested both this fermionic model and the native three-qubit jumps of Eq. (4), with one initially maximally mixed auxiliary qubit per cell. The spin runs use the native spin ordering. Their independent reference uses the signed fermionic embedding. The exact three-cell CMI at $t=0.04$ agrees between representations to $2\times10^{-15}$ nats. The additional steady-state family in Sec. III is a separate construction. [Negari, Zou and Hsieh, Sec. II and supplement](https://arxiv.org/pdf/2610.18983) · [Native spin implementation](auxiliary_spin.py)

At $N=4$, an unbridged force solve from vacuum gave root error 0.1094 for **all three** methods by $t=0.002$. The kernel-block forcing at startup has Frobenius norm 4. The finite force equation cannot produce the opening direction. With the same four-step grid and its first interval used for a finite-channel seed, A/I/II gave $8.11\times10^{-4}$, $3.18\times10^{-8}$ and $8.11\times10^{-4}$. The ODE-generated seed is available to each method. [Direct startup and bridge controls](results/onset.jsonl)

| Seeded interval $0.02\to0.04$, two steps | Bond | Root error A | Root error I | Root error II |
|---|---:|---:|---:|---:|
| Five fermion sites | 16 | 0.00167 | $4.64\times10^{-7}$ | 0.00390 |
| Six fermion sites | 64 | 0.00201 | $8.94\times10^{-5}$ | 0.0104 |
| Three complete spin cells, six qubits | 64 | 0.000997 | $1.34\times10^{-7}$ | 0.000997 |
| Four complete spin cells, eight qubits | 4 | 0.0164 | 0.0161 | 0.0171 |

These runs allowed 60 iterations per force and used relative tolerance $10^{-6}$. Method II exhausted the budget on every stage of the five- and six-site fermion size sweep. For the four-cell spin run, the rigorous Schmidt floor was 0.01397. On the four-fermion full-bond trajectory from one seed at $t=0.001$ through $t=0.5$, refining 24 to 48 steps reduced A and II’s final errors from 0.00697 to 0.00153. I reached $4.48\times10^{-9}$ with its independent physical target. Infinite Markov length in the limiting model is compatible with accurate finite-chain trajectories. [Size sweep](results/coherent_size.jsonl) · [Native spin runs](results/auxiliary_spin.jsonl) · [Continuous trajectories](results/continuous.jsonl)

## C. Commuting spin jumps in Eq. (S120)

We used $J_j=X_j+X_{j+1}$ on the $Z$-polarized product state. To reproduce an interval of the infinite chain, its two crossing bonds induce single-site $X$ jumps at the endpoints. The paper proves an algebraic initial CMI susceptibility for this model and leaves the fixed-positive-time CMI tail open. The independent reference implements the commuting-channel expression in Eq. (S125). At $t=0.1$ and buffer width eight the reference CMI is $7.78\times10^{-6}$ nats, compared with $3.56\times10^{-5}$ for the infinite fermion chain. We report S120 reference data out to width eight and fermion data out to 64. Fits on these finite buffer ranges would not establish an infinite Markov length for S120. [Supplement, Sec. SX](https://arxiv.org/pdf/2610.18983#page=26) · [Reference CMI profiles](results/coherent_reference.csv)

The most revealing test used four sites, full bond 16 and 48 geometrically spaced physical-time intervals after one seed at $t=0.001$. With a limit of 100 iterations, II first produced a negative endpoint at $t=0.081615$. Its minimum root eigenvalue was $-0.006919$ while the exact minimum was $+0.025382$. At $t=0.5$ the negative-part norm was 0.1998, the root error was 0.3997 and the witness distance was 0.4726. Its density still gave a maximum CMI error of only $5.94\times10^{-6}$ nats.

| II iteration cap | Relative tolerance | Flagged force stages / 96 | Final root error |
|---:|---:|---:|---:|
| 100 | $10^{-7}$ | 67 | 0.399661 |
| 240 | $10^{-7}$ | 46 | 0.00140332 |
| 800 | $10^{-9}$ | 16 | 0.00140134 |

All observed midpoints and endpoints were positive at the higher two budgets. The tight run matched Method A’s endpoint error of 0.00140134. Method I reached $1.09\times10^{-13}$ on this small full-bond example using the independently advanced density. The fixed-grid controls identify a numerical cause for the wrong branch. [Stage and endpoint spectra](results/continuous_controls.jsonl) · [All three continuous evolutions](results/continuous.jsonl)

## What the preconditioner contributed

With four steps, the same force tolerance and matched endpoint corrections, the dense Jacobi preconditioner reduced the summed number of force iterations from 174 to 15 on the six-site SWSSB test at 0.44, and from 715 to 144 on the four-site S120 window. For the four-site fermion window it increased the count from 126 to 137. Turning off endpoint force correction in those same tests gave essentially the original midpoint error. On four-site S120, for example, I’s root error changed from $6.89\times10^{-9}$ to $4.19\times10^{-4}$. The accuracy gain comes mainly from the extra physical information. The preconditioner changes the work needed to exploit it. [SWSSB ablations](results/swssb.jsonl) · [Coherent ablations](results/coherent.jsonl)

The all-MPO force backend has an additional singular-support issue. Its ordinary Jacobi direction can mix into the empty dark-mode block. On the four-fermion window $0.4\to0.5$, the range-preserving option reduced this spurious first-stage force component from 0.00452 to $6.3\times10^{-15}$ and the endpoint root error from $2.64\times10^{-4}$ to $6.81\times10^{-11}$. At the earlier $0.02\to0.03$ window, the raw unpreconditioned search performed best within the 40-iteration budget. [MPO algorithm and comparisons](mpo_davidson.md) · [MPO measurements](results/davidson_mpo.jsonl)

As an end-to-end check of I's tensor-network path, an eight-site directed-walker sector at $\alpha=0$ used MPOs for initialization, independent density propagation, both force stages, corrections, the witness, and Fourier-reference scoring. The physical target and root errors after one step of 0.25 were $4.99\times10^{-10}$ and $7.03\times10^{-10}$. General transition benchmarks use the independent finite-chain references described above. [MPO-only result](results/physical_mpo.json)
