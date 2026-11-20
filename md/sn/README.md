# S_N module: deterministic transport for the subsonic Marshak-wave benchmarks

Implements phases A-E of `md/plans/full_plan_sn_comparison.md` (branch `feat/sn-module`).
Theory: `md/theory/sn_derivation.md`. One command regenerates every run, figure and table:

    python -m rad_hydro_sim.verification.transport_vs_diffusion            # or --skip-runs

## Code map

| file | role (plan milestone) |
|---|---|
| `src/sn/kernels.py` | per-step kernel (S0): DD + set-to-zero fixup and lumped LD sweeps on non-uniform cells, per-ordinate inflow on both faces, reflecting walls, source iteration; deposition taken from the last sweep, so the energy balance is exact for any tolerance |
| `src/sn/quadrature.py` | Gauss / double-Gauss ordinates, discrete inflow current, naive-bath bias (S2) |
| `src/sn/bath.py` | Marshak bath: exact step energy (analytic for the power law, shared with IMC), inflow normalized to the exact current (S2) |
| `src/sn/thermal.py` | F&C thermal step on the shared `imc.core.material.PowerLawMaterial` (u_m with -aT^4 by Newton), `newton_outer` re-linearization, external source (S3) |
| `src/sn/hydro_step.py` | `SNSolver`: S_N as `radiation_solver="sn"` in rad_hydro_sim. It has the same interface as `IMCSolver`, a matched-mode census remap psi V_old/V_new, radiation work in physical mode, and surface <mu>, <mu^2> and albedo diagnostics (S5-S6) |
| `src/sn/problems/` | SiO2 on the new kernel (S0 gate), Su-Olson (S3), radiation-only Tests 1-6 (S5) |
| `src/sn/verification/phase_{a..e}.py` | the runs, figures and tables of each phase |
| `tests/sn/` | 50 tests: normalization, symmetry, positivity, energy at any tolerance, S0 regression vs `sn.py`, DD/LD orders, fixup triggers, time order, bath current and bias, power-law average, 0-D map, Newton, Su-Olson, the IMC M1 linear-step reference, hydro-only bit-identity, budget closure |
| `src/sn/sn.py` | frozen SiO2 baseline (unchanged) |

SimulationConfig options: `radiation_solver="sn"`, `sn_n_mu` (16), `sn_quadrature` ("double-gauss"),
`sn_scheme` ("dd" | "ld"), `sn_bath_norm` ("current"), `sn_tol`, `sn_max_iters`, `sn_newton_outer` (0).

## Results by phase (details in `results/sn/phase_*/README.md` and `summary.md`)

**A, kernel (S0-S4).**
* The generalized kernel reproduces the frozen `sn.py` to round-off: breakout 1.4675 ns, peak 0.9506 at
  1.9485 ns, energy error 5e-14.
* Orders: DD 2.00 (uniform) and 1.93 (jittered graded, cell-wise sigma); lumped LD 1.9; backward Euler 1.
* The fixup fires exactly when sigma dx > 2 mu_min. The naive Gauss bath bias is reproduced (S4 +4.25%,
  S8 +1.15%, S16 +0.30%).
* 0-D map: the F&C recursion holds to round-off, with and without -aT^4. `newton_outer` converges
  quadratically to implicit BE.
* Su-Olson: the 0-D limit is exact, convergence is first order in dt, and the space profiles converge.
  The published Su-Olson tables were not compared (not at hand).

**B, radiation only (S5).**
* S_N vs diffusion on one mesh and dt sequence: heat fronts within 0.6-3.1%, T_s within 0.5%.
* The difference is N-converged (S_4..S_32 agree to <1e-4), so it is transport physics.
* It is ordered by 1/T of the hot layer: Al > Cu > Au w=-0.5 > Au.

**C, full rad-hydro (S6-S7).**
* Energy closes to <=1e-13 in every run, and hydro-only runs are bit-identical.
* On the production meshes S_16 and IMC agree to <1% in Tests 3-6 (fronts, ablation pressure, absorbed energy).
* In gold Tests 1-2 at 400 cells, IMC's heat front leads by 4%. That is IMC's mesh error: it closes at 1000 cells.

**D, accuracy (S8-S10).**
* S_8 is already converged (front to 1e-5).
* DD + fixup and LD converge to the same front (1.430 / 1.436 mg/cm^2 at 2500 cells, Test 1). DD's front is
  nearly mesh-independent, while LD, diffusion and IMC overshoot on coarse meshes.
* Newton re-linearization and dt changes are <1e-4. DSA is not needed (3-6 sweeps per step in rad-hydro).

**E, comparison machine (S11).**
* S_N runs at two resolutions: coarse (the test's mesh, S_16) and fine (2.5x the cells, S_32, dt_max/2;
  Test 3 refines angle and time only). The paper figures plot the fine run with |fine - coarse| as a band.
* Every S_N-IMC difference (IMC at 2.5x the cells, 3 seeds) is within IMC's 2 s.e. plus S_N's band, or within
  it once IMC's own coarse-to-fine change is counted. The exception is Test 3, which is not mesh-refined (see
  below).

## The transport correction (S_N fine vs diffusion fine, 2 ns) — for the paper

| test | T of the ablated layer | heat front | shock | ablation pressure | surface T | energy from the bath | albedo J-/J+ |
|---|---|---|---|---|---|---|---|
| 1 Au | 8.8 | -1.4% | -1.7% | -0.8% | +0.1% | -2.6% | 0.78 |
| 2 Au, tau=158/1285 | 7.8 | -1.5% | -1.6% | -0.5% | +0.2% | -2.4% | 0.75 |
| 3 Au, w=+0.5 * | 8.7 | -1.4% | -1.8% | -0.5% | +0.2% | -2.6% | 0.77 |
| 4 Au, w=-0.5 | 9.9 | -0.7% | -0.8% | -0.5% | +0.3% | -1.1% | 0.78 |
| 5 Cu | 3.2 | -2.0% | -2.1% | -1.7% | +0.7% | -3.6% | 0.47 |
| 6 Al | 2.1 | -3.9% | -2.8% | -3.5% | +1.0% | -4.5% | 0.44 |

Negative: S_N below diffusion. Fine resolution: 2.5x the cells, S_32, dt_max/2.
\* Test 3 runs on its 25-cell graded mesh at both resolutions (the 2.5x mesh costs ~7 h), so its
attribution rests on angle and time refinement only. There S_N and IMC (same mesh) differ by 0.8% in the heat
front and the ablation pressure, outside their bands. That is the size of the mesh error both carry on that mesh.

How to read it:
* **Transport corrections are percent-level and negative in the fronts.** Diffusion overestimates how far
  the heat and shock fronts travel, and how much energy the target takes from the bath (by 1.1-4.5%). The
  S_N surface matter is slightly hotter (+0.1 to +1%) and re-emits more toward the bath. The target's albedo
  J-/J+ at the bath face reaches 0.75-0.78 in gold and 0.44-0.47 in Cu and Al by 2 ns
  (`results/sn/phase_e/figures/surface_angular_shape.png`).
* **The size follows the optical depth of the ablated layer**, T(2 ns) = 2-10, roughly as 1/T
  (`overview_transport_correction.png`). Al (T ~ 2.1) gives -3.9% in the heat front; Au with w = -0.5
  (T ~ 9.9) gives -0.7%.
* **<mu^2> at the bath face stays within 5% of 1/3** (0.317-0.327 in all six tests). The radiation leaving the target is
  nearly isotropic, so diffusion's Marshak condition is a good approximation at the boundary itself.
  The differences arise inside the hot layer. With only 2-10 mean free paths across it, Fick's law (and the
  1/3 closure) does not hold everywhere. That is an interpretation, consistent with the 1/T scaling.
* **Diffusion's own mesh error is comparable** in gold at 400 cells: its heat front moves 1.7% from 400 to
  1000 cells. Statements about the transport correction in Tests 1-2 should use the fine meshes.

## Open items
* Su-Olson against the published tables (needs the table values).
* DSA / DMD acceleration (S10, optional): not implemented, not needed for these runs.
* Test 3 on a finer mesh (the 7-hour `test3_smooth` mesh) with S_N.
* The S4a open item (the IMC script's energy bookkeeping at early times) is unchanged.
* No comparison with McClarren's S_N curves (not available).
