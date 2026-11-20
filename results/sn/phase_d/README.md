# Phase D (S8-S10): accuracy of the S_N rad-hydro runs

Numbers: `summary.md`. Runs: `python -m sn.verification.phase_d --study {angle,space,newton,time}`.

* **S8, angle** (`figures/s8_angular_convergence.png`). On Tests 1, 4 and 6, S_8 already gives the heat
  front to 1e-5 and T_s to 5e-4 of S_64. S_16, the production order, is converged to <3e-6 in the front
  and <2e-4 in T_s. The S_N-vs-diffusion differences (0.7-5%) are 3-4 orders of magnitude larger, so
  **no paper figure depends on N** (gate passed).
* **S9, space** (`figures/s9_test1_mesh_dd_vs_ld.png`, Test 1, 250-2500 cells):
  * DD + fixup and lumped LD **converge to the same front**: heat front 1.430 / 1.436 mg/cm^2 and
    shock 20.09 / 20.10 mg/cm^2 at 2500 cells (gate passed).
  * They approach from opposite sides. DD's heat front is nearly mesh-independent (1.437 -> 1.430), and
    its shock and energy intake rise from below. LD overshoots on coarse meshes (heat front +15% at
    250 cells). This is the S_N analogue of IMC's teleportation error: the IMC points (400 and 1000
    cells) also lie above the converged value and move onto it as the mesh is refined.
  * The bath energy taken in still changes by 1% from 1000 to 2500 cells (DD 8.43 -> 8.51e10,
    LD 8.49 -> 8.52e10). It is set by the first few, optically thick surface cells, so the
    surface needs finer cells than the fronts do. Diffusion's intake is mesh-converged at 8.66e10.
    The transport-vs-diffusion gap in absorbed energy is therefore ~1.7% at convergence (not the 4.8% of
    the 400-cell runs).
  * The fixup fires in the cold, optically thick matter ahead of the front (1e6-2e7 fixup events over a run),
    where psi is negligible; the converged fronts show it does no harm there.
* **S10, Newton re-linearization**: newton_outer = 2 changes the Test 1-2 fronts by 1e-4 relative and the
  energy by 1e-4. The L1/L2 lag (shared with IMC) is negligible at these time steps.
  **Time step**: halving and quartering the CFL number (the dt is CFL-limited in the full runs) changes the
  fronts by <1e-4.
* **S10, acceleration**: not implemented. In the full rad-hydro runs source iteration takes 3-6 sweeps per
  step (max 12), because the hydro CFL keeps c dt small. Only the radiation-only Test 3 (25-cell graded mesh,
  dt up to 2 ps) needs ~600 sweeps per step, and it still runs in 50 s. DSA/DMD would matter only for
  chi < 1 variants or dt ~ 1e-11 s, which the paper does not use.
