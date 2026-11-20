# Phase C (S6-S7): full Lagrangian rad-hydro, Tests 1-6

Runs: `python -m sn.verification.phase_c`. Tables: `tables/test*.md`. Figures per test:
`figures/test*_profiles.png` (rho, p, u, T at 1, 1.5, 2 ns: semi-analytic, diffusion, S_16, IMC mean)
and `figures/test*_diagnostics.png` (fronts vs the power laws, T_bath vs T_s, energies, optical
depth T(t), x-t tracers).

All runs use the matched coupling (the manuscript's equations: E_r per unit mass, no radiation pressure,
compatible hydro energy) on the meshes and dt sequences of `imc_vs_diffusion.HYDRO_CASES`. The IMC
numbers are recomputed from the stored IMC profiles with the current front definition (3 seeds, same mesh).

## Gates

* Hydro-only runs are bit-identical with `radiation_solver="sn"` (tests/sn/test_coupling.py).
* The full energy budget (internal + kinetic + radiation vs bath inflow - leakage + boundary work) closes
  to <= 1e-13 in every S_N run, the same as diffusion.

## S_N vs IMC vs diffusion at 2 ns (coarse meshes)

| test | heat front: S_N vs IMC | shock: S_N vs IMC | energy in: S_N vs IMC | S_N vs diffusion (heat front) |
|---|---|---|---|---|
| 1 Au, 400 cells | -4.4% | -1.1% | -1.6% | -3.0% |
| 2 Au tau>0, 400 | -4.1% | -1.2% | -1.6% | -3.2% |
| 3 Au w=+0.5 | -0.8% | -0.1% | -0.3% | -1.4% |
| 4 Au w=-0.5, 1000 | -0.1% | 0.0% | 0.0% | -0.8% |
| 5 Cu, 1000 | -0.3% | -0.0% | -0.1% | -2.8% |
| 6 Al, 400 | -0.3% | 0.0% | 0.0% | -4.9% |

* **Tests 3-6: S_N and IMC agree to <1%** in every front, the pressure and the energy. They solve the
  same transport equation, so this cross-verifies both. Their common difference from diffusion is the
  transport correction: largest in Al (Test 6, -4.9% in the heat front, -5.3% in the energy taken
  from the bath) and Cu (Test 5), the optically thinnest ablated layers (T(2 ns) = 2.3 and 3.1).
* **Tests 1-2 (gold, 400 cells): IMC's heat front leads S_N's by ~4%.** At 2.5x the cells IMC
  moves onto S_N (Phase D/E: IMC 1.442 vs S_N 1.429 mg/cm^2 at 1000 cells, energy in -0.3%), while
  S_N's front moves by <0.1%. The coarse-mesh gap is therefore IMC's spatial (teleportation) error
  in the optically thick gold cells, not transport physics. Diffusion's front also moves with the mesh
  (1.474 -> 1.449), so at 1000 cells S_N vs diffusion is -1.4%.
* In every test S_N sits *below* diffusion in the energy taken from the bath (1-5%). The transport
  surface is not in the radiative equilibrium the paper's T_bath relation assumes, so more of the
  bath's flux is re-emitted (the albedo, Phase E). T_s itself agrees with diffusion to <1%.
