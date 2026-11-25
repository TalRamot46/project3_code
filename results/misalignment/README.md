# misalignment: why the simulations and the semi-analytic solver differ

One folder per study (the `01_`, `02_` ones moved from `results/phase_c/` on 2026-11-20, numbered by their topic doc); each has `runs/` (run data, untracked, `.npz`/`.npy`) and `figures/` (figures and tables, tracked).
The text is in `md/misalignment/` (start with its `README.md`); the figures are shown in context there.

| study | runs written by | text |
|---|---|---|
| `test3_on_the_solver/` | `test_misalignment.test3_on_the_solver` | `md/misalignment/03_startup.md`, `04_analytic_start.md` |
| `test3_hydro_only/` | `test_misalignment.test3_hydro_only` | `md/misalignment/05_shocked_region.md` § 1 |
| `test3_omega_scan/` | `test_misalignment.test3_omega_scan` (run data not on this machine) | `md/misalignment/03_startup.md` § 5 |
| `test3_transparency/` | `test3_transparency`, `test3_transparency_figures` | `md/misalignment/01_surface_equilibrium.md` § 2, `03_startup.md` § 3, `05_shocked_region.md` § 2 |
| `al_long/` | `test_misalignment.al_long`, `al_long_figures` (also `figures/slider/`) | `md/misalignment/01_surface_equilibrium.md` § 3, `02_patching.md` § 4 |
| `test3_photon_leakage/` | `test_misalignment.test3_photon_leakage`, `test3_photon_leakage_figures` (also `figures/slider/`, the Test 3 page to 50 ns); run configs `runs/*.json` tracked | `md/misalignment/08_photon_leakage.md` |
| `light_analytic_start/` | `light_analytic_start` (runs only; its figures are in `test3_transparency/figures/`) | `md/misalignment/01_surface_equilibrium.md` § 3 |
| `cu_long/` | `test_misalignment.al_long` with `LONG_MAT=cu` (also `figures/slider/`) | `md/misalignment/archive/cu_long.md` |
| `be_long/` | `test_misalignment.al_long` with `LONG_MAT=be` (diffusion only; IMC not feasible, see the doc) (also `figures/slider/`) | `md/misalignment/archive/be_long.md` |
| `01_bath_calibration/` | `rad_hydro_sim.verification.bath_calibration` (`--profiles`, `--overlay`, `--views`); figures only, the runs stay in `results/imc_vs_diffusion_calibrated*/` | `md/misalignment/01_surface_equilibrium.md`, `archive/bath_calibration.md` |
| `02_patching_fixes/` | `rad_hydro_sim.verification.legacy.patching_fix_b`, `patching_poc` (fixes B and C); figures only | `md/misalignment/02_patching.md`, `archive/patching_fixes/` |
| `02_omega_sweep/` | `rad_hydro_sim.verification.omega_sweep --figures`; figures only, the runs stay in `results/omega_sweep*/` | `md/misalignment/02_patching.md`, `archive/omega_sweep.md` |
| `04_analytic_start_fix_A/` | `rad_hydro_sim.verification.bath_calibration --cases test3_smooth_analytic --baths paper --profiles --views`; figures only, the runs stay in `results/imc_vs_diffusion/` | `md/misalignment/04_analytic_start.md` |

The earlier Test-3 analytic-start figures (fix A) are drawn by `bath_calibration` into `04_analytic_start_fix_A/figures/paper_bath/` (moved from `results/phase_c/` on 2026-11-20).
