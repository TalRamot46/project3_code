# Results

Every test result lives here; `md/` holds only the text that discusses them. Git tracks the figures and tables the docs show. The run data (`.npz`, solver pickles, logs, caches) stays untracked (`.gitignore`). A copy of the run data that the current figures are drawn from is on the GitHub branch `data/runs-backup`; to restore it:

```
git fetch project3_code data/runs-backup
git archive project3_code/data/runs-backup results | tar -x
```

## Figures and tables (tracked)

| folder | what | written by | discussed in |
|---|---|---|---|
| `phase_b/figures/` | Phase B: diffusion conventions, IMC on SiO₂ and on gold | `rad_hydro_sim.verification.imc_vs_diffusion --figures-dir results/phase_b/figures` | `md/phase_b/phase_b_results.md` |
| `imc_code/figures/` | checks of the IMC code: the 0-D problem, one linear step against S_N | `imc.problems.zero_d`, `imc.problems.linear_step` | `md/imc_code/` |
| `phase_c/figures/` | Phase C proper: the first IMC ↔ rad-hydro comparison of Tests 1–6 under the manuscript's bath (wrong fits in Tests 4–6), every view of Tests 3–4, and its non-profile figures. Bath calibrations, patch fixes B/C and the ω sweep moved to `misalignment/01_*`, `02_*`. Layout: `phase_c/figures/README.md` | `rad_hydro_sim.verification.bath_calibration --profiles / --overlay / --views` (legacy: `verification/legacy/`) | `md/phase_c/` (gallery: `md/phase_c/profile_figures.md`) |
| `misalignment/01_bath_calibration/`, `02_patching_fixes/`, `02_omega_sweep/` | the calibrated baths (T, flux) and overlays; patch fixes B and C; the gold ω sweep. Numbered by the topic doc they belong to (`md/misalignment/01_*`, `02_*`); each has a README | `bath_calibration --profiles/--overlay/--views`, `legacy/patching_*`, `omega_sweep --figures` | `md/misalignment/archive/` |
| `misalignment/<study>/figures/` | why the simulations and the solver differ, one folder per study: `test3_on_the_solver`, `test3_hydro_only`, `test3_omega_scan`, `test3_transparency` (also the Be/Al figures of `light_analytic_start`) | `test_misalignment.<study>` (`--figures`; `test3_transparency_figures`, `light_analytic_start_figures`) | `md/misalignment/` (start: `md/misalignment/README.md`) |
| `hydro_sim/png/` | the hydro test problems (Sod, Sedov, pressure drives, …) | `hydro_sim` runs (`simulation_config.make_output_paths`) | |
| `hydro_sim_verification/png/` | hydro shock verification against the semi-analytic shock | `hydro_sim.verification` (`comparison_config`) | |
| `rad_hydro_sim/figures/png/` | `rad_hydro_sim` runs | `rad_hydro_sim.run_rad_hydro` (`output_paths`) | |
| `steinberg_comparison/` | the Steinberg comparison figures and the profile tables they are drawn from | `src/steinberg_comparison/steinberg_comparison.py` | |

## Run data (untracked)

| folder | what | written by |
|---|---|---|
| `imc_vs_diffusion/`, `imc_vs_diffusion_calibrated/`, `imc_vs_diffusion_calibrated_flux/` | the rad-hydro runs of Tests 1–6 under the paper, T-calibrated and flux-calibrated baths, on the default and the fine meshes (`test*_full`, `test*_fine`, `test3_smooth`); `logs/` | `imc_vs_diffusion.run_hydro`, `bath_calibration --jobs` |
| `misalignment/<study>/runs/` | the run data of each misalignment study (`test3_*`, `light_analytic_start`) | `test_misalignment.<study>` |
| `omega_sweep/`, `omega_sweep_calibrated_flux/` | the ω-sweep runs, default and fine meshes, and `solvers/` (one pickled solver per ω); `logs/` | `omega_sweep --run` (`--jobs`, `--fine`) |
| `patching_poc/` | pickled solvers of Tests 1–6 and the bath tables | `bath_calibration.solver_for`, `bath_calibration` |
| `bath_calibration/` | the per-case bath tables | `bath_calibration` |
| `imc_vs_diffusion_n1000/` | the earlier N = 1000 runs | `imc_vs_diffusion` |
| `ictt/` | the ICTT-29 presentation runs (~3 GB) | `src/fitting/legacy_ictt29/` |
| `rad_hydro_sim/`, `rad_hydro_sim_verification/` | `rad_hydro_sim` run outputs | `rad_hydro_sim` |
| `rad_hydro_sim/runs/` | the `sim_data_*`/`ref_data_*` round-trip npz of the radiation-only comparisons (were in `src/rad_hydro_sim/data/` until 2026-11-20) | `rad_hydro_sim.verification.run_comparison` (`output_paths.get_rad_hydro_npz_path`) |
| `fitting/cache/` | the pickled solvers of the per-test formula documents | `src/fitting/test_docs/build_solvers.py`, `build_tight.py` (override: `FITGEN_CACHE`) |
| `hydro_sim/gif/`, `hydro_sim_verification/gif/`, `hydro_sim_verification/shock_profiles.npz` | animations and the shock profiles of the hydro checks | `hydro_sim` |
| `menahem_new/position_verification/` | the front-position check of the analytic solver | `src/menahem_new/position_evolution_verification.py` |
| `logs/overnight/`, `logs/phase_c/` | logs of long runs | |
| `legacy/src_results/` | outputs that `hydro_sim`'s `get_results_dir` wrote to `src/results/` by mistake (Jul–Oct 2026; fixed 2026-11-19) | `hydro_sim`, `rad_hydro_sim.verification` |
| `legacy/claude_session_exports/` | figures and tarballs exported by cloud Claude sessions (copies of `misalignment/test3_*` figures, run bundles) | |

Inputs are not results and stay with the code: the bath-correction tables (`src/rad_hydro_sim/data/bath_correction/`), the SiO₂ drive (`src/imc/data/`), and the test fixtures (`tests/data/`).
