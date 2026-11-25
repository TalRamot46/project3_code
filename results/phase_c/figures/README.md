# Phase C figures: the first IMC ↔ rad-hydro comparison of Tests 1–6

What stays here (2026-11-20) is the Phase C result proper: diffusion and IMC, synced in rad_hydro_sim, against the semi-analytic `AblationSolver` on the manuscript's six tests, under the manuscript's bath. In Tests 4–6 these fits are wrong (shock −5 to −12.5%), which is where the misalignment work began (`../../../md/misalignment/README.md`). Text: `../../../md/phase_c/phase_c_tests3to6_results.md`; gallery `../../../md/phase_c/profile_figures.md`.

| folder | what it is |
|---|---|
| `paper_bath/` | full profiles (ρ, p, u, T against mass) of Tests 1–6 under the manuscript's bath, diffusion at 1, 1.5, 2 ns and IMC (mean of 3 seeds) against the solver; fine meshes; Tests 3 and 4 with every region/scale view in `test3_full/`, `test4_full/` |
| `legacy/non_profile/` | the same runs' non-profile figures: fronts against time, `opacity_summary.png`, `bath_comparison.png` |

Moved to `results/misalignment/` on 2026-11-20:

| was | now |
|---|---|
| `calibrated_T_bath/`, `calibrated_flux_bath/`, `overlay/` | `../../misalignment/01_bath_calibration/figures/` (README there: the layout of these profile figures and the region/scale views) |
| `legacy/fix_B/`, `legacy/impulse_patch/` | `../../misalignment/02_patching_fixes/figures/fix_B/`, `fix_C_impulse_patch/` |
| `../omega_sweep/`, `legacy/omega_scan/` | `../../misalignment/02_omega_sweep/figures/` (and `legacy_omega_scan/`) |

The analytic curve leaves out the heat solution's last sliver before its front (the patch's ρ, T spike at m_f; `imc_vs_diffusion.front_spike_mask`).

Regenerate (seconds per case once the solvers are cached in `results/patching_poc/`):

```
uv run python -m rad_hydro_sim.verification.bath_calibration --cases test1_fine test2_fine test3_smooth test4_fine test5_fine test6_fine --profiles   # paper_bath/ here, the calibrated baths in misalignment/01_bath_calibration
uv run python -m rad_hydro_sim.verification.bath_calibration --cases test3_smooth test4_fine --views
```
