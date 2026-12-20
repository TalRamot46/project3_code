# Documentation index

## `plans/`: what we are building and in which order
| File | Contents |
|---|---|
| [full_plan_imc_comparison.md](plans/full_plan_imc_comparison.md) | The IMC-vs-diffusion verification plan for the subsonic Marshak-wave paper: phases A–E, milestones M0–M11, the advisor addendum (A1–A9), and dated status blocks |
| [full_plan_sn_comparison.md](plans/full_plan_sn_comparison.md) | The S_N twin's plan (S0–S4…) |

## `theory/`: derivations and proofs
| File | Contents |
|---|---|
| [imc_mc_derivation.md](theory/imc_mc_derivation.md) | F&C's linearization from Eq. 1.1 to Eq. 2.1, proof that the random walk solves it (Theorems 1–4), guarantees for the code, and what remains open |
| [sn_derivation.md](theory/sn_derivation.md) | The S_N discretization of the same equation (`src/sn/sn.py`) |

## `imc_code/`: the IMC code in `src/imc/`
| File | Code it explains |
|---|---|
| [imc_core.md](imc_code/imc_core.md) | `src/imc/core/`: the generic solver, module by module, and the flow of one step |
| [imc_problem_sio2.md](imc_code/imc_problem_sio2.md) | `src/imc/problems/sio2.py`: the Back SiO₂ problem, its drive (`src/imc/data/`), the archived original script (`src/imc/archive/`), reference results |
| [imc_coupling.md](imc_code/imc_coupling.md) | `src/imc/coupling/`: IMC as rad_hydro_sim's radiation solver |
| [imc_problem_zero_d.md](imc_code/imc_problem_zero_d.md) | `src/imc/problems/zero_d.py`: the 0-D problem; Wollaber Figs. 1–2 reproduced |
| [imc_problem_linear_step.md](imc_code/imc_problem_linear_step.md) | `src/imc/problems/linear_step.py`: one linear step vs. S_N |

Figures: `results/imc_code/figures/`.

## `phase_b/`: Phase B of the plan (diffusion conventions, IMC in rad_hydro_sim)
| File | Contents |
|---|---|
| [phase_b_diffusion_changes.md](phase_b/phase_b_diffusion_changes.md) | **Every change made to the diffusion code**, why, how it was verified, and findings left unchanged |
| [phase_b_results.md](phase_b/phase_b_results.md) | Diffusion vs. IMC on SiO₂ and on the paper's gold tests |

Figures: `results/phase_b/figures/`.

## `phase_c/`: Phase C of the plan (IMC in Lagrangian rad-hydro)
| File | Contents |
|---|---|
| [phase_c_changes.md](phase_c/phase_c_changes.md) | **Every Phase C code change** (census carried with the mesh, per-step ledger, radiation pressure M5b, the A9 v/c diagnostic, the paper presets), the decisions taken, and findings left unchanged |
| [phase_c_results.md](phase_c/phase_c_results.md) | IMC vs. diffusion vs. the semi-analytic solution on the paper's full rad-hydro Tests 1 and 2 |
| [phase_c_tests3to6_results.md](phase_c/phase_c_tests3to6_results.md) | Phase C½: the same comparison on all six paper tests (Au ω = 0, ±0.5; Cu; Al), which materials lose IMC–diffusion consistency, the bath options |
| [bath_calibration.md](misalignment/archive/bath_calibration.md) | The three bath drives (paper, temperature-calibrated, flux-calibrated) against the semi-analytic solution on Tests 1–6: what each matches, which is closest per case, and why |
| [profile_figures.md](phase_c/profile_figures.md) | The profile figures of the six paper tests in one place: Tests 1–2 (paper bath), Tests 3–4 in every region and scale (paper bath), Tests 5–6 under the paper and the flux-calibrated bath |
| [omega_sweep.md](misalignment/archive/omega_sweep.md) | Gold, ω = −0.8 … +0.6: heat front and shock (x, m) against time, diffusion and IMC with and without the flux calibration, against the solver |
| [patching_fixes/](misalignment/archive/patching_fixes/patching_fixes_explained.md) | Superseded attempts to improve the solver's patching: fix B (a numerical moving-front target, not an analytic benchmark) and the impulse-matched patch (analytic, not a consistent improvement); how both work and why they fail: [patching_fixes_explained.md](misalignment/archive/patching_fixes/patching_fixes_explained.md) |

Figures: `results/phase_c/figures/`, all full-profile figures by bath, plus per-case bath overlays; layout in [phase_c/figures/README.md](../results/phase_c/figures/README.md).

## `misalignment/`: why the simulations and the semi-analytic solver differ
The investigation that grew out of Phase C. Results: `results/misalignment/<study>/{runs,figures}/`.
| File | Contents |
|---|---|
| **[README.md](misalignment/README.md)** | **Start here**: the whole investigation on one page (causes A–H, how they were found, code map, what to run, open questions) |
| [01_surface_equilibrium.md](misalignment/01_surface_equilibrium.md) | A: matter and radiation out of equilibrium at the surface (Cu, Al, Be; every material early); baths; the criterion t/t_eq; seeding Al at 2 ns |
| [02_patching.md](misalignment/02_patching.md) | B: the rigid-front patch (Test 4, the Al residual); fixes B and C |
| [03_startup.md](misalignment/03_startup.md) | C–D: the early drive error frozen into the entropy (Test 3); surface mesh; χ; ω |
| [04_analytic_start.md](misalignment/04_analytic_start.md) | the seeded start for gold: method, fix A, the improved start, what remains |
| [05_shocked_region.md](misalignment/05_shocked_region.md) | E–H: hydro-only checks; 300 K; growing cells; the pressure diagnostic; the flicker |
| [06_runs.md](misalignment/06_runs.md) | every run, mesh, cost and command |
| [07_final_results.md](misalignment/07_final_results.md) | the final protocol (30 K, graded mesh, relay start, late times) and the final tables of every test |
| [08_photon_leakage.md](misalignment/08_photon_leakage.md) | Test 3 to 50 ns: no radiative conduction past the front; the shocked-region density error is the adiabat set at shock passage |
| [09_omega_memory.md](misalignment/09_omega_memory.md) | why Test 3 (ω = +0.5) keeps the coupling imprint and Test 4 (ω = −0.5) does not; the pressure → entropy kernel R(x), R(0) = 2/(2+k) |


## `sn/`: the S_N transport module
| File | Contents |
|---|---|
| [README.md](sn/README.md) | Phases A–E of `plans/full_plan_sn_comparison.md`: the S_N solver in rad_hydro_sim, radiation-only and full rad-hydro Tests 1–6, angle/mesh/scheme studies, paper figures |

## `theory_extensions/`: what the Shussman–Menahem solver leaves out
| File | Contents |
|---|---|
| **[README.md](theory_extensions/README.md)** | **Start here**: POC-1 (coupled solver on the critical line), POC-2 (first-order correction off the line), POC-3 (two-temperature) |
| [00_intuition.md](theory_extensions/00_intuition.md) | the whole study in plain words, with the remaining gaps |
| [01](theory_extensions/01_poc1_coupled_critical_line.md), [02](theory_extensions/02_poc2_first_order_off_line.md), [03](theory_extensions/03_poc3_two_temperature.md) | one doc per POC |

## `validation_suite/`: independent checks a referee would ask for
| File | Contents |
|---|---|
| [README.md](validation_suite/README.md) | Suite A: the Krief–McClarren 2T benchmarks; Suite B: the full Au critical line |
| [01_krief_mcclarren_2t.md](validation_suite/01_krief_mcclarren_2t.md), [02_garnier_critical_line.md](validation_suite/02_garnier_critical_line.md) | the two suites in detail |

## `continuation/`: code behind the follow-up papers (I–III)
| File | Contents |
|---|---|
| **[README.md](continuation/README.md)** | Papers I (generalized patching), II (gray 2T), III (binary EOS): code, state, how to run. Texts are in `project3_docs/continuation_papers/` |
| [paper1_code_map.md](continuation/paper1_code_map.md) | Paper I, item by item |

## Paper figures and the exact ablation surface
`results/final_tests/README.md`: the paper's profile figures (analytic vs 2T diffusion vs IMC) and the high-precision separatrix behind the analytic surface layer (`src/test_misalignment/hiprec_separatrix.py`), including ξ_f from the scaling symmetry.

## Where to start
- **New to the IMC:** `theory/imc_mc_derivation.md` §1, then `imc_code/imc_core.md`.
- **Reviewing the diffusion code changes:** `phase_b/phase_b_diffusion_changes.md`, then `phase_c/phase_c_changes.md`.
- **What's next:** the latest status block in `plans/full_plan_imc_comparison.md`.

When a later phase is added, give it its own folder here for its text (e.g. `phase_c/`), and put its figures and tables in `results/<phase>/` (layout: `results/README.md`).

## Repositories, branches and results (2026-12-20)

Every test result, figures and tables included, is in `results/` next to the run data (map: `results/README.md`); this folder keeps only the text. Run data (npz, pickles, logs) stays untracked.

| repository | remote | branches |
|---|---|---|
| `project3_code` (this one) | GitHub `TalRamot46/project3_code` | `feat/validation-suite` is the current work and contains every other feature branch (`feat/patching-poc` → `feat/final-results` + `feat/sn-module` → `feat/theory-extensions` → `feat/validation-suite`). `main` is the stable line from July–October and has none of this yet. `docs/solver-differs-restructure` (4 Nov) is superseded by `misalignment/` and not merged. `data/runs-backup` is on GitHub only and holds the run files behind the figures. |
| `subsonic_self_similar_paper` (the manuscript) | Overleaf's git bridge (`git.overleaf.com`); no GitHub copy | `main` only, since Overleaf syncs a single branch. Pull before editing (`git pull`), and push to publish to Overleaf (`git push`). Figures live in `figs/`; add new ones before pushing or Overleaf will not compile. |
| `project3_docs` | GitHub `TalRamot46/project3_docs` | `main`: LaTeX notes, fitting docs (`fitting/`), the continuation papers (`continuation_papers/`), the validation report. LaTeX build files are git-ignored. |
