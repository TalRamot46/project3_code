# Paper I code map: every figure, table and number → the code → the data → the simulation

Paper I = `project3_docs/continuation_papers/paper1_generalized_patching/paper1.tex` ("generalized patching").
Commands are run from the repo root (`project3_code/`); prefix with `uv run` if you use uv.

**Legend.**
- **new runner** = `src/continuation/paper1/run.py` (added 10 Dec, evening).
- **original** = the scripts the Gray-model session wrote: `src/continuation/paper1_tests.py` and `paper1_figures.py`.
- ✔ = recomputed by the new runner and checked against the paper to the printed digits.

## Tables

| item | what it is | produced by | reads | ✔ |
|---|---|---|---|---|
| Table I (`tab:scan`) | coupled vs patched on the gold critical line, t = 1 ns | `theory_extensions/poc1_scan.py` (one ρ₀ per call); printed by `run.py numbers` | `results/theory_extensions/poc1/runs/{,tau0.4348_}rho0_*.json` | to ±0.0005: see note 1 |
| Table II (`tab:first`) | first-order constants γ, a_up, dp̃_f/dg, ε, δp_f/p_f at 2 ns | `run.py constants` → `model.constants` | S–M pickles `results/patching_poc/solver_<test>.pkl` | ✔ all 6 tests |
| Table III (`tab:shock`) | shock mass sim/model, S–M and first order | `run.py compare` (model: `model.model_shock_mass`, sims: the paper's runs) | pickles + the runs below | ✔ all entries |

## Figures (all drawn by the original `paper1_figures.py OUTDIR [fig_name ...]`, or `run.py paper-figures OUTDIR`)

| figure | function | data it reads | made by |
|---|---|---|---|
| 1 schematic | `fig_schematic` | none (cartoon) | — |
| 2 critical line ω\*(τ) | `fig_line` | `critical_line.critical_omega`; G1–G5 points from `validation_suite/garnier_line/summary.json` | `validation_suite/run_garnier_line.py models` |
| 3 Garnier point | `fig_garnier` | `theory_extensions/poc1/runs/tau0.4348_rho0_2.json` (coupled + patched profiles); sim `theory_extensions/poc1/sim/rho2_N300_0.250ns.npz` | `poc1_scan.py --tau 10/23 2`; sim `theory_extensions/sim_garnier.py 2 0.25` |
| 4 line errors | `fig_line_errors` | `validation_suite/garnier_line/summary.json` (entries `1T/G*/eps*/chi1000/N1000`) | `validation_suite/run_garnier_line.py 1T` |
| 5 ablated-region pressure | `fig_heat_pressure` | `theory_extensions/poc2/profiles_heat.json` | `theory_extensions/poc2_profiles.py` (sims `poc2/sim/test{1,4}_Dirichlet_*ns.npz` from `sim_test.py`) |
| 6 shock mass of the tests | `fig_shock_tests` | `continuation/paper1/tests_<test>.json` | original `paper1_tests.py <test>`; same numbers from `run.py compare <test>` |
| 7 heat-front lead | `fig_front_lead` | `continuation/paper1/tests_*.json` and `theory_extensions/poc2/compare_tests.json` | `paper1_tests.py`; `theory_extensions/poc2_compare.py` |

All data paths above are relative to `results/`.

## Numbers quoted in the text

| text | number | where it comes from |
|---|---|---|
| Sec. IV C | Π−1 estimate within 3% / 8%; δm_s/m_s at G1, G3, G5 | Table I data; `validation_suite/garnier_line/summary.json` (`model/G*` entries) |
| Sec. IV D | Garnier point: m_s 1.000–1.002 (coupled), 1.018–1.021 (S–M); rms 0.5–0.8% vs 4.3–4.5% | `theory_extensions/poc1/compare_rho2_N*.json` (from `theory_extensions/compare_sim.py`); md/theory_extensions/01 §5 |
| Sec. V C | dp̃_f/dg −0.1027 vs −0.1008, −0.1880 vs −0.1829 (on the line) | `theory_extensions/check_heat_first_order.py` (the linear ODE against POC-1 secants) |
| Sec. V D | 1500 → 3000 target cells: ≤1.5% at 0.5 ns, ≤0.5% after 2 ns | `run.py model <test> --cells 1500` vs 3000. **Not met by Test 4** (2.1% and 0.6%); see README, Convergence, Finding 1 |
| Sec. V D | Test 4: −13% → −2.6% (2 ns), −7.9% → 0.0% (10 ns); without jump −10%; rigid drive 4.5% lag | `run.py compare test4` (columns S–M, f1, f1+jump); `run.py model test4 --drives rigid` |
| Sec. VI B | criterion 1.4 / 0.3 / 0.01 / 1.5 / 2.9 / 11.5% vs measured 1.9 / 0.3 / <0.1 / 1.6 / 2.8 / 12.6% | `run.py numbers` (last block) |

## The simulations behind Paper I, and how to rerun them with more cells

All are gray-diffusion rad-hydro (`src/rad_hydro_sim`) in the 1T limit (χ = 1000), 30 K cold start.

| used for | run in the paper | made by | resolution knob | rerun finer |
|---|---|---|---|---|
| Tests 1, 4 shock (Fig. 6, Table III) | `final/test{1,4}/runs/cold_chi1000.npz` (Marshak bath; 1529 / 1546 cells) | `test_misalignment/final_results.py --run test1 cold_chi1000` | cell masses `h_surface`, `h_shock` in `final_results.SPECS` | `run.py sim test1 --refine 1.5` |
| Tests 5, 6 shock | `misalignment/{cu,al}_long/runs/cold_chi1000.npz` (≈2800 / 2400 cells) | `test_misalignment/al_long.py` (`LONG_MAT=cu`/`al`) | its own mesh constants | `run.py sim test5 --refine 1.5` (uses the `final_results` setup of the test: see note 2) |
| Test 2 shock | `theory_extensions/poc2/sim/test2_Dirichlet_h2_*ns.npz` (Dirichlet, already 2× finer) | `theory_extensions/sim_test.py test2 2.0 --h2` | `--h2` only | `run.py sim test2 --bc Dirichlet --refine 3 --t-end 2` |
| Tests 1, 4 ablated-region pressure (Fig. 5) | `theory_extensions/poc2/sim/test{1,4}_Dirichlet_*ns.npz` | `sim_test.py test4 10` | `--h2` | `run.py sim test4 --bc Dirichlet --refine 2 --t-end 10` (the profiles script still reads the poc2 files) |
| Garnier point (Fig. 3) | `theory_extensions/poc1/sim/rho2_N300_*.npz` | `theory_extensions/sim_garnier.py 2 0.25` | `--N_surface 300 --N_shock 1200` | `python src/theory_extensions/sim_garnier.py 2 0.25 --N_surface 600 --N_shock 2400` |
| Gold line G1–G5 (Figs. 2, 4) | `validation_suite/garnier_line/runs/*` | `validation_suite/run_garnier_line.py 1T` | `N` (default 1000; `conv` stage runs 500/1000/2000) | `python src/validation_suite/run_garnier_line.py conv` |

**Notes.**
1. Table I in the paper differs from the stored POC-1 runs in the fourth digit. For example, at ρ₀ = 2 the paper has m_s 1.0183 and p_f 0.9732; the stored runs give 1.0185 and 0.9737. The largest difference is 0.0005, in p_f at ρ₀ = 5. Π−1 and the Eq. (Pi) column agree exactly. The Gray-model session probably re-solved POC-1 with other tolerances in its cloud workspace and did not copy those runs back. Ask that session, or rerun `poc1_scan.py`, before submission.
2. Tests 5 and 6 at `--refine 1` through `run.py sim` use `final_results.SPECS` (h_surface 2e-5, h_shock 3e-4 for Cu; 2e-5, 2e-4 for Al). That is the `final_results` convention, not the exact `al_long.py` mesh the paper's Cu/Al runs used. For a clean convergence study, compare `r1` against `r1.5` / `r2` from the runner, not the paper's file against `r1.5`.
