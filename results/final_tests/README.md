# results/final_tests — paper figures, one per test

`<test>_profiles_<t>ns.{png,pdf}`: semi-analytic solution ("analytic") vs 2T diffusion with χ = 1 from a cold start
("diffusion"; 30 K target, final-results mesh and paper bath). Density on log-log; temperature, velocity and
pressure on semi-log x, over the Lagrangian mass. Tests 1–2 at 2 ns, Tests 3–6 at 50 ns.

| test | run |
|---|---|
| 1, 2, 4 | `results/final/<test>/runs/cold_2T.npz` (`final_results.py --run <test> cold_2T`) |
| 3 | `results/misalignment/test3_photon_leakage/runs/long_cold_2T.npz` (to 50 ns, rezoned) |
| 5, 6 | `results/misalignment/{cu,al}_long/runs/cold_2T.npz` |

## The analytic curves near the surface

The analytic curves reach the left edge (0.01 mg/cm²) because the heat-wave part of each solver is rebuilt by
`final_tests_figures.tight_solver` (cached as `results/patching_poc/solver_<label>_bisect.pkl`, ~3 min each):

1. **ODE re-shot at rtol 1e-11, atol 1e-15** (dopri5). At the default tolerance the solution is unconverged for
   m ≲ 0.03 m_f.
2. **P_f bisected to adjacent doubles** (`NumericalParameters.P0_bisect` in `menahem_new/subsonic_heat_wave_og.py`,
   opt-in). The shooting for the free-surface condition P(0) = 0 used to stop at fsolve's xtol = 1e-8 on P_f. Above
   the root P(0) ∝ (P_f − P_f*)^~0.3 (below it the inward integration crashes), so that left a residual surface
   pressure P(0) ≈ 4×10⁻³ P_f, which kept the analytic density finite at the surface: the curve flattened for
   m ≲ 10⁻² m_f, up to ×25 above the diffusion run (whose left boundary is P = 0). Bisection leaves
   P(0) ≈ 10⁻⁴ P_f (Au, Cu).

Diffusion / analytic density at m = 0.01, 0.03, 0.1 mg/cm², before → after step 2:

| test | 0.01 | 0.03 | 0.1 |
|---|---|---|---|
| 3 (Au, 50 ns) | 0.40 → 1.03 | 0.84 → 1.02 | 1.00 → 1.01 |
| 4 (Au, 50 ns) | 0.48 → 1.15 | 0.95 → 1.13 | 1.11 → 1.11 |
| 5 (Cu, 50 ns) | 0.47 → 1.16 | 0.92 → 1.11 | 1.06 → 1.07 |
| 6 (Al, 50 ns) | 0.05 → 0.22 | 0.13 → 0.60 | 0.41 → 1.10 |

Tests 1–2 (2 ns) change by ≲ 6% at the edge. Tests 4–5 now show at the edge the same offset as in the rest of the
ablated region. **Al (test 6)** is not fixed: within ~10⁻¹² of the root the inward integration reaches its noise
floor, P(0) ≈ 10⁻³ for any P_f (dopri5 and dop853 up to rtol 1e-14 alike), so P(0) ≈ 3×10⁻³ P_f remains. Its
analytic curve is drawn only from 10⁻² m_f (0.13 mg/cm² at 50 ns; `ANALYTIC_CUT`). Going further needs a series
start at ξ = 0 or extended-precision integration.

The density axis starts at the decade below the lowest value shown (floor 10⁻⁶ g/cm³; in practice 10⁻⁵).

Regenerate: `cd src && uv run python -m test_misalignment.final_tests_figures [test1 ...]` (needs a LaTeX install with
dvipng and cm-super: the labels are typeset by LaTeX).
