# results/final_tests — paper figures, one per test

`<test>_profiles_<t>ns.{png,pdf}`: semi-analytic solution ("analytic") vs 2T diffusion with χ = 1 from a cold start
("diffusion"; 30 K target, final-results mesh and paper bath). Density on log-log; temperature, velocity and
pressure on semi-log x, over the Lagrangian mass. Tests 1–2 at 2 ns, Tests 3–6 at 50 ns.

| test | run |
|---|---|
| 1, 2, 4 | `results/final/<test>/runs/cold_2T.npz` (`final_results.py --run <test> cold_2T`) |
| 3 | `results/misalignment/test3_photon_leakage/runs/long_cold_2T.npz` (to 50 ns, rezoned) |
| 5, 6 | `results/misalignment/{cu,al}_long/runs/cold_2T.npz` |

The analytic curves reach the left edge (0.01 mg/cm²) because the heat-wave part of each solver is re-shot at
rtol 1e-11, atol 1e-15 (`final_tests_figures.tight_solver`; cached as `results/patching_poc/solver_<label>_tight.pkl`).
At the default tolerance the solution is unconverged for m ≲ 0.03 m_f, and the old helper cut it at 2×10⁻³ m_f.
Re-shooting changes ξ_f and P_f by ~2×10⁻⁶ (Au, Cu) and ~6×10⁻⁴ (Al); the shock part is unchanged.

Regenerate: `cd src && uv run python -m test_misalignment.final_tests_figures [test1 ...]` (needs a LaTeX install with
dvipng and cm-super: the labels are typeset by LaTeX).
