# results/final_tests — paper figures, one per test

`<test>_profiles_<t>ns.{png,pdf}`: semi-analytic solution ("analytic") vs 2T diffusion with χ = 1 from a cold start
("diffusion"; 30 K target, final-results mesh and paper bath). Density on log-log; temperature, velocity and
pressure on semi-log x, over the Lagrangian mass. Tests 1–2 at 2 ns, Tests 3–6 at 50 ns.

| test | run |
|---|---|
| 1, 2, 4 | `results/final/<test>/runs/cold_2T.npz` (`final_results.py --run <test> cold_2T`) |
| 3 | `results/misalignment/test3_photon_leakage/runs/long_cold_2T.npz` (to 50 ns, rezoned) |
| 5, 6 | `results/misalignment/{cu,al}_long/runs/cold_2T.npz` |

"IMC" (green): the cold-start IMC run with seed 1, same mesh and bath, drawn on its own cells:

| test | IMC run |
|---|---|
| 1, 2 | `results/final/<test>/runs/cold_imc1.npz` (`final_results.py --run <test> cold_imc1 --t-end 2.05e-9`; 365 s, 536 s) |
| 4 | `results/final/test4/runs/cold_imc1.npz` (to 50 ns; 644 s) |
| 3 | `results/misalignment/test3_photon_leakage/runs/long_cold_imc1_keepab.npz` (to 50 ns, rezoned outside 1.5 m_f(50 ns) only) |
| 5, 6 | `results/misalignment/{cu,al}_long/runs/cold_imc1.npz` |

**Test 3 IMC.** The first long IMC run merged cell pairs everywhere at 2, 7.64 and 29.2 ns. IMC in the merged,
optically thick cells of the ablated layer teleports emission energy, so its heat front ran ahead (the density jump at
~10 instead of 7.7 mg/cm²) and the shocked pressure was 10–20 % high at 50 ns. The figure now uses the rerun from its
1.3 ns state with `--keep-ablated 1.5`: cells inside 1.5 m_f(50 ns) = 11.5 mg/cm² are never merged (only the shocked
region is coarsened; 4.7 h of cloud CPU from 1.3 ns). Its front stays at 0.93–0.95 m_f (50 eV point; old run 1.06 at
50 ns) and the shocked pressure follows the analytic one: median P/P_an over 1.5 m_f–0.9 m_s is 0.97–1.01 at
10–50 ns (old run 1.15 at 50 ns). Close behind the front (1.5–10 m_f) the IMC noise drives sound waves of ±20 % that
come and go on a ~1 ns scale; the 50 ns snapshot happens to sit in a trough (~0.8), while the time average over
30–50 ns is 0.96–0.98. Tests 1, 2, 4–6 are not rezoned.

## The analytic curves near the surface

Near the ablation surface the exact subsonic solution is isothermal (T → 1) with V ∝ 1/ξ, P ∝ ξ and U ∝ ln ξ (an
isothermal free surface has infinite escape speed). Shot inward from the heat front, it is a **separatrix**: a shot
with P_f above the root leaves it at some ξ* and ends with a finite surface pressure P(0) (the analytic density then
flattens); a shot below the root ends with P → 0 or at the sonic point (the integration crashes). The departure point
falls only slowly with the miss, ξ* ∝ (P_f − P_f*)^0.2–0.5, so:

1. the original shooting (fsolve, xtol 1e-8 on P_f) left P(0) ≈ 4×10⁻³ P_f, and the analytic density flattened for
   m ≲ 10⁻² m_f, up to ×25 above the diffusion runs (whose left boundary is P = 0);
2. bisecting P_f to adjacent doubles (`NumericalParameters.P0_bisect`, opt-in, in `menahem_new/subsonic_heat_wave_og.py`)
   fixes Au and Cu down to ~10⁻³ m_f, but in double precision the ODE round-off (~10⁻¹³) pushes the shot off the
   separatrix at ~10⁻² ξ_f for Al, whatever P_f is;
3. **`src/test_misalignment/hiprec_separatrix.py`** therefore re-shoots the same ODE in 200-bit arithmetic
   (python-flint `arb`, radii dropped every step) with an adaptive Bulirsch–Stoer integrator, bisects P_f on the
   departure direction to ~10⁻⁵⁰, and refines ξ_f by a secant on T(surface) = 1. The shots then follow the
   separatrix to ξ ≈ 10⁻¹¹ ξ_f (Al) and 10⁻¹⁴ ξ_f (Au). The profiles (V, V′, P, P′, U on 2000 points from
   10⁻⁸ ξ_f to the front) are saved as `results/patching_poc/separatrix_<label>.npz` (~1–2 min per test), and
   `final_tests_figures.analytic_solver` interpolates them (cubic in log ξ) in place of the double-precision ODE.
   ξ_f moves by +1.1×10⁻⁴ (Al), +1.2×10⁻⁶ (Au), +2×10⁻⁶ (Cu) relative; the shock part is kept as built.

Diffusion / analytic density with the separatrix tables, at m = 0.01, 0.03, 0.1, 1 mg/cm²:

| test | 0.01 | 0.03 | 0.1 | 1 |
|---|---|---|---|---|
| 1 (Au, 2 ns) | 1.12 | 1.09 | 1.06 | 1.04 |
| 2 (Au, 2 ns) | 1.06 | 1.04 | 1.03 | 1.02 |
| 3 (Au, 50 ns) | 1.03 | 1.02 | 1.01 | 1.00 |
| 4 (Au, 50 ns) | 1.15 | 1.13 | 1.12 | 1.08 |
| 5 (Cu, 50 ns) | 1.16 | 1.11 | 1.07 | 1.04 |
| 6 (Al, 50 ns) | 1.23 | 1.17 | 1.13 | 1.07 |

(Al with the old double-precision solver: 0.05, 0.13, 0.41, 1.07.) The residual offsets grow smoothly from the
bulk of the ablated region to the surface; none of them is a surface artifact of the solver any more.

The density axis starts at the decade below the lowest value shown (floor 10⁻⁶ g/cm³; in practice 10⁻⁵).

Regenerate: `cd src && uv run python -m test_misalignment.final_tests_figures [test1 ...]` (needs a LaTeX install with
dvipng and cm-super: the labels are typeset by LaTeX).
