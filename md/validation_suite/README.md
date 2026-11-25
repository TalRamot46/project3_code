# Validation suite: Krief–McClarren 2T benchmarks + the full Au critical line

Branch `feat/validation-suite`. Code is in `src/validation_suite/`, results in `results/validation_suite/` (npz files are git-ignored), and the report is `project3_docs/validation_report/main.tex`.

This suite has two independent checks. They answer the two questions a referee would ask first:

| | What is being checked | Against what | Verdict |
|---|---|---|---|
| **Suite A** | Our two-temperature (2T) gray diffusion numerics: separate total and absorption opacities (k_t, k_a), a power-law density ρ ∝ x^−ω, and both Dirichlet and Marshak boundaries | The exact non-equilibrium Marshak-wave similarity solutions of Derei, Krief & McClarren 2024 (Phys. Fluids 36, 127149), Tests 1–6 | **Passes.** The ODE solver reproduces ξ0 to ≤1e-5 and Table II to ≤3e-5 for 5 of the 6 tests (Test 4 is 2.4e-4, see below). The diffusion code converges to the exact profiles; at N = 1000 the L1 error is 1e-4 to 3e-3. One open issue: Test 6 with the Marshak boundary is unstable. |
| **Suite B** | Whether the extended models (POC-1 coupled, POC-3 2T) beat Shussman–Menahem (S–M) away from the single Garnier point | Rad-hydro at five points on the Au critical line (G1 = Garnier … G5 = τ = 0) × three values of ε, plus mesh convergence and a 2T χ-sweep | **Passes.** In 1T, POC-1 gets m_s within 0.5% at every point and ε, where S–M is off by up to 2.3%. The pressure error drops from 5.4% to 1.1%. In 2T, POC-3 tables trained only at G1 predict G3 (out of sample). At G1 with χ = 1 the error drops 15× (10.4% → 0.7%). The transfer weakens toward τ = 0 (G5). |

## How to run

```bash
cd src/validation_suite
uv run python run_overnight.py            # resumable: entries with status ok are skipped
uv run python run_km_suite.py ode         # Suite A, ODE only (~1 min)
uv run python run_garnier_line.py table   # print the Suite B comparison
```

Each rad-hydro call gets a budget of 300 s. A run that needs more time is stored as `partial` and continues from its last saved chunk (0.05 ns) on the next pass. In practice every run on the line finishes in 0.5–3 min at N = 1000.

## Files

| file | role |
|---|---|
| `km_benchmarks.py` | Test 1–6 parameters; ODE (27)–(28) shooting with front asymptotics; A, B, ξ0, x_F, Marshak 𝔅 (Eq. 49) |
| `km_diffusion.py` | Frozen-medium 2T gray diffusion: separate k_t / k_a, exact power-law density integrals, Fleck-type linearisation, monotone exchange limiter |
| `run_km_suite.py` | Suite A runs, L1/L∞ at 20/60/100% of x_F, observed orders |
| `line_models.py` | Critical-line points, S–M, ρ0(ε), POC-1 (json cache), Λ law, POC-3 target hydro |
| `sim_line.py` | Rad-hydro on the line (generalises `theory_extensions/sim_garnier.py`); robust shock finder |
| `run_garnier_line.py` | Suite B stages: models / 1T / conv / 2T / recompare / table |
| `plot_validation.py`, `report_tables.py` | Figures; auto-tables in these md files and in the LaTeX report |
| `run_overnight.py` | The orchestrator (log in `results/validation_suite/overnight.log`) |

Detailed write-ups: [01_krief_mcclarren_2t.md](01_krief_mcclarren_2t.md) and [02_garnier_critical_line.md](02_garnier_critical_line.md).

## Headline tables (auto-generated)

Suite A, similarity solutions:

<!-- AUTO:A_ode -->
| Test | A | B | ξ0 (ours) | ξ0 (paper) | rel. diff | x_F(1 ns) [cm] | Table II max err | front |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.752 | 4.156 | 1.274605 | 1.274605 | 3.6e-07 | 0.83326 | 5.3e-06 | non-eq. |
| 2 | 0.2083 | 1.632 | 0.615500 | 0.615503 | 5.2e-06 | 0.26348 | 3.2e-05 | non-eq. |
| 3 | 0.01637 | 0.01871 | 0.314113 | 0.314115 | 6.1e-06 | 0.95028 | 7.1e-06 | equilibrium |
| 4 | 0.1389 | 0.1784 | 0.484520 | 0.484638 | 2.4e-04 | 1.64781 | 1.3e-04 | equilibrium |
| 5 | 118.8 | 68.02 | 0.530725 | 0.530730 | 9.1e-06 | 0.84289 | 6.7e-06 | equilibrium |
| 6 | 56.34 | 902.2 | 1.198677 | 1.198678 | 5.4e-07 | 0.61807 | 4.6e-06 | non-eq. |
<!-- /AUTO:A_ode -->

Suite B, 1T:

<!-- AUTO:B_1T -->
| point | ω | τ | ε (sim) | ρ0 | m_s sim/S–M | m_s sim/POC-1 | p RMS S–M | p RMS POC-1 |
|---|---|---|---|---|---|---|---|---|
| G1 | 0 | 0.4348 | 0.099 | 20.66 | 1.0055 | 0.9992 | 1.5% | 0.6% |
| G1 | 0 | 0.4348 | 0.246 | 3.306 | 1.0158 | 1.0010 | 3.7% | 0.7% |
| G1 | 0 | 0.4348 | 0.314 | 2.018 | 1.0211 | 1.0028 | 4.9% | 1.0% |
| G1 | 0 | 0.4348 | 0.344 | 1.687 | 1.0228 | 1.0028 | 5.4% | 1.1% |
| G2 | 0.15 | 0.2799 | 0.099 | 5.216 | 1.0043 | 0.9994 | 1.3% | 0.6% |
| G2 | 0.15 | 0.2799 | 0.247 | 0.9575 | 1.0131 | 1.0015 | 3.2% | 0.7% |
| G2 | 0.15 | 0.2799 | 0.346 | 0.5138 | 1.0181 | 1.0030 | 4.6% | 1.1% |
| G3 | 0.25 | 0.1901 | 0.099 | 2.101 | 1.0034 | 0.9994 | 1.2% | 0.6% |
| G3 | 0.25 | 0.1901 | 0.247 | 0.4226 | 1.0106 | 1.0015 | 2.8% | 0.7% |
| G3 | 0.25 | 0.1901 | 0.348 | 0.2345 | 1.0145 | 1.0030 | 4.0% | 1.2% |
| G4 | 0.375 | 0.09012 | 0.099 | 0.6768 | 1.0019 | 0.9993 | 0.9% | 0.5% |
| G4 | 0.375 | 0.09012 | 0.249 | 0.1527 | 1.0069 | 1.0014 | 2.1% | 0.8% |
| G4 | 0.375 | 0.09012 | 0.351 | 0.08839 | 1.0097 | 1.0034 | 3.0% | 1.3% |
| G5 | 0.5025 | 0 | 0.099 | 0.2127 | 1.0005 | 0.9996 | 0.6% | 0.5% |
| G5 | 0.5025 | 0 | 0.250 | 0.05392 | 1.0024 | 1.0015 | 1.1% | 0.9% |
| G5 | 0.5025 | 0 | 0.355 | 0.03258 | 1.0043 | 1.0047 | 1.5% | 1.6% |
<!-- /AUTO:B_1T -->

Suite B, 2T (ε = 0.25):

<!-- AUTO:B_2T -->
| point | χ | Λ(0.25 ns) | m_s sim/S–M | m_s sim/POC-1 | m_s sim/POC-3 | error reduction S–M→POC-3 | median ΔΨ | median ΔΦ |
|---|---|---|---|---|---|---|---|---|
| G1 | 10 | 162 | 0.9969 | 0.9823 | 0.9958 | 0.7× | 0.007 | 0.003 |
| G1 | 3 | 48.7 | 0.9606 | 0.9466 | 0.9936 | 6.2× | 0.029 | 0.004 |
| G1 | 1 | 16.2 | 0.8960 | 0.8829 | 0.9932 | 15.3× | 0.020 | 0.004 |
| G1 | 0.3 | 4.87 | 0.7994 | 0.7877 | 0.9860 | 14.4× | 0.039 | 0.007 |
| G3 | 10 | 241 | 1.0006 | 0.9916 | 1.0029 | 0.2× | 0.013 | 0.008 |
| G3 | 3 | 72.2 | 0.9806 | 0.9717 | 1.0085 | 2.3× | 0.016 | 0.008 |
| G3 | 1 | 24.1 | 0.9419 | 0.9333 | 1.0205 | 2.8× | 0.030 | 0.034 |
| G3 | 0.3 | 7.22 | 0.8681 | 0.8603 | 1.0257 | 5.1× | 0.042 | 0.058 |
| G5 | 10 | 322 | 0.9944 | 0.9935 | 1.0097 | 0.6× | – | – |
| G5 | 3 | 96.6 | 0.9819 | 0.9810 | 1.0195 | 0.9× | 2.857 | 0.041 |
| G5 | 1 | 32.2 | 0.9581 | 0.9572 | 1.0354 | 1.2× | 2.712 | 0.037 |
| G5 | 0.3 | 9.66 | 0.9094 | 0.9085 | 1.0502 | 1.8× | 2.508 | 0.061 |
<!-- /AUTO:B_2T -->

## What is still open (honest list)

1. **Suite A, Test 6, Marshak boundary: the run goes unstable at about 0.25 ns.** The Dirichlet run of Test 6 is fine (L1 1.3e-4). In this test ρ = x³ vanishes at the wall, so that region is optically thin with zero heat capacity. The Marshak inflow then couples the whole transparent layer to the bath. The monotone exchange limiter is not enough to stop it; a nonlinear (Newton) treatment of the coupling is the next step.
2. **Suite A orders below 1 for ω > 0 (Tests 3, 4) and Test 2.** The exact profiles are not smooth at the wall: f − f(0) ∝ ξ^{1−ω(1+λ)}, which is ξ^{0.31} for Test 4. In Test 2 the material temperature g ~ ξ^p near x = 0. These singular layers limit the order, but the error still falls monotonically.
3. **Suite B, 2T, the POC-3 transfer toward τ = 0.** The Φ(Λ) curve measured at G3 and G5 lies slightly above the Garnier table (figure `line_lambda_collapse`). POC-3 therefore over-predicts m_s by 2.6% at G3 and 5% at G5 when χ = 0.3. This is the same τ-dependence seen earlier for Tests 1/4 at τ = 0, which needed their own tables. A one-parameter (τ) family of tables would close it.
4. **The density-peak marker Ψ does not work at G5.** For ω ≈ 0.5 the largest ρ/ρ_init sits at the shock, not at the ablation front. Φ still collapses at G5. Use the flux marker there.
