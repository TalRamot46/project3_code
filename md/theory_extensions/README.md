# Theory extensions: what the Shussman–Menahem solver leaves out, and how much each extension recovers

**Start here.** This page summarises the theory-extension study of 25 Nov 2026 on branch `feat/theory-extensions`. It covers what was built, how each piece was validated against rad-hydro, and how much it improves on the original Shussman–Menahem (S–M) solver. The numbered docs elaborate each part, with the figures in place:

| doc | content | status |
|---|---|---|
| [00_intuition.md](00_intuition.md) | **plain-words explanation** of the problem, the two approximations, and the idea behind each POC; one-minute summary | — |
| [01_poc1_coupled_critical_line.md](01_poc1_coupled_critical_line.md) | POC-1: the exactly self-similar *coupled* (un-patched) ablation + shock solution on the critical line ω\*(τ); rad-hydro check at the Garnier point; response to the external review | done, validated |
| [02_poc2_first_order_off_line.md](02_poc2_first_order_off_line.md) | POC-2: the first-order correction off the line (all paper tests): heat-side body force, then the target driven at the moving front | done, validated |
| [03_poc3_two_temperature.md](03_poc3_two_temperature.md) | POC-3: two-temperature (near-LTE) effects: coupling map, slaved interior gap, universality in Λ, decay-law criterion | partial |

## Status at a glance (26 Nov 2026)

> **Validation suite (26 Nov 2026, branch `feat/validation-suite`):**
> - Suite A: the 2T diffusion numerics are verified against the Derei, Krief & McClarren (2024) exact non-equilibrium solutions.
> - Suite B: POC-1 holds to ≤ 0.5% in m_s along the whole Au critical line (G1–G5, ε ≤ 0.35). S–M errs by up to 2.3%.
> - Suite B, 2T: POC-3's G1-trained tables cut the 2T error 15× at G1 and 3–5× at G3 (out of sample). The transfer weakens at τ = 0.
>
> Details: [../validation_suite/README.md](../validation_suite/README.md). Report: `project3_docs/validation_report/main.pdf`.

| piece | kind | state | accuracy against rad-hydro | where |
|---|---|---|---|---|
| Coupled solution on the critical line (POC-1) | closed theory (ODE) | done | shock 0.2%, pressure 0.5% | 01 |
| First order in ε, heat side (body force) | closed theory (linear ODE) | done | heat-region pressure ≤ 1% (Tests 1, 4) | 02 §§1–3 |
| First order in ε, target side | theory + exact target hydro | done | Test 4 shock −13% → −3.7% (2 ns), −0.5% (10 ns) | 02 §5 |
| Second order in ε (Test 4 front lead ≈ 0.6 ε²) | — | **open**; 5 mechanisms ruled out | — | 02 §6 |
| 2T interior gap (slaved 1/Λ) | closed theory | done | 1–6% (χ ≥ 3) | 03 §2 |
| 2T front precursor (inner layer) | closed theory (one ODE, no fit) | done | T_r/T_m 1–3% (T_m ≥ 0.3 T_s) | 03 §13 |
| Inner–outer matching, heat-side pressure | theory (composite) | done, start point converging | δp/p within 0.2–0.6 points | 03 §16 |
| 2T drive at the adiabatic boundary, Φ(Λ), Ψ(Λ) | **empirical tables** (one χ sweep per drive); first analytic estimate | tables work; theory gives 1 − Φ = 0.45–0.5/Λ (∝ 1/Λ ✓) against 0.9/Λ measured | shock ≤ 1–2% at any χ (Garnier, Test 1) | 03 §§8–10, 16 |
| Local vs memory decay of the 2T shock error | closed criterion | done | exponents confirmed | 03 §6 |
| Test 3 early-shocked entropy | data | **waiting for the dense runs** (ingestion validated on Test 1) | — | 03 §14 |

**Path to a closed theory.**
1. Close Φ(Λ): the matched theory already gives 1 − Φ ∝ 1/Λ with coefficient 0.45–0.5 against 0.9 measured (03 §16). The missing factor ≈ 1.8 is most likely the precursor's own time dependence. Once found, the tables become a formula.
2. Explain Test 4's O(ε²) front stretch (02 §6). That removes most of the remaining Test 4 residual.
3. Test 3's dense runs: the early-shocked entropy check.

**The answer in six points.**
1. The S–M solver is the leading term of an expansion in two small groups: **ε = m_f/m_s** (the patch) and **1/Λ ∼ t_eq/t** (radiative equilibrium). Both are powers of t, so every correction is a self-similar profile times a power of t. That makes each correction a *linear ODE*: Menahem's equations linearised, with the time exponents shifted.
2. **The patch error is controlled by c_u ε** (the front's acceleration times ε), not by ε. Its three physical pieces are:
   - the front-frame body force on the ablated plasma;
   - the momentum the front swallows;
   - the swallowing-front jump ṁ_f²V₊.

   With all three, **Test 4's shock error drops from −13% to −3.7% at 2 ns, and from −8% to −0.5% at 10 ns.** The 10–20% excess of the heat-region pressure over S–M is reproduced to ≤1%.
3. On the critical line ω\*(τ) (Garnier's τ = 10/23 at ω = 0; Test 3's neighbourhood at τ = 0) the coupled problem is **exactly** self-similar. The new solver matches rad-hydro to **0.2%** in the shock, where S–M is off by 2%.
4. Two-temperature effects at a given drive **collapse onto one variable Λ = χ (t/t_eq)_{1T}**, independent of χ and t separately. The interior T_r − T_m gap is the slaved 1/Λ term, validated to 1–6%. Whether the 2T shock error decays as 1/Λ (local) or as Λ^{−(1+c_p)/|γ_Λ|} (early-time memory) follows from one criterion. For gold at constant T_s the result is memory, decaying as Λ^{−0.67}: the misalignment study's frozen entropy error, now with an exponent.
5. **2T reaches the shock only through the history of the adiabatic target's boundary** (where radiative heating ends: the density peak, or generally where the radiative flux has fallen below 10⁻³ of the surface flux): exact to 0.03–1% (Garnier, Test 1, Test 4 for χ ≥ 1, Test 3 shock). With universal tables Ψ(Λ), Φ(Λ) it is predictive: the Garnier-point S–M errors of 5–21% become 1–2.5% at out-of-sample χ.
6. **Not yet solved:**
   - **Test 4's heat-front lead (≈ 0.6 ε²)** and the rest of its −3.7% shock residual. It is a quasi-steady, global second-order stretch of the heat profile toward the front. Six mechanisms are ruled out: early memory, conduction, local preheat, finite V₊ as front data, the first-order body force, and the nonlinear static body force (02 §6).
   - **The analytic Φ(Λ).** The inner precursor is solved, and matching it to the outer correction gives the heat-region pressure (03 §16). Carrying it to the adiabatic boundary (the density peak) is the last step to 1 − Φ ≈ 0.9/Λ.
   - **The reduction's validity limit.** Early 2T Test 4 at χ = 0.3 goes supersonic (the heat front reaches the shock), so no adiabatic slab exists there.
   - **Test 3's dense runs.** Ingestion is ready and validated (03 §14).

---

## 0. Benchmark: S–M vs the extended model against rad-hydro (`benchmark.py`, Dirichlet T_s)

![benchmark](../../results/theory_extensions/benchmark.png)

Shock position, sim/model (S–M → extended). Times: 2 ns for Tests 1 and 4, 0.25 ns at the Garnier point.

| case | 1T (χ = 1000) | χ = 3 | χ = 1 | χ = 0.3 |
|---|---|---|---|---|
| Garnier point, ρ₀ = 2 | 1.020 → **1.003** | 0.965 → **0.993** | 0.901 → **0.992** | 0.802 → **0.979** |
| Test 1 | 0.983 → **1.003** | 0.975 → **1.001** | 0.964 → **1.002** | 0.936 → **1.004** |
| Test 4 (2T tables transferred from Test 1) | 0.870 → **0.962** | 0.867 → **0.957** | 0.861 → **0.954** | 0.845 → **0.949** |

What the table shows:
- **2T.** The 2T part of the extension removes the coupling-dependent error everywhere: the extended column hardly depends on χ.
- **Test 4.** The remaining 4–5% is the 1T second-order front structure (open).
- **Garnier at χ = 10** (not in the table): 0.999 → 0.994, i.e. the 1T and 2T errors of S–M partly cancel there.

## 1. The models

| | S–M (`AblationSolver`) | POC-1, on the critical line | POC-2, off the line | POC-3, 2T |
|---|---|---|---|---|
| ablated region | rigid-wall subsonic heat wave, front at rest | same ODE with the front *moving*: one extra initial-condition term, −c₂U_a, in P′(ξ_f) | f₀ + g(t) f₁; f₁ = linearised heat ODE, time exponents shifted by γ = d ln ε/d ln t, body-force source | interior gap T_r − T_m = θ T, θ = H/(4χcaκ_P T⁴), slaved to the 1T heating |
| front | patch: positions continuous, pressure and velocity not | Lagrangian jump conditions of a swallowing front: u₋ = u₊ + ṁ_f V₊, p₋ = p₊ + ṁ_f² V₊ | same | — |
| shocked region | PistonShock with the piston at m = 0, cut at m_f | adiabatic slab driven at m_f, exact similarity ODE | exact 1-D target hydro driven at m_f(t) by the first-order front pressure (seconds) | universal correction curves in Λ |
| free parameters | — | none | none | none in §§2–6 of 03; §5 curves are measured |
| cost | seconds | ~20 s (3–4 fixed-point iterations) | ~10 s | — |

## 2. Improvements over S–M (all against χ = 1000, Dirichlet-T_s rad-hydro unless stated)

| case | quantity | S–M | extended model | doc |
|---|---|---|---|---|
| Garnier point, ρ₀ = 2 (ε = 0.32) | shock m_s, sim/model | 1.018–1.021 | **1.000–1.002** (POC-1) | 01 §5 |
| Garnier point | pressure profile, rms deviation | 4.5% | **0.5%** | 01 §5 |
| Test 4 (ω = −½), 2 ns | heat-region pressure, sim/model | 1.10–1.19 | **0.99–1.01** (POC-2) | 02 §1 |
| Test 4, 10 ns | heat-region pressure | 1.06–1.10 | **1.00–1.01** | 02 §1 |
| Test 4, 0.5 / 2 / 10 ns | shock m_s, sim/model | 0.843 / 0.869 / 0.918 | **0.916 / 0.963 / 0.995** | 02 §5 |
| Test 1 (ω = 0), 1–2 ns | heat-region pressure | 1.013–1.027 | **0.998–1.003** | 02 §1 |
| Test 1, 0.5 / 2 ns | shock m_s | 0.977 / 0.982 | **1.008 / 1.004** | 02 §5 |
| Garnier, χ = 3–100 | interior (T_r−T_m)/T | 0 (1T) | **slaved θ, within 1–6%** | 03 §2 |
| Garnier / Tests 1, 4, χ = 0.3–10 | 2T deficits | — | **collapse on Λ to ≤2% (Garnier), ~10% (τ = 0)**; decay exponent predicted | 03 §§5–6 |
| Garnier, χ = 0.3 / 3 (out of sample), 0.25 ns | 2T shock m_s/m_s,1T | 1 (errors 21% / 5.4%) | **0.806 / 0.956** (sim 0.787 / 0.946) | 03 §9 |
| Test 1, χ = 1 / 0.3 (own boundary history) | 2T shock ratio | 1 (errors 2–13%) | exact to 0.1% (reduction test) | 03 §8 |
| Test 3 | patch | — | **not improved by O(ε)**: ε = 0.5%, c_u = 7/192, corrections < 10⁻⁴ | 01 §4 |
| Test 3, χ = 1 / 10 (own boundary history, existing runs) | 2T shock m_s | errors 1–2% / 0.2% | target/sim **0.990–0.996 / 1.000**; outer adiabat ≤2%; inner (early-shocked) adiabat limited by stored frames | 03 §12 |
| Test 1, χ = 0.3–3 (τ = 0 tables from χ sweep, marker) | 2T shock ratio | errors 2–13% | **≤0.8%** | 03 §10 |

## 3. How the understanding developed (25 Nov)

1. **The heat solution never sees the target.** Its exponents contain neither ω nor ρ₀. Hence a **critical line** ω\*(τ) where m_f/m_s is constant: for Au, 100/199 at τ = 0, and 0 at Garnier's τ = 10/23, whose front exponent 31/23 = 1.348 is his published value. Test 3 sits on the line, which is why S–M fits it.
2. **POC-1 converged at once** (01 §3). On the line, the shocked slab's entropy is a power of m, and the moving front enters the heat ODE through one initial condition. Scanning ρ₀ showed the error is **c_u ε**: at τ = 0 the front barely accelerates (c_u = 7/192) and even ε = 0.5 changes m_s by 0.4%. The closed form Π − 1 ≈ −c_u ε/(1+c_p) for S–M's own pressure step held to ≤5%.
3. **An external review** (Gemini) raised three points, all adopted (01 §6):
   - the front profile is a singular perturbation, so jump conditions are used, not an O(ε²) profile expansion;
   - off the line the density vanishes at the piston, so the jump term scales as ε^{1.28} in Test 4, not ε²;
   - exact 2T similarity for Au needs τ\* = −158/251, outside the 1T domain, so it was dropped.

   The three controls it asked for (Dirichlet T_s, χ = 1000, measure p with m_s) were applied to the Garnier run, which picked the coupled solution.
4. **POC-2, heat side** (02 §§1–4).
   - The linear ODE with shifted exponents reproduces the nonlinear POC-1 slope on the line to 2–3%.
   - Off the line it accounts for all of Test 4's heat-region pressure excess.
   - Comparing *profiles*, not "the pressure at the heat front", was essential; the front value is a poor probe.
   - Test 4's heat-front lead is O(ε²), not O(ε).
5. **POC-2, shock side** (02 §5). The old fix-B target with a rigid heat drive levels off 5.7% off. With the first-order front pressure and the jump term, the residual decays like ε². **The closure parameter θ of `02_patching.md` is no longer needed**; it is f₁.
6. **POC-3** (03).
   - The interior gap is the slaved 1/Λ term.
   - The 2T shock deficit was first read as memory; the collapse in Λ then made it quantitative.
   - The impulse criterion c_p + γ_Λ ≷ −1 predicts local (Garnier) against memory (τ = 0) decay, and both were seen.
   - A drive-only reduction of the early phase failed: at Λ ≲ 3 the drive is a precursor, not a pressure.

## 4. Open items

- **O(ε²) heat-front lead** (Test 4: 0.6 ε²; 16% at 0.5 ns). Needs the inner front problem with finite V₊.
- **A fully analytic target off the line.** Needs a piston boundary layer (V ∝ η^{k_A/γ} → ∞ for ω < ω\*).
- **The 2T heat-front precursor**, so that the O(1/Λ) heat-side correction is finite (03 §3); and the early phase Λ ≲ 3.
- **A null test** at ω\* = 100/199 with a light target. The prediction is no patch error even at large ε.
- **Late-time IMC** is unchanged from the misalignment study: the models were compared with diffusion.

## 5. Code map and recipes (`src/theory_extensions/`, run from that folder)

| file | role |
|---|---|
| `_paths.py`, `au_kwargs.py` | imports without install; gold parameters, T_s = T₀(t/ns)^τ |
| `critical_line.py` | exponents, ω\*(τ) |
| `coupled_critical.py` | POC-1 solver (`MovingFrontHeatWave`, `CriticalShock`, `solve_coupled`) |
| `heat_first_order.py` | first-order system and its linearisation (body-force or 2T-flux source, γ shift) |
| `target_hydro.py` | exact target hydro driven at the moving front (from the legacy fix-B code) |
| `poc1_scan.py`, `sim_garnier.py`, `compare_sim.py`, `poc1_figures.py` | POC-1 scan, rad-hydro runs (chunked, `--chi`), comparison, figure |
| `poc2_heat.py`, `sim_test.py`, `poc2_compare.py`, `poc2_profiles.py`, `poc2_shock.py`, `poc2_figures.py` | POC-2 |
| `poc3_lambda_map.py`, `poc3_chi_sweep.py`, `poc3_collapse.py`, `poc3_tau0_scaling.py`, `poc3_heat.py`, `poc3_drive_test.py`, `gate_tau_star.py` | POC-3 |

```
python poc1_scan.py --tau 10/23 19.32 5 2          # coupled vs patched on the line (~30 s each)
python sim_garnier.py 2 0.25 --chunk_ns 0.05 [--chi 1]   # rad-hydro at the Garnier point (~70 s)
python poc2_heat.py test4 test1                    # first-order heat correction
cd .. && python theory_extensions/sim_test.py test4 10 [--chi 1]   # 1T-limit / 2T runs of a paper test
python poc2_shock.py test4 3000                    # target driven at the moving front
python poc3_collapse.py                            # 2T collapse in Lambda
```

Results: `results/theory_extensions/poc{1,2,3}/` (figures and json tracked; *.npz runs git-ignored and kept on disk).
