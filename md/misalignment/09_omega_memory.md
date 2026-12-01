# 09. Why the coupling imprint is large in Test 3 (ω = +0.5) and small in Test 4 (ω = −0.5)

Study of 1 Dec 2026. Code: `src/test_misalignment/omega_memory{,_figures}.py`. Results: `results/misalignment/omega_memory/` (`part1_solver.json`, `part2_runs.json`, `part3_kernel.json`, `part3_prediction.json`, `figures/`). It builds on [01 § 2](01_surface_equilibrium.md) (t/t_eq), [03 §§ 3, 5](03_startup.md) (entropy memory, first ω scan) and [08 § 4](08_photon_leakage.md) (the Hugoniot links).

**Convention.** ρ₀ = 19.32 x^(−ω) g/cm³. Test 3 is ω = +0.5 (dense at the surface) and Test 4 is ω = −0.5 (ρ₀ → 0 at the surface). Tests 1, 3 and 4 share their drive: gold, T_s = 1 HeV (τ = 0), paper bath. Together they are an ω sweep, and ω = ±0.25 was added here. In mass coordinates, ρ₀ ∝ m^(−ν) with ν = ω/(1 − ω), so ν = 1, 1/3, 0, −1/5, −1/3.

## The answer in one paragraph

ω does **not** enter t_eq. The ablated layer, and so its t/t_eq, optical depth, ablated mass and ablation pressure, is the same function of (m, t) for every ω, exactly in the solver and up to O(m_f/m_s) in the runs (§ 1). Every ω therefore goes through the same poorly coupled phase (t/t_eq < 1 before 10 ps, < 7 before 0.1 ns), with the same ablation-pressure deficit. ω enters only through the shock, in two ways (§ 2):

1. **How much mass is shocked during that phase.** m_s ∝ t^a with a = (2+k)/(2+ν), from 0.517 at ω = +0.5 to 0.931 at ω = −0.5.
2. **Whether that mass is still in the shocked region later.** The ablation front eats the oldest shocked matter, and in the ablated layer the radiation resets the entropy. The oldest surviving element at time t was shocked at t·(m_f/m_s)^(1/a): 0.07 ps for Test 3 and 0.54 ns for Test 4, at 2 ns.

Test 3 keeps everything it shocked from 0.07 ps on, so 21% of its shocked mass carries the imprint. In Test 4, everything shocked in the poorly coupled phase has been ablated, so nothing remembers it. The entropy deficit of a surviving element, as a function of its shocking time, is the same for every ω (§ 3). It follows from the ablation-pressure deficit through an exact Hugoniot relation and a linear-response kernel. The kernel is measured here, its constant-drive limit 2/(2+k) is derived, and it predicts the measured deficit of Test 3 to 0.4 points (§ 4). Test 4's misalignment is the patch: an entropy error of −22% in the shocked region against −0.9% from the coupling (§ 5).

---

## 1. The ablated layer, and therefore t_eq, does not depend on ω

**Claim.** In the semi-analytic solution, ρ(m, t), T(m, t) and p(m, t) in the ablated layer do not depend on ρ₀ or ω. Hence neither does t/t_eq.

**Proof.** In Lagrangian mass coordinates (dm = ρ dx), the ablated region obeys

- ∂V/∂t = ∂u/∂m,  ∂u/∂t = −∂p/∂m,  ∂e/∂t + p ∂V/∂t = −∂F/∂m;
- F = −(c / 3κ_m) ∂(aT⁴)/∂m, with κ_m = ρ^λ/(g T^α) per unit mass.

The radiation's σ = κ_m ρ is absorbed by dx = dm/ρ, so only ρ^λ remains. The EOS is e = f T^β ρ^(−μ), p = rρe. The boundary conditions are T(0, t) = T_s(t), p(0, t) = 0, and at the front T → 0 with the front treated as a wall (u = 0 at m_f). That is the subsonic approximation: the shocked matter is infinitely heavy compared with the layer. ρ₀(m) appears nowhere, so the solution, and every quantity built from it, is ω-free.

The code agrees: `SubsonicHeatWave(Tb, tau, g, alpha, lambdap, f, beta, mu, gamma)` has no ρ₀ or ω argument.

The matter's relaxation time per unit mass is

  t_eq = c_v / (4 a c κ_P T³) = β f g T^(α+β−4) ρ^(−(λ+μ)) / (4ac) ∝ T^(−0.9) ρ^(−0.34) (gold).

It is local in (ρ, T), so t/t_eq(m, t) is ω-free. ∎

**Numbers** (`--solver`, each ω's own AblationSolver). Every column agrees to all printed digits for ω = +0.5, +0.25, 0, −0.25, −0.5:

| t | 0.3 ps | 1 ps | 3 ps | 10 ps | 30 ps | 0.1 ns | 0.3 ns | 1 ns | 2 ns |
|---|---|---|---|---|---|---|---|---|---|
| t/t_eq, median over T > T_s/2 | 0.056 | 0.151 | 0.373 | 1.00 | 2.48 | 6.68 | 16.5 | 44.4 | 78.6 |
| t/t_eq, surface | 0.029 | 0.079 | 0.194 | 0.52 | 1.29 | 3.48 | 8.59 | 23.1 | 40.9 |
| optical depth 𝒯 | 0.24 | 0.39 | 0.61 | 0.99 | 1.56 | 2.56 | 4.03 | 6.61 | 8.79 |
| median ρ of the layer [g/cm³] | 0.65 | 0.35 | 0.20 | 0.10 | 0.059 | 0.031 | 0.018 | 0.0095 | 0.0066 |

The layer's density falls as t^(−0.52), so t/t_eq ∝ t^(1 − 0.34·0.52) = t^0.82. **The density that sets t_eq is the expanded ablated plasma's (0.01–1 g/cm³), not ρ₀**, whatever ρ₀ is: 19 g/cm³ in Test 1, 10³–10⁵ g/cm³ at the depths that matter in Test 3.

**The corrections are O(ε), ε ≡ m_f/m_s.** The front is not a wall. It moves through the mass at rate ṁ, which gives the jumps u₋ = u₊ + ṁV₊ and p₋ = p₊ + ṁ²V₊ ([02_patching](02_patching.md), POC-1). Through these, ρ₀ enters the layer at relative order ε. ε is 0.005 in Test 3 at all times (it scales as t^(−1/576)). In Test 4 it is above 1 before 0.1 ns (10.9 at 0.3 ps, 2.5 at 10 ps, 0.97 at 0.1 ns, 0.28 at 2 ns).

In the runs this shows up as follows. Surface matter temperature T_m(0)/T_s, χ = 1, on the same surface mesh (first cell 10⁻⁷ g/cm², 3% growth):

| | 0.1 ps | 1 ps | 10 ps | 0.1 ns | 1 ns |
|---|---|---|---|---|---|
| ω = +0.25 | 0.400 | 0.487 | 0.621 | 0.812 | 0.946 |
| ω = 0 (Test 1) | 0.417 | 0.497 | 0.626 | 0.816 | 0.946 |
| ω = −0.25 | 0.395 | 0.510 | 0.641 | 0.823 | 0.948 |
| ω = −0.5 (Test 4) | 0.357 | 0.488 | 0.651 | 0.836 | 0.951 |

The four agree within 3% from 1 ps on. Test 3's own runs use a coarser first cell (4×10⁻⁷) and read 0.64 at 1 ps; the surface cell's temperature is mesh-sensitive ([01 § 3](01_surface_equilibrium.md)). Test 4 is the outlier where ε ≫ 1. At 0.1 ps it is the coldest, not the best-coupled: the heat wave runs ahead of the shock into gold at its initial density, which near the surface is tiny, and t_eq ∝ ρ^(−0.34) is longer there.

**So the intuition "denser target → more opaque → faster coupling" fails twice.** The layer never has the target's density, and in mass coordinates the opacity's extra power of ρ cancels.

## 2. What ω changes: the mass shocked while the coupling is poor, and whether it survives

**The shock exponent.** The shocked region is the planar piston problem with p(0, t) = p₀t^k (k = c₃ = −43/96 for gold at τ = 0) and ρ₀ = ρ_c m^(−ν). The only dimensional parameters are p₀, ρ_c and t. Dimensional analysis in Lagrangian mass gives

  m_s = C (p₀ / ρ_c)^(1/(2+ν)) t^a,  **a = (2+k)/(2+ν)**. (2.1)

This gives a = 447/864 = 0.5174, 447/672 = 0.6652, 149/192 = 0.7760, 0.8623 and 447/480 = 0.9313 for ω = +0.5 … −0.5, the solver's values to 10⁻¹².

**The surviving window.** At time t the matter with m < m_f(t) has been ablated. Its entropy is no longer the shock's: it is heated by the radiation, which by then holds it near the solution (t/t_eq ≫ 1). The shocked region holds m_f(t) < m < m_s(t). Since m_s(t_s) = m_s(t)(t_s/t)^a, the oldest element still shocked was shocked at

  **t_old(t) = t · ε(t)^(1/a)**, (2.2)

and the fraction of the shocked region shocked before t_* is

  **W(t; t_*) = [(t_*/t)^a − ε(t)] / [1 − ε(t)]**, or 0 if negative. (2.3)

At 2 ns, with t_* = 0.1 ns (t/t_eq = 6.7, the seeding rule of [01 § 4](01_surface_equilibrium.md)):

| ω | a | ε(2 ns) | t_old: (2.2) / run | W(t_* = 0.1 ns) | W(t_* = 30 ps) |
|---|---|---|---|---|---|
| +0.5 (Test 3) | 0.517 | 0.005 | 0.072 / 0.071 ps | 21% | 11% |
| +0.25 | 0.665 | 0.024 | 7.3 / 7.2 ps | 12% | 4% |
| 0 (Test 1) | 0.776 | 0.070 | 65 / 65 ps | 3% | 0 |
| −0.25 | 0.862 | 0.154 | 229 / 232 ps | 0 | 0 |
| −0.5 (Test 4) | 0.931 | 0.280 | 510 / 543 ps | 0 | 0 |

(The "run" values use the run's own heat front at 2 ns.) The right panel of the figure shows the same thing graphically: the mass shocked by t_* (dotted) lies above m_f(t) for ω ≥ 0, and m_f crosses it before 2 ns for ω < 0.

![solver](../../results/misalignment/omega_memory/figures/solver_coupling_and_window.png)

## 3. Verification in the runs: same deficit per shocking time, different window

Cold starts at 30 K on the graded mesh, χ = 1 against χ = 1000 (the solver's one-temperature limit). The coupling imprint is C ≡ A(χ=1)/A(χ=1000), with A = p/ρ^γ. The patch is A(χ=1000)/A_sol. Everything is evaluated over the shocked region [1.5 m_f, 0.97 m_s] at 2 ns. Test 3's runs are test3_on_the_solver's. Tests 1 and 4 are final_results' (cold_chi1000 was rerun here; it was not cached as npz). ω = ±0.25 are new (`run_extra`, Test 1's mesh rules).

| ω | oldest t_s | coupling: mean entropy deficit | coupling: min C | coupling: ρ rms | patch: mean entropy | patch: ρ rms |
|---|---|---|---|---|---|---|
| +0.5 (Test 3) | 0.07 ps | **6.0%** | 0.813 | 6.9% | +0.5% | 0.9% |
| +0.25 | 7 ps | 4.7% | 0.820 | 5.4% | −0.5% | 1.1% |
| 0 (Test 1) | 65 ps | 3.2% | 0.917 | 3.3% | −3.5% | 2.1% |
| −0.25 | 0.23 ns | 1.9% | 0.969 | 2.2% | −10.8% | 6.4% |
| −0.5 (Test 4) | 0.54 ns | **0.9%** | 0.989 | 3.1%* | **−21.6%** | **14.4%** |

\*In Test 4 the 2.4–3.1% density difference between χ = 1 and χ = 1000 comes with a 2.9% pressure difference (front dynamics), not an entropy difference.

**At equal shocking time the deficit is ω-independent.** C(t_s) for ω = +0.5, +0.25 and 0 lie on one curve where they overlap: at t_s = 0.2, 0.3, 0.54, 0.7 and 1 ns, Test 3 / Test 1 read 0.932 / 0.941, 0.947 / 0.950, 0.959 / 0.965, 0.969 / 0.968 and 0.973 / 0.973. Between 20 ps and 1 ns, ω = +0.25 follows Test 3 within 0.5 point. The minimum C, ≈ 0.82, is reached for every ω whose window extends below ~10 ps (+0.5 and +0.25). For the others, the window cuts the curve off before its minimum.

So the mean deficit and the shocked-region misalignment from the coupling fall monotonically with ω (6.0 → 0.9%). Their only cause is the window of (2.2) and (2.3). The patch error grows the other way (0.5 → 22%), because ε = m_f/m_s grows.

![entropy vs omega](../../results/misalignment/omega_memory/figures/entropy_imprint_vs_omega.png)

## 4. The chain: low ablation pressure → entropy 0.83

Links 1–2 (cold matter → low P_a) and 4–6 (Hugoniot, freezing, mapping onto ρ and T) are derived in [08 § 4](08_photon_leakage.md). The missing link was 3, the history kernel from P_a(t) to the shock. It is closed here.

**(i) Freezing.** Behind the shock each element is adiabatic (the change between 0.5 and 2 ns is below 7×10⁻⁵, [03 § 1](03_startup.md)), so A(m, t) = A(m, t_s(m)).

**(ii) The Hugoniot.** For a strong shock with γ = 5/4,

  A₁ = [2/(γ+1)] [(γ−1)/(γ+1)]^γ ρ₀^(1−γ) D², so A/A_sol|_m = (D/D_sol)²|_m.

ρ₀(m) cancels because both shocks cross the same element. Checked to ≤ 0.013 in [08 § 4.6](08_photon_leakage.md).

**(iii) Linear response with self-similar invariance.** Rad-hydro and hydro-only driven by the same boundary pressure agree to 4×10⁻⁹ ([05](05_shocked_region.md)), so A(m) is a functional of the drive history alone. Linearise around the self-similar solution with δ ln p(0, t) = φ(t). The perturbed problem is invariant under t → λt, m → λ^a m. The Green's function therefore depends only on t_s/t′, and

  **δ ln A(t_s) = ∫₀^∞ φ(t_s/x) [−R′(x)] dx**, (4.1)

where R(x) is the response to a step: δ ln p = δ for t < t₁, 0 after, gives δ ln A = R(t_s/t₁) δ.

**The limit of (4.1) for a constant deficit, exactly.** For a constant δ ln p₀ = δ, (2.1) gives D|_m ∝ m/(t_s ρ₀) ∝ p₀^(1/(a(2+ν))), so

  **R(0) = d ln A/d ln p₀|_m = 2/[a(2+ν)] = 2/(2+k) = 192/149 = 1.289**, for every ω. (4.2)

**R(x) measured** (`step_run`): hydro only, drive p_sol(t)(1 − 0.1) for t < t₁, then exact, divided by the ε = 0 run, at 0.5 and 1 ns (identical, as freezing requires):

| | R(x < x_c) | x_c (signal reaches the shock) | R(3) | R(10) | R(30) | tail |
|---|---|---|---|---|---|---|
| ω = +0.5, t₁ = 3 ps, 30 K | 1.286 | ≈ 1.75 | 0.54 | 0.27 | 0.14 | x^(−0.56) |
| ω = 0, t₁ = 3 and 30 ps | 1.288 | ≈ 1.85 | 0.53 | 0.26 | 0.14 | x^(−0.55) |
| ω = −0.5, t₁ = 30 and 100 ps | 1.288 | ≈ 2.0 | 0.51 | 0.24 | 0.16 | x^(−0.59) |

- **(4.2) is confirmed to 0.2%.** The runs with different t₁ collapse onto one R(x), which confirms the self-similar form.
- **The kernel barely depends on ω.**
- **Causality.** R is flat for x < x_c: the drive after t_s/x_c cannot reach the element before the shock does.
- **A finite-strength check.** The same Test 3 runs at 300 K give R(0) = 1.189. Gold at ρ₀ ~ 10⁵ g/cm³ and 300 K has p₀/p₁ ≈ 0.0065, and the general Hugoniot then predicts d ln A/d ln p₁ ≈ 1 − [4γ²/(γ²−1)](p₀/p₁) = 1 − 11.1 × 0.0065 = 0.928, i.e. R(0) ≈ 1.196. At 30 K the correction is 40× smaller. That is why the kernel is taken at 30 K, as in the rad-hydro runs.

**The prediction.** Take φ(t) = ln[p_f(χ=1)/p_f(χ=1000)], the dense-side front pressure of the two Test 3 runs. It is 0.92 at 0.1 ps, 0.84–0.81 from 0.3 to 5 ps, 0.88 at 10 ps, 0.93 at 30 ps and 0.98 at 0.1 ns. Through (4.1) with Test 3's 30 K kernel:

| t_s | 1 ps | 3 ps | 5 ps | 10 ps | 20 ps | 30 ps | 70 ps | 0.1 ns | 0.3 ns | 1 ns | mean | min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C measured | 0.871 | 0.825 | 0.817 | 0.818 | 0.835 | 0.850 | 0.893 | 0.904 | 0.947 | 0.972 | 6.05% | 0.813 |
| C predicted | 0.855 | 0.816 | 0.815 | 0.816 | 0.830 | 0.850 | 0.891 | 0.911 | 0.942 | 0.974 | 6.02% | 0.809 |

Agreement is ≤ 0.9 point from 3 ps to 1 ns. Below 1 ps the prediction is 1.5–3 points deep. That is the matter next to the ablation front, where the stored φ is noisy and the surface mesh matters ([03 § 2](03_startup.md)). The same φ through the same kernel gives ω = +0.25 (mean 4.6% vs 4.7%) and ω = 0 (3.5% vs 3.2%; 0.915 vs 0.923 at 0.1 ns). For ω < 0 it does not apply: before ~0.3 ns, m_heat ≈ m_shock in those runs. The disturbed matter is all heated matter, there is no separate shocked region, and the "drive at the front" is not defined. The patch regime of § 1.

**Why "15% pressure deficit → ~17% entropy deficit" and not 1.29 × 15%.** By (4.1), an element shocked at t_s responds to the drive at t′ < t_s/x_c ≈ t_s/1.8:

- weight R(0) − R(3) ≈ 0.75 on t′ ∈ [t_s/3, t_s/1.8];
- weight R(3) ≈ 0.54 spread over all earlier times, with a tail ∝ x^(−0.56).

The total weight is 1.29, but the drive at very early times is less deficient (0.92–1.0 before 0.1 ps). So the element shocked at 5–10 ps, which sees the 0.3–5 ps plateau through the first weight, ends at ln C ≈ −0.20 ≈ ln Π_min (−0.21). The 0.83 of [03](03_startup.md) is this C ≈ 0.818 times the χ = 1000 residual of the surface mesh (≈ 1.015 at 12–20 mg/cm²).

![kernel and chain](../../results/misalignment/omega_memory/figures/kernel_and_test3_chain.png)

## 5. Test 4

- **t_eq is not shorter in Test 4.** On the solution it is identical (§ 1). In the run the layer is colder than Test 1's below 1 ps, and from ~30 ps it is 3–4% *hotter* than the solution (layer median T_m/T_sol = 1.03 at 27 ps, 1.04 at 0.1 ns). That is the patch acting on the layer itself (ε ≈ 1–1.6 then), not better coupling.
- **The coupling leaves almost no imprint because the window is closed.** At 2 ns the oldest shocked matter dates from 0.54 ns, where t/t_eq ≈ 27. The coupling's mean entropy deficit is 0.9%.
- **The misalignment is the patch.** χ = 1000 against the solver: shock m_s 0.880, mean entropy −21.6%, density rms 14.4%. χ = 1 adds less than 1 point. This is the regime of [02_patching](02_patching.md) and the Test 4 work in the theory extensions: ε = m_f/m_s ≥ 1 before 0.1 ns, and the generalized method takes m_s from 0.871 to 0.962.

## 6. Open

- The kernel's step at x_c (≈ 1.75–2.0 t₁) and its secondary steps (x ≈ 6–8) are acoustic transit and echo times between the driven surface and the shock. They are measured, not derived. A linearised PistonShock in the similarity variable would give R(x) in closed form.
- For ω < 0 the drive deficit before ~0.3 ns is not defined (m_h ≈ m_sh). A two-temperature version of the generalized (patched) model would be needed to predict the small coupling imprint there.
- ω = ±0.25 runs use Test 1's mesh rules and the paper bath without a calibration table.

## Commands

    uv run python -m test_misalignment.omega_memory --solver     # part 1: the solver, 5 omegas
    uv run python -m test_misalignment.omega_memory --runs       # part 2: chi = 1 vs 1000 vs solver
    OMEGA_MEMORY_STEP=3e-12 uv run python -m test_misalignment.omega_memory                     # Test 3 step, 30 K (~18 min)
    OMEGA_MEMORY_STEP=1e-11 OMEGA_MEMORY_EPS=0 uv run python -m test_misalignment.omega_memory  # Test 3 baseline
    OMEGA_MEMORY_STEP=3e-11 OMEGA_MEMORY_TEST=test1 uv run python -m test_misalignment.omega_memory  # Tests 1/4: seconds
    uv run python -m test_misalignment.omega_memory_figures
