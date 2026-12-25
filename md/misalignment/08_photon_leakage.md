# 08 — Photon leakage: is there heat conduction in Test 3's shocked region? (24 Nov 2026)

Study `test3_photon_leakage`. It asks one question that the earlier docs had not settled, and follows it to 50 ns:

> The solver treats the shocked region as isentropic. Could photons leaking past the ablation front conduct heat into the shocked gold and change its entropy? If so, that would be a misalignment cause alongside the entropy argument of [03_startup.md](03_startup.md).

**Answer.**

1. **No leakage (2T diffusion).** Past the heat front the radiative flux F falls by 10³ within 0.012–0.03 m_f, and it reaches 10⁻¹² TW/cm² (numerical zero) by ≈ 1.05–1.08 m_f.
   - Over the age t, conduction deposits H = t(−∂F/∂m)/e ≈ 10⁻¹² of the internal energy of the shocked gold.
   - The shocked gold sits at ~0.1–0.2 eV, so aT⁴ is negligible there.
   - The only non-equilibrium beyond the front is a precursor foot a few percent of m_f thick, with T_r/T_m ≤ 2.7.
2. **The shocked region's density error is an adiabat error set at shock passage** (derivation, § 4). The cold-start errors are ρ +17 %, T −8 % and P ≈ 1. The chain:
   - At 3–30 ps the matter at the front is cooler than the solver's one temperature (T_m/T_sol = 0.53 at 3 ps). The ablation pressure P_a is therefore low (0.84).
   - The shock is slower: D_s/D_s,sol = 0.91 at the same mass.
   - By the strong-shock Hugoniot (γ = 5/4 exactly for this EOS), the element lands on the adiabat A/A_sol = (D_s/D_s,sol)² = 0.83, measured 0.83–0.84.
   - The adiabat is then frozen, while P re-equilibrates to the solver's. So ρ/ρ_sol = (D_s/D_s,sol)^−1.6 = 1.17 and T/T_sol = (D_s/D_s,sol)^+0.86 = 0.92, matching the measured values to ≤ 0.01 in the region shocked before 30 ps, at 2, 10 and 50 ns.
3. **It is not numerical** (for 2T). Halving the cells leaves A, ρ and T in the shocked region unchanged to ≤ 0.1 %, and the created entropy at 3–30 ps to ≤ 0.001. The relay start, on the same mesh, removes the deficit (A ≈ 1.00–1.02).
4. **At late times** the deficit only shrinks in y: it occupies y ≲ (t_neq/t)^0.517 with t_neq ≈ 1 ns, i.e. y ≲ 0.13 at 50 ns. In mass coordinates it is permanent.

This extends cause **C** of the [README](README.md) to 50 ns, gives it a quantitative mechanism, and excludes photon leakage as a separate cause.

**Where things are**

| what | where |
|---|---|
| runs (driver, rezoning, checkpoints, resume) | `src/test_misalignment/test3_photon_leakage.py` |
| figures, tables, the Test 3 page | `src/test_misalignment/test3_photon_leakage_figures.py` (plus `_entropy.py`: the chain and the derivation, `_zoom.py`) |
| run data (untracked) | `results/misalignment/test3_photon_leakage/runs/long_<start>_<physics>[_h2].{npz,json}`, `..._state<k>.npz` |
| figures and tables | `results/misalignment/test3_photon_leakage/figures/` |
| interactive page | `figures/slider/` = claude.ai artifact "Final results — Test 3 … to 50 ns" (`bc2ff6cf-3e6e-4e63-bcf4-63d7b0ae31b0`) |
| the six "Final results" pages (y-axis switch, flux and H panels, x = m / m/m_s / m/m_f) | template `src/test_misalignment/slider_template.html` |

The driver builds on `final_results.py` and `final_figures.py` ([07_final_results.md](07_final_results.md); merged into `feat/sn-module` on 25 Nov).

---

## 1. The runs

| run | start | to | cells | steps | wall (2 cores) | energy error |
|---|---|---|---|---|---|---|
| `long_cold_2T` | cold, t = 0 | 50 ns | 1846 → 834 | 4.06 M | 1.14 h | 9×10⁻¹⁴ |
| `long_relay_2T` | relay (χ = 1000 to 0.1 ns) | 50 ns | 1846 → 834 | 3.15 M | 0.87 h | 2×10⁻¹³ |
| `long_cold_2T_h2` | cold, all cell masses halved | 2 ns | 2951 | 3.45 M | 1.22 h | 6×10⁻¹⁴ |
| `long_cold_imc1` | cold | 50 ns | 1846 → 834 | 3.97 M | 4.9 h | 5×10⁻¹⁰ |
| `long_relay_imc1` | relay | 50 ns | 1846 → 834 | 2.98 M | 3.6 h | 5×10⁻¹⁰ |

The protocol is the final one ([07](07_final_results.md)): 30 K target, graded log-mass mesh (first cell 10⁻⁴ mg/cm², 3 % growth, equal 2.16×10⁻² mg/cm² cells to 1.5 mg/cm², then 0.3 % growth to 0.3 mg/cm²), paper bath, IMC with 2000 + 2000 packets and a census of 20 000. `relay_2T` reproduces the step count of the final `relay_2T` run exactly (1 544 830 steps to 2 ns).

**Why rezoning.** Test 3's first cells set dt ≈ 2×10⁻¹⁵ s at 2 ns. On the 2 ns mesh, reaching 100 ns would take ~7×10⁷ steps (~30 h for 2T, ~80 h for IMC).
- The solution is self-similar with m_s ∝ t^0.517, so cells can grow with it.
- At 2, 7.64 and 29.2 ns (×3.82 in time, ×2 in m_s), neighbouring cells are merged in pairs, so the resolution in y = m/m_s stays fixed.
- Cold cells of the stage's cap (initial ρ₀x^−ω profile at rest, 30 K) are appended to 1.15 m_s at the next rezone.
- Merging conserves mass, internal energy and radiation energy exactly. The merged nodes' kinetic energy is dropped: 3×10⁻⁴, 6×10⁻⁴ and 1.5×10⁻³ of the total energy at the three rezones.
- Each rezone makes dt ~2.3× larger and the cost per step ~2× smaller. The 2→50 ns span cost 1.7 M steps for 2T.

Supervisor's request was 100 ns; Tal moved it to 50 ns to halve the IMC cost.

**Checkpoints.** States are saved at 3, 10 and 30 ps, at 0.1, 0.3, 0.7 and 1.3 ns, and at 4, 15 and 40 ns. A run killed in the middle (the cloud workspace stops background jobs) loses at most one segment and resumes from the same command. Restarting IMC from a checkpoint re-initialises the census from E_rad.

**Artefact.** In the profiles after 2 ns, each rezone leaves a 1–2 cell spike in ρ and T where the smeared shock sat at the rezone time. For example, at 5 ns the spike is at y ≈ (2/5)^0.517 ≈ 0.62. These spikes are the merge across the shock, not physics.

## 2. Is there radiative conduction past the front?

The flux is evaluated from each profile exactly as the 2T solver does: Rosseland diffusion with the matter temperature in the opacity and no flux limiter.

F = −(c/3σ_R) ∂(aT_r⁴)/∂x = −(c a g T_m^α / 3ρ^λ) ∂T_r⁴/∂m, &nbsp; (Au: g = 1.111×10⁻¹³, α = 1.5, λ = 0.2, cgs-K)

For the solver T_r = T. In its ablated region this is its own flux; in the shocked region it is the flux that the solver's temperature profile would drive and the solver neglects. The heating it would do is measured by

**H = t·(−∂F/∂m)/e**, with e = p/(rρ): the specific energy the flux divergence deposits over the age t, over the local specific internal energy. |H| ≪ 1 means conduction cannot change the entropy in the time available.

**The ablated layer over m/m_f(t)** ([test3_ablation_flux.md](../../results/misalignment/test3_photon_leakage/figures/test3_ablation_flux.md)):

| | F(0.3 m_f) [TW/cm²] at 0.2 / 2 / 50 ns | F(m_f)/F(0.3 m_f) | 10⁻³ decay length past m_f |
|---|---|---|---|
| solver | 5.29 / 2.05 / 0.545 | 0.030 just inside m_f, then 0 continuously | — (front is a jump) |
| 2T, cold | 5.17 / 2.03 / 0.552 | 0.022 / 0.007 / 0.017 | 0.012–0.032 m_f |
| 2T, relay | 5.16 / 2.03 / 0.552 | 0.094 (0.2 ns, just after χ: 1000 → 1) / 0.014 / 0.018 | 0.014–0.046 m_f |

- Inside the layer, F/F(0.3 m_f) is a single curve at all times, and the 2T flux sits on it within ~1 %.
- At 0.1 ns the cold-start flux is 3–8 % below the solver's across the layer.
- Past the front the 2T flux is a **precursor foot**: T_r/T_m reaches 2–2.7 within ~0.05 m_f, and F < 10⁻¹² TW/cm² beyond ~1.08 m_f.

![flux in the ablated layer over m/m_f](../../results/misalignment/test3_photon_leakage/figures/test3_ablation_flux.png)

![flux over y, 0.1–5 ns, solver vs 2T cold](../../results/misalignment/test3_photon_leakage/figures/test3_shocked_zoom_flux.png)

**In the shocked region** (2 y_f < y < 0.95, cold 2T):

| t | max \|F\| [TW/cm²] | max \|H\| | T_m [mHeV] | max T_r/T_m |
|---|---|---|---|---|
| 0.5 ns | 2×10⁻¹⁷ | 7×10⁻¹³ | 1.52 | 1.000 |
| 2 ns | 9×10⁻¹⁸ | 1×10⁻¹² | 1.55 | 1.000 |
| 10 ns | 6×10⁻¹⁷ | 5×10⁻¹² | 1.56 | 1.000 |
| 50 ns | 2×10⁻¹⁷ | 5×10⁻¹² | 1.56 | 1.000 |

The solver's own (neglected) shocked-region flux is ~10⁻¹⁸ TW/cm².

![|F|, |H| and T_r/T_m over y](../../results/misalignment/test3_photon_leakage/figures/test3_y_flux.png)

**Conclusion:** in diffusion there is no photon leakage into the shocked region and no conductive entropy change. This agrees with [05 § 2](05_shocked_region.md), where rad-hydro equals hydro to 4×10⁻⁹ when driven by the same p_f. The IMC T_r tally is zero or noisy in some cells, so the Rosseland formula is not applied to IMC. IMC's own leakage needs the net-flux tally (§ 7).

## 3. The profiles to 50 ns

![Test 3 at 50 ns, whole domain](../../results/misalignment/test3_photon_leakage/figures/test3_profiles_50ns.png)

![the shocked region over y, 0.1–5 ns](../../results/misalignment/test3_photon_leakage/figures/test3_shocked_zoom_profiles.png)

![ratios to the solver over y, 0.2–50 ns](../../results/misalignment/test3_photon_leakage/figures/test3_y_ratios.png)

**Cold 2T at 2 ns, ratios to the solver at the same m** (m/m_f = mass over the solver's heat front):

| m/m_f | 0.2–0.8 | 0.95 | 0.98 | 1.02 | 1.05–1.5 | 3 | 5 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| ρ | 1.02–1.03 | 1.11 | 1.47 | 0.32 | 0.91–0.96 | 1.07 | 1.13 | **1.17** | 1.10 | 1.03 |
| P | 1.01 | 1.01 | 1.02 | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |
| T | 0.99–1.00 | 0.95 | 0.86 | 5.4 | 1.02–1.05 | 0.96 | 0.93 | **0.92** | 0.95 | 0.98 |
| ρ, relay | 1.00–1.02 | 1.08 | 1.29 | 0.06 | 0.98 | 0.99 | 0.99 | 0.99 | 1.00 | 1.01 |

The columns 0.98 and 1.02 straddle the front cliff, where ρ jumps by 10⁵. They are one-cell samples: the simulated front sits at 0.9855 m_f, and the equal cells there are 0.015 m_f wide. Under h/2 they change (§ 5). Everything else is converged.

- **The ablated layer** agrees to 2–4 % in ρ and ~1 % in P and T.
- **At 50 ns**, everything except the outermost plasma (m ≲ 0.1 mg/cm²) agrees on the scale of the whole domain. There the solver's ρ and u flatten: this is its surface regularisation (P(0) ≠ 0; [fitting status](../../../project3_docs/fitting/README.md)), while the simulation keeps expanding.
- **The shocked-region error** survives at y ≲ 0.2 with the same shape as at 2 ns.

## 4. Where the entropy error comes from: the derivation

The chain, link by link. Each link is derived for this EOS and then checked against cold 2T (`test3_photon_leakage_figures --only entropy`, which writes [test3_derivation.png](../../results/misalignment/test3_photon_leakage/figures/test3_derivation.png) and [test3_derivation.md](../../results/misalignment/test3_photon_leakage/figures/test3_derivation.md)):

> cooler matter at the front → low ablation pressure P_a → slow shock D_s → strong-shock Hugoniot puts the element on a low adiabat A → A is frozen → P re-equilibrates → ρ high and T low in the fixed ratio of exponents −0.80 : +0.43, P unchanged

### 4.1 The EOS, the adiabat A and the two exponents

Gold in Test 3: e = f T^β ρ^−μ and p = rρe, with β = 1.6, μ = 0.14, r = 0.25. Hence

  **p = (γ − 1) ρ e, γ = 1 + r = 5/4**, and **p = r f T^β ρ^(1−μ)**. (EOS)

- **The adiabat.** Along an adiabat de = −p dV with V = 1/ρ. Using e = pV/r, this gives (V dp + p dV)/r = −p dV, so V dp = −γ p dV and

  **A ≡ p/ρ^γ is constant on adiabats.** (4.1)

  Equivalently, with the same substitution, T ds = de + p dV = (V dp + γ p dV)/r = e d ln(p V^γ) = e d ln A, so ds = (e/T) d ln A: the entropy is a monotonic function of A alone. A changes only through heat exchange (§ 2: ≈ 10⁻¹² here) or a shock.
- **ρ and T at given (P, A).** Eliminating with (EOS):

  ρ = (P/A)^(1/γ),  T^β = P/(r f ρ^(1−μ))  ⇒

  **ρ/ρ_sol = (P/P_sol)^(1/γ) (A/A_sol)^(−1/γ)**,  **T/T_sol = (P/P_sol)^((γ−1+μ)/(βγ)) (A/A_sol)^((1−μ)/(βγ))** (4.2)

  with −1/γ = −0.800 and (1−μ)/(βγ) = +0.430.

### 4.2 Link 1: the matter at the front is cooler than the solver assumes

The solver is one-temperature (T_m = T_r ≡ T). In the simulation the matter exchanges energy with the radiation only by absorption and emission (plus its own compression work):

  ρ c_v ∂T_m/∂t = c σ_a a (T_r⁴ − T_m⁴) + … ⇒ T_m relaxes to T_r on t_eq = ρ c_v / (4 a T³ c σ_a).

While t ≲ t_eq on the solver's own profile (t_* ≈ 10 ps for gold; [01 § 2](01_surface_equilibrium.md)), the matter at the front lags. At 0.98 of the front (cold 2T over the solver):

| t | 3 ps | 10 ps | 30 ps | 0.1 ns | 0.3 ns | 1 ns |
|---|---|---|---|---|---|---|
| T_m/T_sol | **0.53** | 0.62 | 0.73 | 0.84 | 0.93 | 1.02 |
| T_r/T_sol | 1.28 | 1.20 | 1.16 | 1.12 | 1.09 | 1.10 |
| ρ/ρ_sol | 2.88 | 2.37 | 1.86 | 1.52 | 1.26 | 0.99 |

The radiation is *hotter* than the solver's single temperature and the matter *colder*. The cold matter is also denser, but not enough to make up the pressure: at fixed P, (EOS) would require ρ ∝ T^(−β/(1−μ)) = T^(−1.86), i.e. 3.2× at T_m = 0.53, while the actual density is 2.9×.

### 4.3 Link 2: the ablation pressure is low

The pressure is continuous across the front, and on its hot side it is the matter's, P_a = r f T_m^β ρ^(1−μ) (EOS). Linearising:

  **δ ln P_a = β δ ln T_m + (1 − μ) δ ln ρ**. (4.3)

With T_m low and ρ only partly compensating, P_a falls. Measured on the dense side of the front (1.2 m_h, where P has its shocked-region value), Π_a ≡ P_a/P_a,sol is:

| t | 3 ps | 5 ps | 10 ps | 20 ps | 30 ps | 0.1 ns | 0.3 ns | 1 ns |
|---|---|---|---|---|---|---|---|---|
| Π_a | **0.835** | 0.842 | 0.872 | 0.901 | 0.926 | 0.969 | 0.993 | 1.000 |

### 4.4 Link 3: the shocked region carries P_a to the shock

The shocked region is subsonic and almost isobaric: in the solver, P(0.99 m_s)/P(m_f) = 0.999 at every t. The simulation's shocked-region pressure (median over 0.5–0.9 m_sh) follows Π_a: 0.843, 0.846, 0.858, 0.882, 0.904, 0.952 and 0.979 at the times above. It lags by the sound-crossing time of the shocked layer, τ_ac = ∫_{m_f}^{m_s} dm/(ρ c_s) = 0.525 t; this ratio is the same at every t in the self-similar solution. The shock therefore sees a pressure history, not the instantaneous P_a:

- At 3–10 ps the drive has just started, and the shock's pressure equals P_a within 1 %.
- At 0.1–1 ns the shock still carries the memory of the earlier, lower drive.

The exact form of this memory is the one link not derived here: the kernel K below.

### 4.5 Link 4: the shock is slower — strong-shock Rankine–Hugoniot

The target is cold gold at 30 K: P₀/P₁ ~ 10⁻⁴, so the shock is in the strong limit, with the exact γ = 5/4 of (EOS). For a shock of speed D_s into matter at rest with density ρ₀(m):

  **ρ₁ = ρ₀ (γ+1)/(γ−1) = 9 ρ₀,  u₁ = 2D_s/(γ+1),  P₁ = 2 ρ₀ D_s²/(γ+1)**. (RH)

In Lagrangian mass, dm_s/dt = ρ₀ D_s. Two shocks passing the same element m see the same ρ₀(m), so

  **D_s/D_s,sol |_m = (dm_sh/dt)_sim / (dm_s/dt)_sol |_m**,  and from (RH)  **(D_s/D_s,sol)² = P₁/P₁,sol |_m**. (4.4)

Measured from the simulated shock trajectory m_sh(t), as a spline in (ln t, ln m), against the solver's m_s = C t^a with a = 0.51736:

| shock at t | 3 ps | 5 ps | 10 ps | 20 ps | 30 ps | 0.1 ns | 0.3 ns | 1 ns |
|---|---|---|---|---|---|---|---|---|
| m_sh/m_s | 0.965 | 0.959 | 0.952 | 0.951 | 0.952 | 0.962 | 0.974 | 0.985 |
| D_s/D_s,sol at the same m | **0.909** | 0.908 | 0.911 | 0.917 | 0.922 | 0.940 | 0.959 | 0.980 |
| (D_s/D_s,sol)² | **0.827** | 0.825 | 0.829 | 0.841 | 0.851 | 0.884 | 0.920 | 0.960 |

### 4.6 Link 5: the shock puts the element on a low adiabat

From (RH) and (4.1), the adiabat created at the shock is

  **A₁ = P₁/ρ₁^γ = [2/(γ+1)] [(γ−1)/(γ+1)]^γ ρ₀^(1−γ) D_s²** ⇒ **A/A_sol |_m = (D_s/D_s,sol)² |_m**. (4.5)

The adiabat depends on the shock speed and the local upstream density alone, and ρ₀(m) cancels in the ratio. Compared with the adiabat measured just behind the shock at the same time (A/A_sol over [0.85, 0.97] m_sh):

| t | 3 ps | 5 ps | 10 ps | 20 ps | 30 ps | 0.1 ns | 0.3 ns | 1 ns |
|---|---|---|---|---|---|---|---|---|
| (D_s/D_s,sol)², Hugoniot | 0.827 | 0.825 | 0.829 | 0.841 | 0.851 | 0.884 | 0.920 | 0.960 |
| A/A_sol measured | 0.840 | 0.827 | 0.822 | 0.833 | 0.847 | 0.899 | 0.941 | 0.970 |

- **Up to 30 ps they agree to ≤ 0.013** in A. This is where the deficit is made.
- **From 0.1 ns the Hugoniot value reads 0.015–0.02 low.** This is a bias of the D diagnostic, not of the physics. The detected position of the smeared shock lags by a growing number of 0.3 %-growing cells. The relay run, which has A = 1.00–1.01 everywhere, gives (D_s/D_s,sol)² = 0.98 on the same diagnostic: the same 2 % offset.

### 4.7 Link 6: frozen, then mapped onto ρ and T with P unchanged

- **Frozen.** Behind the shock the matter is adiabatic (§ 2, H ≈ 10⁻¹²), so A(m, t) = A(m, t_s(m)) for ever.
- **P re-equilibrates.** Pressure is not frozen: it is set at every instant by the current drive, which is back on the solver's within 1 % after ~0.3 ns. In the shocked region P/P_sol = 1.00 ± 0.5 % at 2, 10 and 50 ns. Putting P/P_sol = 1 in (4.2) and A from (4.5):

  **ρ/ρ_sol = (A/A_sol)^(−1/γ) = (D_s/D_s,sol)^(−2/γ) = (D_s/D_s,sol)^(−1.60)**,
  **T/T_sol = (A/A_sol)^((1−μ)/(βγ)) = (D_s/D_s,sol)^(2(1−μ)/(βγ)) = (D_s/D_s,sol)^(+0.86)**,  **P/P_sol = 1**. (4.6)

- **Functional form in y.** With m_s = C t^a, the element at y = m/m_s(t) was shocked at t_s = t·y^(1/a). So

  **ρ/ρ_sol(y, t) = Π_D(t · y^(1/a))^(−1/γ)**, with Π_D(t_s) ≡ (D_s/D_s,sol)²,

  i.e. one fixed function of the shock time, sliding to smaller y as y ∝ t^(−a) at fixed t_s. The elements just past the ablation front (y ≈ m_f/m_s ≈ 0.005–0.02) were shocked at t_s = y^(1/a)·t ≈ (0.4–5)×10⁻⁴ t, i.e. in the first picoseconds, so they carry the largest deficit at every later time.

**Check at 2, 10 and 50 ns** (cold 2T, measured vs predicted from the measured D_s history alone):

| t | y | t_s | A measured / from D | ρ/ρ_sol measured / from D | T/T_sol measured / from D | P/P_sol |
|---|---|---|---|---|---|---|
| 2 ns | 0.04 | 4 ps | 0.827 / 0.825 | 1.156 / 1.166 | 0.920 / 0.921 | 0.992 |
| 2 ns | 0.1 | 23 ps | 0.847 / 0.846 | 1.143 / 1.143 | 0.931 / 0.931 | 1.001 |
| 10 ns | 0.02 | 5 ps | 0.823 / 0.825 | 1.163 / 1.166 | 0.919 / 0.921 | 0.995 |
| 10 ns | 0.04 | 20 ps | 0.841 / 0.842 | 1.146 / 1.147 | 0.928 / 0.929 | 0.997 |
| 50 ns | 0.02 | 26 ps | 0.852 / 0.848 | 1.138 / 1.141 | 0.933 / 0.932 | 1.001 |
| 2 ns | 0.3 | 0.2 ns | 0.937 / 0.908 | 1.045 / 1.080 | 0.971 / 0.960 | 0.991 |
| 10 ns | 0.1 | 0.12 ns | 0.918 / 0.891 | 1.071 / 1.096 | 0.964 / 0.952 | 1.001 |

- **Where the deficit was made (t_s ≲ 30 ps)**, the measured A, ρ and T at every later time agree with the Hugoniot prediction from the shock speed to ≤ 0.01 in ratio. P is the one profile that is not off.
- **For t_s ≳ 0.1 ns** the prediction is 2–3 % too low. This is the D-diagnostic bias of § 4.6: the relay run shows the same offset.

![the derivation, link by link](../../results/misalignment/test3_photon_leakage/figures/test3_derivation.png)

**One cell, the EOS identity** (cold 2T, 2 ns, cell 511, m = 11.61 mg/cm², y = 0.040, t_s ≈ 4 ps):

| | ρ [g/cc] | P [Mbar] | T [mHeV] | r f T^β ρ^(1−μ) / P | A |
|---|---|---|---|---|---|
| simulation | 73 414 | 1.9796 | 0.97526 | 1.00000 | 1.638×10⁶ |
| solver | 63 490 | 1.9961 | 1.0599 | 1.00000 | 1.981×10⁶ |
| ratio | 1.156 | 0.992 | 0.920 | | 0.827 |
| relay, same cell | 0.992 | 0.996 | 1.002 | | 1.007 |

From (4.2): T_ratio = 0.992^0.625 × 1.156^(−0.5375) = 0.9201, which is the measured 0.9201. From (4.5), the shock that made this cell at 4 ps had (D_s/D_s,sol)² = 0.825: the same adiabat.

### 4.8 What is exact, and what is not

**Exact for this EOS and checked:**
- (4.1) the adiabat A;
- (4.2) the mapping to ρ and T;
- (RH) and (4.5): the adiabat equals (D_s/D_s,sol)² at the same m;
- the freezing;
- the y-mapping t_s = t·y^(1/a).

**Measured, not derived:**
- T_m/T_sol at the front (the two-temperature relaxation; t_eq);
- how ρ partly compensates at the front ((4.3) is an identity; the split is measured);
- the step from the P_a(t) history to D_s(t).

For the last one, P_a recovers by 0.3 ns but D_s only by ~1 ns. The shock integrates the drive over roughly τ_ac = 0.525 t. A derivation would linearise the self-similar piston problem around the solver:

  δ ln D_s(t) = ∫ K(t/t′) δ ln P_a(t′) dt′/t′

with the kernel K computed from the solver's ODEs.

**Photon leakage and the entropy argument are one cause, not two.** The early non-equilibrium front acts through the drive pressure and the shock, and nothing reaches the shocked matter by conduction. This agrees with [05 § 2](05_shocked_region.md): hydro-only driven by the 2T run's P_a gives the same deficit (0.85 vs 0.83).

**IMC** (§ 6) follows the same chain with a deeper drive deficit (created A 0.78–0.80). Its noisy T_r and P make the link-by-link check above less clean, so it is shown for 2T only.


## 5. Resolution

`long_cold_2T_h2` halves the cap in the shocked region and the equal-cell size in the ablated layer. The graded surface cells are unchanged, so the run has 2951 cells against 1846, and 260 against 216 in [0, m_f] at 2 ns.

| | standard | h/2 |
|---|---|---|
| A/A_sol created at 3 / 5 / 10 / 20 / 30 ps | 0.840 / 0.827 / 0.822 / 0.833 / 0.847 | 0.840 / 0.827 / 0.822 / 0.833 / 0.846 |
| A/A_sol at 2 ns, y = 0.02 / 0.04 / 0.1 / 0.5 | 0.8796 / 0.8271 / 0.8470 / 0.9622 | 0.8796 / 0.8272 / 0.8469 / 0.9620 |
| ρ/ρ_sol, T/T_sol at m = 10 m_f, 2 ns | 1.168, 0.919 | 1.168, 0.919 |
| heat front / shock at 2 ns | 0.9855 m_f / 0.9890 m_s | 0.9855 m_f / 0.9893 m_s |
| ρ/ρ_sol at 0.98 / 1.02 m_f (cliff samples) | 1.47 / 0.32 | 1.33 / 0.91 |

Only the cliff samples move.

## 6. IMC

*Both runs (cold and relay, seed 1) reached 50 ns. Up to 2 ns the IMC runs are trustworthy; beyond that see "late IMC" below.*

**At 2 ns, ratios to the solver over y = m/m_s:**

| | fronts m_h/m_f, m_sh/m_s | median A (1.5 m_f … 0.97 m_s) | y = 0.02: A, ρ, T | y = 0.04 | y = 0.1 | y = 0.3 |
|---|---|---|---|---|---|---|
| 2T cold | 0.986, 0.989 | 0.931 | 0.880, 1.110, 0.947 | 0.827, 1.156, 0.920 | 0.847, 1.143, 0.931 | 0.937, 1.045, 0.971 |
| **IMC cold** | 0.984, 0.983 | **0.899** | 0.861, 1.162, 0.945 | **0.795, 1.170, 0.900** | 0.802, 1.170, 0.905 | 0.908, 1.094, 0.962 |
| 2T relay | 0.989, 0.996 | 1.004 | 1.010, 0.985, 1.003 | 1.007, 0.992, 1.002 | 1.007, 0.986, 1.001 | 1.021, 0.977, 1.007 |
| IMC relay | 0.989, 0.993 | 1.005 | 1.033, 0.899, 0.995 | 1.018, 0.968, 1.003 | 1.010, 0.970, 0.999 | 1.028, 0.997, 1.017 |

**Created entropy (A/A_sol behind the shock at time t), cold IMC:**

| t | 3 ps | 10 ps | 30 ps | 0.1 ns | 0.3 ns | 1 ns | 2 ns |
|---|---|---|---|---|---|---|---|
| A/A_sol created | 0.80 | **0.78** | 0.80 | 0.85 | 0.91 | 0.95 | 0.96 |

The fronts at 3 ps are further out of place than in 2T: heat front 1.31 m_f, shock 0.952 m_s.

- **Cold IMC follows the same mechanism as 2T, with a deeper deficit.** The adiabat is 0.78–0.80 for matter shocked at 3–30 ps, against 0.82–0.85 for 2T, and recovers more slowly (0.95 at 1 ns against 0.97). This is the 0.79 of [03](03_startup.md).
  - IMC's pressure is noisier than 2T's (P/P_sol = 0.97–1.04 against ±0.5 %), so ρ and T follow A *and* P. With the local P the EOS gives them exactly: at y = 0.04, A 0.795 and P 0.967 give ρ 1.170 and T 0.900.
- **Relay IMC removes it.** The median A is 1.005, as in [07](07_final_results.md).
  - Near the front (y = 0.02) relay IMC has ρ 0.90 at T ≈ 1. That comes from P being 10 % low (0.905), not from A (1.03): IMC's pressure has not settled there at 2 ns.
- **The flux formula is not applied to IMC** (§ 2). Whether IMC transports energy past the front, beyond the diffusion foot, needs the net-flux tally.

**Late IMC (after 2 ns) is not converged: the rezoning breaks it.** The IMC heat front drifts ahead of the solver's, while 2T on the same mesh stays at 0.987–0.989 m_f:

| t [ns] | 2 | 2.5 | 4 | 7 | 7.8 | 10 | 20 | 29 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IMC cold, m_h/m_f | 0.984 | 0.990 | 0.997 | 1.001 | 1.004 | 1.030 | 1.052 | 1.062 | 1.080 | 1.148 | 1.179 |
| cells in [0, m_f] | 216 | 112 | 122 | 136 | 70 | 74 | 86 | 93 | 47 | 50 | 53 |

- The drift starts at the first merge (2 ns) and speeds up at each later one. Relay IMC is the same (1.031 at 10 ns, 1.177 at 50 ns).
- At 50 ns IMC's shocked-region pressure is ~10 % high, with A ≈ 1 but ρ 1.07–1.15.
- **The suspect is the standard IMC teleportation error.** Merging the ablated-layer cells makes them optically thick, and IMC then moves emission energy across a thick cell too fast, so the front runs ahead.
- 2T diffusion is insensitive to this, as its h/2 convergence and its 0.99 m_f at all times show. The 2T long runs are fine.
- **To get late IMC:**
  - either merge only the shocked-region cells (m > 1.5 m_f), keeping the ablated layer's resolution — cost: dt does not grow, ~2× more steps;
  - or use source tilting in the IMC emission.
- At 10 ns, where the drift is still 3 %, cold IMC keeps the deficit band: A 0.82 at y = 0.02, 0.82 at y = 0.05, against 2T's 0.82 / 0.86.

**Rerun with the ablated layer unmerged (3 Dec 2026): late IMC fixed.** `--keep-ablated 1.5` never merges the cells
inside 1.5 m_f(50 ns) = 11.5 mg/cm² (only the shocked region is coarsened). Restarted from the cold IMC run's 1.3 ns
state (`long_cold_imc1_keepab`, 1.3→50 ns in 4.7 h, 5.9 M steps; energy error ≤ 1.7e-9).

| t [ns] | 10 | 15 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| 50 eV point / m_f: merged IMC | 0.965 | 0.973 | 0.964 | 1.016 | 1.004 | 1.059 |
| 50 eV point / m_f: **unmerged IMC** | 0.930 | 0.934 | 0.941 | 0.944 | 0.947 | 0.932 |
| 50 eV point / m_f: 2T (merged) | 0.966 | 0.944 | 0.964 | 0.969 | 0.961 | 0.975 |
| median P/P_sol (1.5 m_f – 0.9 m_s): merged IMC | 1.031 | 1.023 | 1.022 | 1.055 | 1.174 | 1.151 |
| median P/P_sol: **unmerged IMC** | 0.975 | 1.010 | 1.010 | 0.982 | 0.987 | 0.970 |
| median P/P_sol: 2T | 0.996 | 0.997 | 0.995 | 0.995 | 0.997 | 0.997 |

- The front no longer drifts, and the shocked pressure has no upward bias: the teleportation diagnosis is confirmed.
- What remains is noise. Just behind the front (1.5–10 m_f) IMC noise drives sound waves of ±20 % in P that come and
  go on a ~1 ns scale (time average 30–50 ns: 0.96–0.98); the 50 ns snapshot sits in a trough (~0.8). The unmerged
  surface cells also make the near-surface T noisier (±10 %).
- The paper figure used this run until 23 Dec 2026.

**High-statistics continuation, 40 → 50 ns (23 Dec 2026): the trough was noise.** `test3_imc_highstats.py` restarts the run
from its 40 ns state with two independent seeds and 40 000 emission + 40 000 bath packets per step, census 100 000
(20 ×, 20 ×, 5 × the original 2000 / 2000 / 20 000); 1280 cells, ~5 h per seed on one cloud core, energy error ≤ 1e-10.

| p/p_sol | S_8, same cells | original IMC | seed 21 | seed 22 | average |
|---|---|---|---|---|---|
| 10–200 mg/cm², at 50 ns | 0.989 | 0.840 | 0.997 | 1.020 | 1.008 |
| behind the front (1.3 m_f – 0.13 m_s), mean over 43–50 ns (S_8: 40–50 ns) | 0.992 | 0.925 | 1.014 | 1.018 | 1.016 |
| same, fluctuation in time | 0.01 | 0.068 | 0.025 | 0.020 | 0.016 |

- S_8 has the same transport physics and the same cells, so the 16 % trough was neither physics nor the mesh.
- The average stays 1–2 % above the solver and ~2.5 % above S_8 over 43–50 ns.  Not explained; part of it can be waves
  that were already in the 40 ns state.
- At exactly 50 ns seed 22 has a narrow sound pulse behind the front (0.76 Mbar at 8.1 mg/cm²).  It is absent 0.05 ns
  earlier and in seed 21; 3 of the 282 frames after 43 ns have a front maximum above 0.65 Mbar.
  **Cause: one photon packet.**  An exact replay of that piece (bit-identical, `runs/replay_hi_s22.py`) shows cell 427, the
  cell at the foot of the front, jump from 1.58 to 2.02 eV 3 ps before 50 ns; it gains 4.68e5 erg/cm², and one census
  packet carries 4.77e5.  The jump drives the pulse.  The same replay continued past 50 ns has the same pulse, so neither the
  stop at 50 ns nor the restart at 40 ns causes it.  The packet weight is (radiation energy of the blow-off)/(census) and
  grows with time: in the original run 6e4 erg/cm² at 2 ns, 3.8e5 at 10 ns, 1.4e6 at 32 ns.  That run has no frame above
  1.4 p_sol at the front before 15 ns and one (1.74) before 40 ns, at 32.1 ns, far from any restart.
- Sound from the front reaches ~720 mg/cm² in 10 ns, so the profile beyond that still carries waves made before 40 ns.
- The paper figure showed the average of these seeds (`long_cold_imc1_keepab_hi`) until 23 Dec, 13:00.

**Low-noise method, 40 → 50 ns (23 Dec 2026): no pulse, no time average.** `test3_imc_highstats.py --low-noise`, seeds 51
and 52, with `imc_absorption="implicit"` and `imc_census_comb="cells"` (md/imc_code/imc_core.md); 20 000 + 20 000 packets,
census 50 000 (half of the runs above), ~2 h per seed.

| p/p_sol | S_8 | seeds 21, 22 (analog) | seeds 51, 52 (low noise) |
|---|---|---|---|
| 10–200 mg/cm², average of the seeds at 50 ns | 0.989 | 1.008 | 0.993 |
| front maximum at 50 ns, average of the seeds | – | 1.29 | 1.04 |
| largest front maximum of a single seed, 43–50 ns | – | 1.64, 1.60 | 1.13, 1.15 |
| rms along the profile (1.3 m_f – 0.13 m_s), 43–50 ns | – | 0.05 | 0.026 |

- From the 49 ns state with equal packet numbers, in 0.05 ns per seed: the largest single-step deposit in the front cell
  itself (the last one above 5 eV, 10.7 eV) falls from 5.1e5 to 2.3e4 erg/cm², and the step-to-step noise of the heating in
  the three hot cells behind it by 9–13.  Per-cell comb alone: 2.7e4 and 6–8.  Implicit capture alone: 1.9e5 and 1.3–1.4.
  So the comb does most of it.  The cell that made the pulse of seed 22 is the next one (1.6 eV); no whole packet was
  absorbed there in any of these short tests, so the evidence for the pulse is the full runs, which use both options.
- With the noise gone, the adjustment to the change of method at 40 ns is visible: both seeds are 6–7 % high at 41–43 ns,
  4 % at 43–44 ns, 2 % at 45–48 ns and within 1 % over the last ns.  This probably explains the 1–2 % excess of seeds 21, 22.
- T/T_sol of the ablated layer, mean over 43–50 ns: 0.992–0.998 (S_8 at 50 ns: 0.995–0.999): no bias.
- The paper figure (`paper_profiles.py`, Fig. 8) shows the average of seeds 51 and 52 at 50 ns (`long_cold_imc1_keepab_ic`).

## 7. Open

- The kernel K of § 4: from front-pressure history to created entropy.
- IMC's own leakage past the front, measured with the net-flux tally rather than the Rosseland formula. This is the only way left for transport (not diffusion) to reach the shocked region.
- The rezone spikes (§ 1): merge only away from the smeared shock, or smooth the merged cells, if the late profiles are to go into the paper.
- ~~Late IMC (§ 6)~~: done with the ablated layer unmerged (`--keep-ablated 1.5`, 3 Dec). The relay IMC run is still the merged one.

## Reproduce

```
cd src
# runs (each resumes from its last checkpoint if interrupted)
uv run python -m test_misalignment.test3_photon_leakage --start cold  --run 2T
uv run python -m test_misalignment.test3_photon_leakage --start relay --run 2T
uv run python -m test_misalignment.test3_photon_leakage --start cold  --run 2T --refine h2 --t-end 2e-9
uv run python -m test_misalignment.test3_photon_leakage --start cold  --run imc1
uv run python -m test_misalignment.test3_photon_leakage --start relay --run imc1
uv run python -m test_misalignment.test3_photon_leakage --start cold  --run imc1 --keep-ablated 1.5   # late IMC (from the 1.3 ns state)
# figures, tables, the page
uv run python -m test_misalignment.test3_photon_leakage_figures
uv run python -m test_misalignment.test3_photon_leakage_figures --only entropy zoom profiles
```

The relay runs need `results/final/test3/runs/relay_state.npz` (χ = 1000 to 0.1 ns, 36 min; `final_results.ensure_relay_state`).
