# The theory extensions in plain words

This page assumes no context. It explains what the Shussman–Menahem (S–M) solver does, where it breaks, and the physical idea behind each extension (POC-1, POC-2, POC-3). Numbers are in the [README](README.md) and docs 01–03.

![benchmark](../../results/theory_extensions/benchmark.png)

## 1. The problem

**The setup.** A hot radiation bath, T(0,t) = T₀ t^τ, is applied to the surface of a gold slab whose initial density is ρ₀ x^{−ω}. Two structures form:

- an **ablation (heat) wave**: radiation diffuses into the gold, heats it, and the heated plasma expands back toward the bath;
- a **shock**: the ablation pressure pushes the cold gold ahead of the heat front and compresses it.

**How the S–M solver works.** It solves the two regions separately, each exactly self-similar, and "patches" them:

- **Heat region:** one temperature (matter and radiation in equilibrium). It is solved as if the gold ahead were an infinitely dense, motionless wall (V → 0, front at rest).
- **Shock region:** pure, adiabatic hydro driven by the heat region's front pressure, with the "piston" placed at m = 0, then cut at the heat front m_f.

**Two approximations hide in this.** Every misalignment we found traces back to one of them:

1. **The patch.** The two regions are not coupled. The heat region never learns that its front moves (and decelerates), and the shock region is driven from the wrong place with the wrong pressure. The error is controlled by the ratio of ablated to shocked mass, **ε = m_f/m_s**. It is small for dense targets (Test 3: 0.5%) and large for light ones (Test 4: 28% at 2 ns).
2. **One temperature.** Real matter is heated by radiation at a finite rate. When the coupling time t_eq is not small against t, matter lags radiation (T_m < T_r). The control parameter is **Λ ∼ t/t_eq** (times the code's coupling multiplier χ). It grows in time, so equilibrium is the late-time limit, but early times leave marks.

## 2. One idea behind all extensions

Both ε and 1/Λ are **powers of time**. S–M is the leading term of an expansion in these two small numbers. Each correction is again a self-similar profile times a power of t, which turns a hard PDE problem into ODEs of the same kind S–M already solves.

## 3. POC-1: remove the patch exactly, where that is possible

- Along a **critical line** of drive and density exponents, ω\*(τ), ablated and shocked mass grow at the same rate, so ε is constant. The **coupled** problem (a moving front, the shocked slab pushed *from the front*, conservation jump conditions where the front swallows mass) is then exactly self-similar.
- Garnier et al. (2006) solved one point of this line. Test 3 sits near another, which is why S–M already fitted Test 3.
- **What we learned.** The patch error is not set by ε but by **c_u ε**, where c_u says how fast the front accelerates.
  - Accelerating front: the patch under-drives the shock.
  - Decelerating front (Test 4): it over-drives it.
- A rad-hydro run picked the coupled solution to 0.2%, while S–M was 2% off.

## 4. POC-2: off the line, to first order in ε

Off the line, ε changes in time, so the coupled problem is no longer exactly self-similar. Its first-order correction still is. Three physical pieces, all needed:

- **Body force.** In the frame of a decelerating front, the ablated plasma is pushed toward the target, which raises the pressure at the front. A linear ODE (S–M's equations, time exponents shifted) gives this. It explains Test 4's 10–20% excess heat-region pressure to ≤1%.
- **Swallowed momentum.** Matter that the front swallows leaves the target with its momentum, holding the shock back. This is built in by driving an exact target-hydro calculation at the moving front.
- **Swallowing jump.** The shocked matter has finite density, so the front pressure on the target side is lower by ṁ_f² V₊. In Test 4 the shocked density goes to zero near the piston, which makes this term larger than naive scaling suggests.

Together they cut Test 4's shock error from −13% to −3.7% at 2 ns, and from −8% to −0.5% at 10 ns. Test 4's shocked layer *is* adiabatic: an early claim of radiative conduction there was a noise artefact and has been withdrawn.

## 5. POC-3: two temperatures

- **Exact 2T similarity is not possible for gold** at a physical drive. The required drive exponent makes the ablated mass shrink.
- **Everything depends on Λ alone.** For a given drive, 2T effects (pressure, fronts, shock lag) fall on one curve of Λ, whatever χ and t are.
- **Local vs. memory.** Whether the shock forgets early non-equilibrium is decided by c_p + γ_Λ ≷ −1, where c_p and γ_Λ are the time exponents of the drive pressure and of 1/Λ:
  - Garnier's rising drive: the error fades as 1/Λ (local).
  - Gold at constant T_s (Tests 1, 3, 4): it fades only as Λ^{−0.67}. That is the "frozen" early entropy error of the misalignment study, now with an exponent.
- **The interface fix.** Early on, radiation is still heating a layer *behind* the matter-temperature front, so that layer is not adiabatic. If the adiabatic target is started where radiative heating has really ended (the density peak, or where the radiative flux has dropped below 10⁻³ of the surface flux), **2T acts on the shock only through two histories**: that boundary's position and its pressure. This is exact to 0.03–1%.
- **Tabulated, it is predictive.** Those two histories, as functions of Λ, come from one χ sweep. They predict other couplings and other targets with the same drive.
- **Validity limit.** When the 2T heat front reaches the shock (Test 4 at χ = 0.3, before 0.3 ns), there is no adiabatic slab, and the reduction does not apply.

## 6. What is still open, and how close it is

**Most of the picture is closed theory:**
- the coupled solution on the critical line;
- the first-order ε correction;
- the 2T interior gap;
- the 2T front precursor.

**The front precursor in plain words.** At the heat front, the matter enters cold and is heated by radiation that has run ahead of it. Energy conservation through the front, plus "radiation diffuses, matter absorbs it", leaves one equation for the radiation energy as a function of the matter's enthalpy. Its only parameter is B = 3j²/(χc²): the mass flux through the front against the coupling. With no fitting, it reproduces the simulations' T_r/T_m across the front to 1–3%. Joined to the interior solution, it gives the 2T pressure change in the heated plasma to within a fraction of a percent of the simulations. Before, the interior solution alone got the sign wrong near the front.

**Three gaps remain:**
1. **Φ(Λ), the 2T pressure that actually drives the shock** (at the adiabatic boundary, just past the precursor). It is still read from tables measured in one χ sweep. The matched theory already predicts its form, 1 − Φ ∝ 1/Λ, but with a coefficient of about 0.5 against the measured 0.9. Finding the missing factor turns the table into a formula.
2. **Test 4's second-order front stretch** (≈ 0.6 ε²). It is a real, steady effect. Six candidate mechanisms are ruled out, so it needs a proper second-order calculation. It accounts for part of Test 4's remaining 4%.
3. **Test 3's early-shocked entropy.** Partly closed (1 Dec, [misalignment/09](../misalignment/09_omega_memory.md)): given the front-pressure history, a measured linear-response kernel predicts the entropy deficit to 0.4 point (mean 6.02% vs 6.05%, minimum 0.809 vs 0.813). The pressure history itself (Φ at early times) still comes from runs.

## 7. In one minute

S–M patches a one-temperature heat wave to an adiabatic shock.
- **POC-1:** we found where the patch can be removed exactly; it matches rad-hydro to 0.2%, and the error is set by front acceleration times ε.
- **POC-2:** off that line, a first-order theory (body force, swallowed momentum, swallowing jump) cuts Test 4's error from 13% to 4%, and to 0.5% at late times.
- **POC-3:** two-temperature effects collapse on Λ and reach the shock only through the history of the adiabatic boundary, once that boundary is placed past the radiatively heated layer. With tables from one χ sweep, the S–M errors of up to 20% at χ = 1 and 0.3 become ≤2% (Garnier, Test 1).

**Still open:** the formula for the 2T drive at the shock's boundary (the precursor itself is solved and matched), Test 4's second-order front stretch, and Test 3's early entropy (runs pending).

## 8. Independent checks (validation suite, 26 Nov) — see md/validation_suite/

- **Is the 2T radiation code trustworthy?** Yes. It reproduces the six exact non-equilibrium Marshak waves of Derei, Krief & McClarren (2024). These waves have separate opacities, β ≠ 4 and ρ ∝ x^−ω. The L1 error is 1e-4 to 3e-3 at 1000 cells, and it falls as the mesh is refined. One case fails: Test 6 with a Marshak bath, where the density vanishes at the wall, goes unstable.
- **Was POC-1 only good at the Garnier point?** No. Along the whole gold critical line (τ from 10/23 down to 0, ω from 0 to 0.503, ε from 0.1 to 0.35) it gets the shock mass within 0.5%. S–M misses by up to 2.3% (5.4% in pressure). The S–M error grows linearly with ε and is largest where the heat-side velocity exponent a_u is largest, as the patch-error law says. On the line, POC-1 is the closed 1T theory.
- **Does the 2T table transfer?** Partly. Tables trained only at G1 cut the shock-mass error 15× at G1 (χ = 1). At G3, which they never saw, the cut is 3–5×. Toward τ = 0 the pressure-loss curve Φ(Λ) shifts up a little. So Φ really depends weakly on τ, Φ(Λ; τ). This is the same reason Tests 1 and 4 needed their own tables.

## 9. Why Test 3 remembers the early non-equilibrium and Test 4 does not (1 Dec) — see md/misalignment/09_omega_memory.md

- **ω does not change the coupling.** The ablated layer, and so t/t_eq, its optical depth and the ablation pressure, is the same for every ω. In mass coordinates the heat-wave equations do not contain the target density: the layer is expanded plasma (0.01–1 g/cm³), never the target. Every ω goes through the same poorly coupled first ~0.1 ns, with the same ~16% ablation-pressure deficit at 0.3–5 ps.
- **ω changes only how much of that period the shocked region still holds.** The shock sweeps m_s ∝ t^a, with a = 0.52 (Test 3) to 0.93 (Test 4). The ablation front then eats the oldest shocked matter, and in the ablated layer the radiation resets its entropy. At 2 ns the oldest matter still shocked dates from 0.07 ps in Test 3 and from 0.54 ns in Test 4. So in Test 3, 21% of the shocked mass carries the imprint (entropy down to 0.81), and in Test 4, none does.
- **The same element, shocked at the same time, gets the same deficit for every ω.** It follows from the pressure history through a kernel. A constant 1% pressure deficit gives a 2/(2+k) = 1.29% entropy deficit (exact, every ω). A transient one is felt only after the signal reaches the shock (~1.8 t), and then with a slowly fading memory (∝ x^−0.56).
- **Test 4's misalignment is the patch:** −22% entropy error from the patch against −0.9% from the coupling.

