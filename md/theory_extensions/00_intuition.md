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

## 6. What is still open

- **Test 4's remaining 1T error** (−3.7% at 2 ns) and its heat-front lead (≈ 0.6 ε²). These are second order in ε, from the structure of the front where finite-density shocked matter is swallowed. They are not conduction.
- **An analytic theory for the 2T boundary histories.** The cold precursor at the front, where T_m ≪ T_r, must be solved as an inner layer. A naive outer expansion has a non-integrable source there, which is why it failed.
- **Test 3's early-shocked entropy.** Needs the new dense-output runs.

## 7. In one minute

S–M patches a one-temperature heat wave to an adiabatic shock.
- **POC-1:** we found where the patch can be removed exactly; it matches rad-hydro to 0.2%, and the error is set by front acceleration times ε.
- **POC-2:** off that line, a first-order theory (body force, swallowed momentum, swallowing jump) cuts Test 4's error from 13% to 4%, and to 0.5% at late times.
- **POC-3:** two-temperature effects collapse on Λ and reach the shock only through the history of the adiabatic boundary, once that boundary is placed past the radiatively heated layer. With tables from one χ sweep, the S–M errors of up to 20% at χ = 1 and 0.3 become ≤2% (Garnier, Test 1).

**Still open:** Test 4's second-order front structure, the analytic cold-precursor layer, and Test 3's early entropy.
