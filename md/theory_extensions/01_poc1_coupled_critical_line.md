# POC-1: the coupled (un-patched) ablation + shock solution on the critical line

Branch `feat/theory-extensions`, 2026-11-25. Code: `src/theory_extensions/`. Figures and data: `results/theory_extensions/poc1/`.

![POC-1](../../results/theory_extensions/poc1/figures/poc1_garnier_point.png)

## 1. Result in one paragraph

Menahem's solver "patches" two separate self-similar solutions: a heat region behind a rigid wall at rest (`SubsonicHeatWave`), and a piston-driven shock with the piston at m = 0 (`PistonShock`). Along a one-parameter **critical line** ω\*(τ), the two regions share every time exponent. There the *coupled* problem, with a moving front and the shock driven at the moving front m_f, is exactly self-similar for any ε = m_f/m_s. I built that coupled solver, testing it at gold's two ends of the line:

- the Garnier et al. (2006, Sec. IV) point, τ = 10/23 with ω = 0;
- the Test 3 neighbourhood, τ = 0 with ω = 100/199.

A rad-hydro diffusion run in the LTE limit, at the Garnier point with ε = 0.32, **follows the coupled solution and not the patched one**:

| | sim / coupled | sim / patched |
|---|---|---|
| shock m_s (fine mesh, 0.1–0.25 ns) | 1.000–1.002 | 1.018–1.021 |
| heat front (T = 0.3 T_s) | 1.002 | — |
| pressure profile, rms deviation | 0.5–0.8% | 4.3–4.5% |

## 2. The critical line (`critical_line.py`)

- The heat-region exponents (Menahem's c, c₁, c₂, c₃) contain neither ω nor ρ₀. The heat region never sees the target.
- The shocked region driven by p_f ∝ t^{a_p} into ρ₀x^{−ω} has m_s ∝ t^{(a_p+2)(1−ω)/(2−ω)}.
- Setting γ ≡ d ln(m_f/m_s)/d ln t = 0 gives ω\*(τ). For gold (α = 3/2, β = 8/5, λ = 1/5, μ = 7/50):

| τ | ω\* | a_m (= Garnier's n) | a_u = c_u | a_p = c_p |
|---|---|---|---|---|
| 0 | 100/199 | 33/64 | 7/192 | −43/96 |
| 158/1285 (Test 2) | 96/289 | 193/257 | 32/257 | −32/257 |
| 10/23 (Garnier k) | 0 | **31/23 = 1.348** (their value) | 8/23 | 16/23 |

**Consistency check, satisfied exactly on the line:** the shocked target's specific-volume exponent a_m ω/(1−ω) equals the heat region's a_V. ρ₀ then sets ε, which is constant in time. This plays the role of Garnier's χ₀ ∝ ρ₀^{−(2−2μ+λ)}.

## 3. The coupled solver (`coupled_critical.py`)

### Heat region (0 < m < m_f)

This is Menahem's ODE in the lab frame. The front moves with u_f = U_a A^{a₂}B^{b₂}t^{c₂}. Lagrangian momentum, c₂U + cξU′ = −P′, then carries a constant body-force term −c₂U_a. Menahem integrates the *differentiated* form, P″ = …, so the term drops out of the ODE and survives only in the front initial condition:

  P′(ξ_f) → P′(ξ_f) − c₂U_a,  U(ξ_f) → U(ξ_f) + U_a.

That is the whole change (`MovingFrontHeatWave`). The rigid-wall asymptotics V ∝ (ξ_f−ξ)^{1/q} are kept, so on the heat side V(ξ_f) = 0.

### Front (m = m_f, swallowing mass at ṁ_f = a_m m_f/t)

The Lagrangian jump conditions, with V₋ = 0, are:

  u₋ = u₊ + ṁ_f V₊,  p₋ = p₊ + ṁ_f² V₊.

The second term is the finite-density O(ε²) effect, in integral (conservation-law) form. It is exact for any thin front structure (see §6, item 2).

### Shocked region (m_f < m < m_s)

- Adiabatic. Each element keeps the entropy it was shocked with, and self-similarity makes it a power law: A = pV^γ = A_s (m/m_s)^{k_A}, with k_A = (a_p+γa_V)/a_m.
- The ODE for (u, p) is integrated from the strong-shock Hugoniot at m_s inward to m_f (DOP853, rtol 1e−11).
- m_s is found by shooting so that p₋(m_f) equals the heat solution's p_f.

### Fixed point in U_a

U_a = 0 with the piston at m = 0 is Menahem's patched solution. The loop is heat(U_a), then shock, then new U_a. It converges in 3–4 iterations of about 6 s each, to the 10⁻⁵ noise of the heat shooting.

### Checks

- With m_f → 0 and no jump, the shock ODE reproduces `PistonShock`: m_s and u_p agree to 2×10⁻¹⁰ (`check_shock.py`).
- As ε → 0 (ρ₀ = 19.32, τ = 0) the coupled and patched solutions agree to 4×10⁻⁵.

## 4. Scan along the line (`poc1_scan.py`, panel c)

| case | ε | m_s cpl/pat | p_f cpl/pat | patched step Π−1 | −c_u ε/(1+c_p) |
|---|---|---|---|---|---|
| Garnier, ρ₀ = 19.32 | 0.103 | 1.0065 | 0.9916 | −0.0216 | −0.0211 |
| Garnier, ρ₀ = 5 | 0.201 | 1.0123 | 0.9833 | −0.0426 | −0.0412 |
| Garnier, ρ₀ = 2 | 0.316 | 1.0185 | 0.9737 | −0.0678 | −0.0648 |
| τ = 0, ω\*, ρ₀ = 1 | 0.036 | 1.0004 | 0.9991 | −0.0023 | −0.0023 |
| τ = 0, ω\*, ρ₀ = 0.1 | 0.165 | 1.0013 | 0.9956 | −0.0101 | −0.0109 |
| τ = 0, ω\*, ρ₀ = 0.02 | 0.487 | 0.9959 | 0.9858 | −0.0248 | −0.0322 |

**Key understanding: the patch error is controlled by c_u ε, not by ε.** c_u is the front's acceleration exponent.

- At τ = 0, ω\*, the front barely accelerates (c_u = 7/192). Even ε ≈ 0.5 moves m_s by only 0.4%, and that shift is of order ε².
- At the Garnier point (c_u = 8/23) the correction is linear in ε: m_s ≈ +0.06ε, p_f ≈ −0.085ε.
- The closed form for the patched solver's own pressure step, Π − 1 ≈ −c_u ε/(1+c_p), holds to ≲5% for ε ≤ 0.3.

**Sign:**
- With an accelerating front (c_u > 0), the patch under-drives the shock (shock behind).
- With a decelerating front (c_u < 0, all ω < 43/96 at τ = 0, e.g. Test 4), it over-drives it. This is consistent with Test 4's patched shock being 12% ahead of every simulation.

**Limit:** at the Garnier point, ε ≳ 0.45 (ρ₀ ≤ 1) fails. The heat shooting cannot bring P(0) below 2×10⁻², which is the known surface-regularisation weakness (fitting finding 2) made worse by the body force. The check that P(0) < 10⁻² was relaxed to 2×10⁻²; converged cases have P(0) ≈ 5×10⁻⁴ to 5×10⁻³.

## 5. Rad-hydro check (`sim_garnier.py`, `compare_sim.py`, panels a–b)

**Setup.** Gold, ω = 0, ρ₀ = 2 g/cc, so ε = 0.316. The three controls from the review are all applied:

1. **Dirichlet** surface temperature, T(0,t) = 1 HeV (t/ns)^{10/23}, so there is no Marshak/Milne gap.
2. **χ = 1000** (the 1T/LTE limit), with "matched" coupling: no radiation pressure, and E_rad ≪ e (aT⁴/ρe ≈ 2×10⁻⁴ at 1 HeV and 2 g/cc).
3. **p measured alongside m_s**, as whole profiles.

Also: a 30 K cold start at t = 0, and a log-mass mesh (as in `final_results`), run in relay chunks.

**Why short runs are enough.** The problem is globally self-similar, so a run to 0.25 ns with a mesh sized for 0.25 ns is equivalent to any later time.

| run | cells | wall | m_s sim/cpl (last 3 times) | m_s sim/pat | heat front sim/cpl | p-profile rms (cpl / pat) |
|---|---|---|---|---|---|---|
| N₍surf₎ = 300, to 0.25 ns | 1128 | 70 s | 0.997, 0.999, 1.002 | 1.016–1.020 | 1.0025 | 0.006 / 0.045 |
| 2× cells, to 0.25 ns | 2095 | 130 s | 1.001, 1.002, 1.002 | 1.020–1.021 | 1.0026 | 0.005 / 0.045 |
| mesh for 1 ns | 1128 | 70 s | 0.998, 1.001, 1.002 | 1.017–1.020 | 1.0023 | 0.006–0.012 / 0.045 |

- **Mesh:** doubling the cells moves m_s by 0.08%.
- **Transient:** a cold-start/under-resolution transient decays over the first ~0.1 ns, i.e. about 40% of the run on its own mesh.
- **Residual:** the remaining +0.2% (shock) and +0.25% (heat front) are of the size expected from the ε² front structure (§6, item 2), and from defining the fronts on a smeared mesh (T = 0.3 T_s, half compression).

**Pressure in the heat region** (m/m_s = 0.1–0.2): sim/coupled = 1.000, sim/patched = 0.961. **In the shocked region** (0.45–0.9): sim/coupled = 1.00–1.014, sim/patched = 1.04–1.06.

**Verdict:** the PDE selects the coupled solution. The patched solution's 2% shock error and 4% pressure error are removed.

## 6. Response to the external review (Gemini, 2026-11-25)

### Part 1 (patch expansion)

1. **Regimes.** Agreed. Exact self-similarity holds only on ω\*(τ).
   - γ < 0 (ω < ω\* at fixed τ, e.g. Tests 1, 2, 4): ε decays, the solver is the late-time attractor, and the expansion fails at early (supersonic) times.
   - γ > 0: ε grows, and the expansion fails late.

   POC-1 sidesteps this by working on the line. POC-2 (the O(c_u ε) expansion off the line) inherits the restriction.
2. **Singular perturbation at the front.** Agreed for the *profile*.
   - POC-1 does not resolve the front: it collapses the inner layer into a discontinuity with integral jump conditions. That is the leading-order matched-asymptotics result, and it is exact for global quantities when the layer is thin and quasi-steady.
   - The simulation agrees with it to 0.2% in m_s and 0.25% in the front, so the inner layer contributes at most at that level here.
   - A regular O(ε²) expansion of the front profile will not be attempted. If front structure is needed, it will be an inner problem with finite V₊.
3. **Density at the piston.** Correct, and important off the line. Elements keep their shock entropy, and A ∝ m^{k_A} with k_A = 2 − 2/a_ms + (1+γ)ω/(1−ω).

| case | k_A | V near the piston | local front density term ṁ_f²V₊/p_f |
|---|---|---|---|
| Garnier point | +0.52 | V → 0 (ρ → ∞) | O(ε²) holds |
| τ = 0, ω\* | +0.39 | V → 0 (ρ → ∞) | O(ε²) holds |
| Test 1 (τ = 0, ω = 0) | −0.58 | V ∝ m^{−0.46} → ∞ | ∝ ε^{2−0.46} = ε^{1.54} |
| Test 4 (τ = 0, ω = −½) | −0.90 | V ∝ m^{−0.72} → ∞ | ∝ ε^{1.28} |

   For Test 4 at ε = 0.28, ε^{1.28} ≈ 0.20 against ε² ≈ 0.08. The finite-density term is then comparable to the O(c_u ε) body force, and **must be kept** (the jump conditions above already do) in any off-line extension. It is also a plausible contributor to Test 4's unexplained heat-front lead (`md/misalignment/02_patching.md` §7).

### Part 2 (2T)

1. **The gatekeeper on τ\* failed, as the review suspected.** For gold with Planck exponents equal to the Rosseland ones, τ\* = −158/251 gives a_m = −173/251 < 0, so the ablated mass would shrink. The 1T solver refuses τ = −0.63 and also τ = −0.3; τ = −0.1 works (`gate_tau_star.py`). **Exact 2T similarity for gold is dropped.**
2. **Vacuum surface.** Agreed. E ≫ ρe and the matter is optically thin there, so neither quasi-static radiation nor diffusion holds. My suggestion that 2T would regularise the surface singularity is **withdrawn**. The outer corona is outside the model; comparisons are cut at optical depth ~1 (as the fitting docs already cut at y < 0.05).
3. **Planck vs Rosseland.** Agreed. `gate_tau_star.lambda_exponent` keeps (α_P, λ_P) and (α_R, λ_R) separate. With equal exponents, Λ ∝ t^{79/96} at τ = 0.
4. **New plan for 2T (POC-3):** a near-LTE expansion in Λ⁻¹(t) ∝ t^{−79/96} around the 1T solution at τ = 0, in the optically thick interior. An exact 2T benchmark is possible only with a synthetic material whose (α_P, λ_P, α_R, λ_R) put τ\* inside the subsonic domain (τ\* ≳ −0.1 for gold-like EOS).

## 7. Next

- **POC-2:** the O(c_u ε) + O(ε^{2+k_A/γ}) correction off the line, starting with Test 4 and Test 1. Validate against the existing 2–50 ns runs.
- **Second validation point:** ω\* = 100/199, τ = 0, with a light target (ε ≈ 0.3). The solver predicts a small difference there (c_u ≈ 0), which makes it a null test.
- **For the paper:** a section "Coupled self-similar solution on the critical line", built from panel (a) and the scan table. It would sit alongside Garnier's point as a published check.
