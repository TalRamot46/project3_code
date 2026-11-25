# POC-2: first-order (ε) correction off the critical line, heat side

Branch `feat/theory-extensions`, 2026-11-25. Code: `src/theory_extensions/heat_first_order.py`, `poc2_*.py`, `sim_test.py`. Results: `results/theory_extensions/poc2/`.

![POC-2](../../results/theory_extensions/poc2/figures/poc2_heat_side.png)

## 1. Result

Off the critical line the coupled problem is not self-similar. Its leading correction still is:

  f = f₀(ξ) + g(t) f₁(ξ),  g(t) = c_u u_p(t)/u_scale(t) ∝ t^γ,  γ = c_u − c₂ ≡ d ln ε/d ln t.

Here f₁ solves a linear ODE: Menahem's equations linearised around f₀, with every time-derivative exponent shifted by γ, and the uniform front-frame body force as the source. There is **no fitted parameter**.

Against 1T-limit rad-hydro runs (χ = 1000, Dirichlet T_s, `final_results` cold_chi1000 mesh):

| heat-region pressure, m/m_f = 0.4–0.97 | sim / Menahem f₀ | sim / (f₀ + g f₁) |
|---|---|---|
| Test 4, 1 ns (ε = 0.37) | 1.12–1.23 | 0.97–1.00 |
| Test 4, 2 ns (ε = 0.28) | 1.10–1.19 | 0.99–1.01 |
| Test 4, 5 ns | 1.08–1.13 | 1.00–1.01 |
| Test 4, 10 ns | 1.06–1.10 | 1.00–1.01 |
| Test 1, 1–2 ns (ε ≈ 0.07–0.08) | 1.013–1.027 | 0.998–1.003 |

**The heat region's 10–20% pressure excess in Test 4 is the front-frame inertial (body) force of the decelerating ablation front.** The first-order theory accounts for all of it at 2–10 ns, to ≤1%. The same theory removes Test 1's 2–3% excess, to ≤0.3%. Remaining deviations sit at the surface layer (m/m_f = 0.2) and at 1 ns, where ε = 0.37.

## 2. Method

### Equations

Menahem's similarity variables (V, U, P, S)(ξ). The D-operator is D_a f = a f + cξ f′.

| equation | form |
|---|---|
| mass | D_{c₁}V = U′ |
| momentum | D_{c₂}U = −P′ − g |
| energy | D_{c₁+c₃}(PV)/r + P D_{c₁}V = −S′ |
| flux | S = −P^{n−1}V^q(VP′ + kPV′) |

- I wrote this as my own first-order system in (V, U, P, S), not Menahem's second-order one.
- One subtlety: Menahem's front data leave the momentum integral P′ + c₂U + cξU′ = K ≈ 10⁻³. That is a tiny spurious self-similar body force. I keep K, so my f₀ reproduces his profiles (they differ only inside the regularisation-dependent surface layer y < 0.05).
- Without K, my integration departs into the surface layer, because P(0) = 0 is a separatrix (fitting finding 2).

### First order

- Products are linearised, and D_a acting on f₁ becomes D_{a+γ}.
- The front shifts (δξ_f, δP_f) enter through the derivatives of Menahem's front asymptotics with respect to (ξ_f, P_f). They are fixed by P₁ = 0 and T₁ = 0 at ξ_min. The result is independent of ξ_min between 10⁻⁴ and 10⁻⁷.

### Checks

1. **On the critical line (γ = 0)**, dP_f/dg from f₁ against the slope of the independent nonlinear POC-1 solver:
   - Garnier point: −0.1027 against −0.1008 (2%).
   - τ = 0, ω\*: −0.1880 against −0.1829 (3%).

   The nonlinear slopes are secants over finite U_a, so part of the gap is curvature.
2. **γ dependence is strong.** For the gold τ = 0 heat wave, dP_f/dg is −0.188 at γ = 0, −0.287 at γ = −0.416 (Test 4) and −0.65 at γ = −0.6. This is why no fixed "massive/massless" closure (θ) worked across ω.

## 3. Numbers (`poc2_heat.py`)

| test | γ | c_u | dP_f/dg | dξ_f/dg | δP_f/P_f at 0.5 / 2 / 10 / 50 ns |
|---|---|---|---|---|---|
| 4 (ω = −½) | −133/320 | −91/240 | −0.287 | −0.0167 | +17.2 / +9.7 / +5.0 / +2.5% |
| 1 (ω = 0) | −0.260 | −43/192 | −0.234 | −0.0080 | +2.0 / +1.4 / +0.9 / +0.6% |
| 3 (ω = +½) | −1/576 | +0.035 | −0.188 | −0.0026 | −0.01% |

The front decelerates (g < 0), so in the front frame the plasma is pushed toward the target and the front pressure rises.

## 4. What first order does *not* explain: the heat-front lead is O(ε²)

- In Test 4 the T = 0.3 T_s heat front runs ahead of the solver by 16% (0.5 ns), 7% (1.5 ns), 4% (2.5 ns) and 1.2% (10 ns).
- The body force predicts only +0.3% to +0.9%.
- The lead scales **as ε²**, with (sim − 1)/ε² = 0.57–0.69 over 0.5–10 ns (panel c).
- This is the order of the finite density of the swallowed shocked matter, V_sh/V_abl ∼ ε² (`01_poc1…` §6, review item 2). It is a singular perturbation at the front, so it needs an inner problem with finite V₊, not a regular O(ε²) expansion.
- Test 1's front agrees (≤0.5%) because ε² ≈ 0.005 there.

**A caution on probes.** The pressure "at the heat front" (the T = 0.3 T_s point) is a poor probe, as it was at the Garnier point: there the sim reads 3% low in Test 1 against the solver, while the heat-region profile agrees to 0.3%. Compare profiles, not front values.

## 5. Not done yet (shock side off the line)

- The shocked region driven at the moving front, with the corrected front pressure P_f(1 + g δP_f) and the jump term ṁ_f²V₊, has not been built.
- Off the line the latter scales as ε^{2+k_A/γ_ad}: ε^{1.28} for Test 4, by the review's piston-density point.
- On the shock side, Test 4 runs are 0.84–0.92 of the patched m_s (0.5–10 ns).
- **Plan:** the linearised PistonShock with the piston at m_f(t), sources ∝ ε (location, pressure) and ∝ ε^{1.28} (jump). Each is a linear ODE with shifted exponents, the same machinery as here.
- The fix-B result in `md/misalignment/02_patching.md` §5 (target driven at the true front reproduces the sim shock to 0.3–1.8%) says the shock side follows once the front history is right. So the O(ε²) front lead above must be included too.

## 6. POC-3 (2T, near-LTE): plan, received 2026-11-25

The spec is accepted with three notes.

1. **Λ(t).** Use `gate_tau_star.lambda_exponent` with separate (α_P, λ_P) and (α_R, λ_R); Λ ∝ χ. Step 1 maps Λ(t) for Tests 1–4 and the Garnier point at χ = 1, 10, 100.
2. **Structure of the 1/Λ term.** In the interior, a T₄ = T_r⁴ − T_m⁴ slaved to ∂F/∂m is the right leading term. As in POC-2, the global shift (δm_f, δp_f) comes from a linear ODE with shifted exponent γ_Λ = d ln Λ⁻¹/d ln t: −79/96 for Au at τ = 0 with equal exponents, and 0 at the Garnier point only if τ = τ\*, which it is not.
3. **Order of work.**
   - χ-sweep at the Garnier point first. It is globally self-similar for the hydro, so a 1/χ slope is clean, and the runs take 1–2 min each.
   - Then Tests 1–4 at χ = 1.
   - The surface photosphere (Λ_local ≲ 1) is cut off, as the spec says.
