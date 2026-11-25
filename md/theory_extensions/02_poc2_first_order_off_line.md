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

## 5. Shock side (`poc2_shock.py`, `target_hydro.py`)

![shock side](../../results/theory_extensions/poc2/figures/poc2_shock_side.png)

**Model.** The target is exact 1-D Lagrangian hydro, driven at the moving front m_f(t).
- The code is the "fix B" target from `src/menahem_new/legacy/moving_front_shock.py`. It was validated there to 0.1–0.2% against PistonShock, and to 0.3–1.8% against the simulations when given their own front history.
- The front is "massless": swallowed cells leave with their momentum.
- **The closure question of `02_patching.md` §5 no longer arises.** The pressure on the target is the first-order heat solution's front pressure, minus the swallowing-front jump:

  p_b(t) = P_f(t) [1 + g(t) δP_f/P_f] − ṁ_f² V₊,  with V₊ the target's own specific volume at the front.

  The ablated layer's response to the front's deceleration is f₁, not an assumption.

**Comparison.** The model is compared with the χ = 1000 Dirichlet runs. 3000 target cells; the change from 1500 to 3000 is ≤1.5% at 0.5 ns and ≤0.5% from 2 ns on.

| m_s sim / model | 0.5 ns (ε = 0.50) | 1 ns | 2 ns (0.28) | 5 ns | 10 ns (0.14) |
|---|---|---|---|---|---|
| Test 4: Menahem (patched) | 0.843 | 0.849 | 0.869 | 0.899 | 0.918 |
| Test 4: rigid heat + moving front (fix B) | 0.993 | 1.023 | 1.045 | 1.058 | 1.057 |
| Test 4: f₀+gf₁, no jump | 0.851 | 0.885 | 0.920 | 0.955 | 0.972 |
| **Test 4: POC-2 (f₀+gf₁ + jump)** | **0.916** | **0.938** | **0.963** | **0.986** | **0.995** |
| Test 4: POC-2 + 0.65ε² front lead (empirical) | 0.915 | 0.948 | 0.975 | 0.997 | 1.004 |
| Test 1: Menahem (patched) | 0.977 | 0.980 | 0.982 | — | — |
| **Test 1: POC-2** | **1.008** | **1.005** | **1.004** | — | — |

- **Test 4's shock error falls from −13% to −3.7% at 2 ns, and from −8.2% to −0.5% at 10 ns.** The residual decays like ε² (0.037 × (0.143/0.28)² ≈ 0.010 against 0.005 observed), as a first-order theory should.
- Legacy fix B with the rigid heat drive is closer at 0.5 ns by accident. It converges to a 5.7% error at late times (ε → 0), because without f₁ the front pressure is wrong at O(ε).
- **Each of the three ingredients is needed:**
  - the body-force pressure f₁, which pushes the shock forward;
  - the momentum the front swallows (ṁ_f u_f), built into the moving boundary, which holds it back;
  - the jump ṁ_f²V₊ (Test 4: ε^{1.28}, review item 3), which is worth 6–7% at 0.5–2 ns.
- Adding the empirical O(ε²) front lead moves Test 4 by up to +1.2%. That is the size of the next order. Test 1 changes by <0.2%.

**Status.** The shock side is a hybrid: an analytic heat side plus an exact hydro integration of the target (seconds per run). A fully semi-analytic target needs the linearised PistonShock with the piston at η = ε. That is singular at η → 0 for ω < ω\* (V ∝ η^{k_A/γ}), so it would need an inner layer at the piston. Deferred.

## 6. POC-3 (2T, near-LTE): plan, received 2026-11-25

The spec is accepted with three notes.

1. **Λ(t).** Use `gate_tau_star.lambda_exponent` with separate (α_P, λ_P) and (α_R, λ_R); Λ ∝ χ. Step 1 maps Λ(t) for Tests 1–4 and the Garnier point at χ = 1, 10, 100.
2. **Structure of the 1/Λ term.** In the interior, a T₄ = T_r⁴ − T_m⁴ slaved to ∂F/∂m is the right leading term. As in POC-2, the global shift (δm_f, δp_f) comes from a linear ODE with shifted exponent γ_Λ = d ln Λ⁻¹/d ln t: −79/96 for Au at τ = 0 with equal exponents, and 0 at the Garnier point only if τ = τ\*, which it is not.
3. **Order of work.**
   - χ-sweep at the Garnier point first. It is globally self-similar for the hydro, so a 1/χ slope is clean, and the runs take 1–2 min each.
   - Then Tests 1–4 at χ = 1.
   - The surface photosphere (Λ_local ≲ 1) is cut off, as the spec says.

## 6. Test 4's heat-front lead (≈ 0.6 ε²): what it is *not* (`poc2_front_inner.py`, `poc2_finite_density.py`)

**What it is.** A global stretch of the heat region's temperature profile toward the front. Measured sim/S–M shifts of the T = L T_s crossings:

| | L = 0.3 | 0.5 | 0.7 | 0.85 |
|---|---|---|---|---|
| 0.5 ns | +17% | +14% | +11% | +9% |
| 4.5 ns | +3.3% | +2.6% | +1.5% | +0.5% |

Test 1 is ≤0.8% at all levels.

**Ruled out:**
1. **Early-time memory.** A run seeded from S–M at 0.3 ns (`sim_test.py --start seeded`) has the same lead by 1–2 ns (m_heat 1.5308×10⁻³ against 1.5343×10⁻³ cold at 2 ns). The lead is quasi-steady.
2. **Preheat of the swallowed matter (local inner layer).** The 1T front structure with the shock-heated incoming matter (T₊ = 0.12–0.24 T_s) shifts the T = 0.3 T_s crossing locally by < 1% of m_f. S–M's whole 0 → 0.3 T_s rise spans only 0.7% of m_f. Also, the incoming energy ratio e₊/ē ∝ ε^{1.1}, not ε².
3. **Finite V₊ as outer front data.** Perturbing the front values (V₊, momentum jump, no extra flux) gives the opposite sign (a lag) and scales as ε^{1.0}.
4. **The first-order body force.** It reproduces the heat-region *pressure* to ≤1% but predicts level shifts of ≤0.6%.

5. **The nonlinear static body force** (`poc2_second_order.py`). Heat solves with a constant body force of Test 4's size (g = −0.23 at 0.5 ns) shift the T-level crossings by −0.4%, the wrong sign, while P_f rises by 12%. The g² response does not stretch the profile.

**Open.** A genuinely second-order global effect: O(ε²) and quasi-steady, strongest near the front. The candidates left are time-dependence beyond the γ-shifted first order (the profile is not quasi-self-similar at second order) and the coupling of the body force to the finite-density front. This is the remaining part of Test 4's −3.7% shock residual: adding the empirical 0.65 ε² lead recovers about a third of it (02 §5).
