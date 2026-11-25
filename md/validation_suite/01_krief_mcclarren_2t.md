# Suite A — non-equilibrium Marshak waves with a power-law density (Derei, Krief & McClarren 2024)

**Purpose.** Check our two-temperature (2T) gray diffusion numerics against exact solutions. These solutions cover the features we use in the theory extensions: separate total (k_t) and absorption (k_a) opacities, β ≠ 4, and ρ ∝ x^−ω. The reference is the self-similar family of Derei et al., Phys. Fluids 36, 127149 (2024), Tests 1–6.

## 1. Model and similarity reduction

The equations are E_t = ∂x(D ∂x E) + c k_a (U − E) and u_t = c k_a (E − U), with U = aT⁴ and D = c/(3 k_t). The closures are:

- k_t = T^−α ρ^{1+λ}/G
- k_a = T^−α′ ρ^{1+λ′}/G′
- u = F T^β ρ^{1−μ}

The density is ρ = ρ0 x^−ω, and the drive is T(0,t) = T0 t^τ.

The problem is self-similar if and only if three exponent conditions hold. In closed form these are Eqs. (17), (18) and (24) of the paper. Exact Fraction arithmetic (`KMTest.check_exponents`) confirms all six tests satisfy:

- τα + δ(ω(1+λ) − 2) = −1
- α′τ + δω(1+λ′) = 1
- τ(β − 4 + α′) + δω(λ′ + μ) = 1

With E = E0 t^{4τ} f(ξ), U = E0 t^{4τ} g(ξ) and ξ = x / (t^δ (K E0^{α/4})^{1/(2−ω(1+λ))}), the ODEs are:

- 4τf − δξf′ = (ξ^{ω(1+λ)} g^{α/4} f′)′ − A ξ^{−ω(1+λ′)} g^{−α′/4}(f − g)
- 4τg − δξg′ = B ξ^{−ω(λ′+μ)} g^{1−(α′+β)/4}(f − g)

The boundary condition is f(0) = 1, with f = g = 0 at the front ξ0.

The constants are A = M E0^{−α′/4} X0^{−ω(1+λ′)} and B = P E0^{1−(α′+β)/4} X0^{−ω(λ′+μ)}, with X0 = (K E0^{α/4})^{1/(2−ω(1+λ))}. Evaluated in keV, ns and cm, they reproduce the user's table (Test 1: A = 1.7525, B = 4.1562, x_F(1 ns) = 0.83326 cm).

## 2. Shooting from the front: local asymptotics (new)

The paper shoots from ξ0 inward but does not give the starting asymptotics. We derived them. Let s = ξ0 − ξ and W0 = ξ0^{ω(1+λ)}. The integrated f-equation gives δξ0 f ≈ W0 g^{α/4} df/ds, so g ∝ s^q with q = 4/α. The g-equation then fixes f ∝ s^p with p = q(α′+β)/4 − 1. There are two regimes:

- **p < q: non-equilibrium front (Tests 1, 2, 6).** Here g ≪ f. The coefficient G = W0 C_g^{α/4} solves p²G² − δξ0 p G − A′ = 0. A′ = A ξ0^{−ω(1+λ′)} enters only when α′ = α, because only then is the coupling term of the same order. Then C_f = δξ0 q C_g^{(α′+β)/4}/B′.
- **p ≥ q: equilibrium front (Tests 3, 4, 5).** Here f ≈ g ∝ s^{4/α}, with a correction f − g ∝ s^{q(α′+β)/4 − 1}. This is consistent because β > 4 makes the material energy negligible at the front.

The integration uses the variables (f, g, S), where S = −ξ^{ω(1+λ)} g^{α/4} f′ is the similarity flux. It runs in ln ξ with Radau, rtol 1e-10 and a relative-only atol. When ω > 0, the analytic tail f(0) = f(ξm) + S g^{−α/4} ξm^{1−ω(1+λ)}/(1−ω(1+λ)) closes the integral to ξ = 0. The root in ξ0 is found with brentq.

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

**The Test 4 difference (2.4e-4 in ξ0, 1.3e-4 in Table II) is converged on our side.** Our ξ0 does not change by more than 1e-9 when we vary the start distance from the front (1e-6 to 1e-10), the tolerance (1e-10 vs 1e-12), or the inner cutoff (1e-7 to 1e-15). With ω > 0, f approaches f(0) only as ξ^{1−ω(1+λ)}, which is ξ^{0.31} for Test 4. If one imposes f = 1 at ξ ≈ 2×10⁻¹⁰ ξ0 instead of in the limit ξ → 0, the paper's ξ0 comes out exactly. The same holds for Test 3, at 4×10⁻¹⁰ ξ0, with a residual of only 1.5e-5. The paper's values are therefore consistent with a finite inner cutoff in the integration.

The Marshak bath follows Eq. (48): T_bath = (1 + 𝔅 t^{δ−1})^{1/4} T0 t^τ with 𝔅 = (2/c) X0 S(0). Its values are 0.202, 0.359, 0.041, 0.059, 0.089 and 0.320 for Tests 1–6.

## 3. Diffusion code (`km_diffusion.py`)

The medium is frozen, so this is a standalone Eulerian code. The thesis rad-hydro uses one σ for both D and the coupling, and its Lagrangian grid cannot represent ρ = x³ → 0 (Test 6). The discretisation otherwise mirrors `rad_hydro_sim.simulation.radiation_step`:

- **Time stepping.** Backward Euler. The material equation is eliminated with the Fleck-type linearisation U = U_k + η(u − u_k), η = dU/du, so each step is one tridiagonal solve. There are 2 Picard updates of the opacities per step, and the step size adapts to keep the relative change of T_r ≤ 5%. Cutting this to 1% changes L1 by only 2%, so time error is negligible.
- **Exact density integrals.** The x^{−ω·p} factors are integrated exactly: cell averages of ρ^{1−μ} and ρ^{1+λ′}, and face resistances ∫x^{−ω(1+λ)}dx/D_T(T). Using naive cell densities instead gave 5× larger errors for ω > 0, where ρ is singular at the wall.
- **Boundaries.** Dirichlet E = aT_s⁴ on the wall face. Marshak F = (aT_bath⁴ − E0)/(2/c + R0/D_T). At the right boundary there is zero flux at 1.25 x_F(1 ns).
- **Grid.** Uniform for ω ≥ 0. For ω < 0, a geometric ramp from 1e-4 x_max grows by 5% per cell and then joins a uniform grid, so the steep g(x) layer at the wall and the front are both resolved.
- **Monotone exchange limiter.** Within a step the material temperature may not cross the radiation temperature. Any excess is returned to E, so energy is conserved. This is needed for β < 4, where U is convex in u and the tangent linearisation overshoots in cells with small heat capacity.

## 4. Results (cold start, run to 1 ns, profiles where x_F(t) = 20, 60, 100% of x_F(1 ns))

![profiles](../../results/validation_suite/km_2t/figures/km_profiles.png)
![convergence](../../results/validation_suite/km_2t/figures/km_convergence.png)

<!-- AUTO:A_diff -->
| Test | BC | L1(T_r) 20% | L1(T_r) 60% | L1(T_r) 100% | L1(T) 100% | L∞ interior (T_r) | order (L1) |
|---|---|---|---|---|---|---|---|
| 1 | Dirichlet | 5.9e-04 | 2.1e-04 | 1.2e-04 | 1.1e-04 | 1.7e-04 | 1.12 |
| 1 | Marshak | 6.0e-04 | 2.1e-04 | 1.2e-04 | 1.1e-04 | 1.7e-04 | 1.11 |
| 2 | Dirichlet | 5.6e-03 | 2.9e-03 | 1.8e-03 | 7.7e-04 | 1.6e-04 | 0.75 |
| 2 | Marshak | 5.6e-03 | 2.9e-03 | 1.8e-03 | 7.7e-04 | 2.0e-04 | 0.75 |
| 3 | Dirichlet | 1.1e-02 | 4.9e-03 | 3.4e-03 | 2.6e-03 | 4.7e-03 | 0.73 |
| 3 | Marshak | 1.3e-01 | 2.6e-02 | 1.3e-02 | 1.1e-02 | 2.3e-02 | 1.34 |
| 4 | Dirichlet | 6.6e-03 | 3.5e-03 | 2.7e-03 | 2.3e-03 | 4.0e-03 | 0.56 |
| 4 | Marshak | 1.1e-02 | 4.8e-03 | 3.2e-03 | 2.8e-03 | 5.5e-03 | 0.76 |
| 5 | Dirichlet | 8.6e-04 | 2.2e-04 | 1.1e-04 | 1.1e-04 | 1.2e-04 | 1.27 |
| 5 | Marshak | 2.8e-03 | 8.2e-04 | 4.7e-04 | 4.7e-04 | 7.9e-04 | 1.10 |
| 6 | Dirichlet | 9.6e-04 | 4.8e-04 | 1.3e-04 | 1.4e-04 | 1.7e-05 | 1.04 |
| 6 | Marshak | failed | | | | | |
<!-- /AUTO:A_diff -->

All errors are normalised by T_s(t). "L∞ interior" is taken over x < 0.9 x_F. The global L∞ (5–40%) is set entirely by the front cell: the exact front has an infinite slope, so a sub-cell shift gives an O(1) pointwise error. We therefore report the front position separately. The level T_r = 0.1 T_s is within 0.1–0.3% at N = 1000.

**Reading the orders.**

- **First order (Tests 1, 5, 6).** The profiles are smooth enough.
- **0.55–0.75 (Tests 2, 3, 4).** The convergence is limited by the singular layers of the exact solution: f − f(0) ∝ ξ^{1−ω(1+λ)} for ω > 0, and g ~ ξ^p at the wall for Test 2. The error still falls monotonically and stays at a few 1e-3 at N = 1000.
- **Marshak vs Dirichlet.** The two agree for Tests 1, 2 and 5. Test 3 with Marshak starts worse (the bath flux has to build the wall layer) but converges faster (order 1.3).
- **Open issue: Test 6 with Marshak is unstable** (see README). The Dirichlet run of the same test is the most accurate in the suite.
