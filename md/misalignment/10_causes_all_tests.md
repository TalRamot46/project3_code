# 10. The causes of the misalignment in every test, and what is not a cause (24 Dec 2026)

The short version of docs 01-09, extended from Test 3 to all six tests, with direct checks. It is the basis of Sec. V C of the paper. Code: `src/test_misalignment/causes_2026-12-24/`. Results: `results/misalignment/causes_2026-12-24/`.

## The answer

Three causes, each isolated by changing one property of the run. Lag of the shock, in percentage points:

| test | t [ns] | patching (1T - solution) | equilibration (2T - 1T) | transport (S8 - 2T) | total | main cause |
|---|---|---|---|---|---|---|
| 1 | 2 | 1.6 | 1.4 | 0.8 | 3.8 | patching, equilibration |
| 2 | 2 | 0.5 | 1.0 | 0.8 | 2.3 | equilibration, transport |
| 3 | 2 | 0.1 | 1.0 | 0.6 | 1.7 | equilibration |
| 3 | 50 | 0.1 (at 2 ns) | 0.3 | 0.2 | 0.6 | equilibration |
| 4 | 2 | 12.1 | 0.8 | 0.6 | 13.5 | patching |
| 4 | 50 | 4.8 | 0.2 | 0.2 | 5.2 | patching |
| 5 | 2 | 1.5 | 4.5 | 1.9 | 7.9 | equilibration |
| 5 | 50 | 1.0 | 1.0 | 0.7 | 2.7 | patching, equilibration |
| 6 | 2 | 2.8 | 6.0 | 2.4 | 11.2 | equilibration |
| 6 | 50 | 1.9 | 1.2 | 0.8 | 4.0 | patching |

- **Patching** (Pi - 1): the piston of the solution sits at m = 0, the real one at m_f. A piston at m_f with p_f lags by 0.8-1.0 (Pi - 1); the front pressure of the 1T runs is above p_f by 0.3-0.6 (Pi - 1), which brings the lag down to 0.5-0.6 (Pi - 1).
- **Equilibration** (t/t_eq): cold matter -> low ablation pressure -> slow shock -> missing momentum (lag) and low entropy (density error). The pressure recovers, the other two stay. Test 3: entropy up to -18%, density +17%, temperature -8%, pressure within 1%.
- **Transport**: the bath uses the diffusion (Marshak) coefficient 2/3. Transport needs the Milne value 0.7104, B_bath x 1.066. That removes 55-70% of the transport-diffusion difference in Tests 1, 5, 6. This also explains the open item "IMC velocity -1%, shock -0.6%, unchanged by 4x packets".

## What is not a cause

| candidate | check | result |
|---|---|---|
| nonzero flux, photon leakage past the front | Rosseland flux at 1.15 m_h; entropy of each element after the shock; 1T, 2T, S8, all tests | flux < 1e-4 of the surface flux after 0.03 ns (1 ns in Test 4); entropy changes < 0.2% (Test 3: < 0.04% between cell merges, 1% across a merge) |
| shocked region optically thin early | its optical depth in the runs | > 200 after 0.03 ns; Test 3 > 1e7 always; **Test 4: 18 at 0.5 ns, 106 at 1 ns, 430 at 2 ns**, entropy still conserved to 0.1%. The thin region is the ablated one |
| anything else behind the front | hydro only, from the state of the run at 0.1 ns (1 ns in Test 4; Test 3 from t = 0), with the run's own m_f(t) and p(t) | reproduces the lag of 1T, 2T and S8 runs to 0.1 point in all six tests, Test 4 also at 50 ns |
| hydro code, viscosity | hydro only with the solution's p_f at m = 0 | the solution's shock to 0.1% |
| front position (2T against 1T) | crossed drives | 2T pressure on the 1T front gives the 2T lag; the reverse changes the 1T lag by <= 0.3 point |
| density profile through t_eq | [09](09_omega_memory.md) | t/t_eq does not depend on omega |
| Monte Carlo noise | S8 against IMC | equal to 0.1 point |
| mesh | h/2 | <= 0.2% |

**Hydro-only runs with the wrong p_f** (old confusion): (i) the stored `p_abl` is read on the hot side of the density jump and is 4.5% low ([05 § 3](05_shocked_region.md)); (ii) the solution's p_f at m = 0 reproduces the solution, not the simulation, because it leaves out both the patch and the early pressure deficit; (iii) p_f at the moving m_f overestimates the lag, because the real front pressure is higher than p_f. Only the run's own pressure, read just beyond the front, at the run's own front, reproduces the run.

## Is the theory closed?

**Causes: yes.** Every lag is the sum of three isolated contributions, and nothing else enters the shocked region.

**Calculated from first principles, without simulations: not completely.**
1. The size of the ablation-pressure deficit as a function of t/t_eq is measured in the runs. The exponents of the memory are derived ((1 + tau_s), 2/(2 + tau_s), (1 - omega)/(2 - omega)); the coefficient 0.25 is a fit. The follow-up paper calculates it.
2. The coefficient 0.5-0.6 of the patching is measured. The first-order theory of the follow-up gives it, but is 3% short in Test 4 at 2 ns.
3. The lead of the heat front in Test 4 (6% at 2 ns) is only partly explained (40-70% in the follow-up).
4. The last 30-45% of the transport-diffusion difference is attributed to the finite optical depth, not tested separately.
5. Test 3, one temperature: no run beyond 2 ns.

## Beryllium (24 Dec, `be1.py`, `be2.py`; runs of `archive/be_long.md`)

| Be, 1 HeV | 2 ns | 100 ns | 1 us |
|---|---|---|---|
| t/t_eq (y = 0.05) | 0.5 | 7 | 36 |
| shock lag: patching (1T) | - | 2.6 | 2.2 |
| shock lag: equilibration | 11.0 | 3.8 | 1.4 |
| shock lag: transport (quick code) | 3.0 | 1.8 | 0.9 |

- Total at 1 us about 4.6%, worse than every test at its comparison time except Test 4. The blow-off is then 1.6 m long.
- The drive temperature does not help: the optical depth at a fixed time goes as T_s^-0.01 in Be.
- B_bath x 1.066 removes two thirds of the transport part, as in the other materials.
- The growing lag of the heat front, not explained in `be_long.md`: the radiation energy, which the solution neglects, gives 0.6% at 100 ns and 0.9% at 1 us. That is about 0.3 of the 0.8 points by which the 1T lag grows. The rest was not separated.

## Lag and entropy are two separate memories (24 Dec, `mom.py`, `snap.py`)

**The lag is missing impulse.** The momentum of the shocked region is the impulse of the front pressure, which gives, for a nearly uniform velocity, m_s^(2+nu) ~ double time integral of p, with rho_0 ~ m^-nu; in a uniform medium m_s^2 = (gamma+1) rho_0 (double integral of p). It gives the shock mass of the solution to 0.5-4%, and the extra lag of the diffusion runs, from their front pressures alone, to 0.1-1.0 point (law / run at 2 ns: 1.8/1.4, 1.2/1.0, 0.9/1.0, 3.5/4.5, 6.6/6.0 in Tests 1, 2, 3, 5, 6).

**Separation, hydro only, 2 ns (Test 3 | Test 1):**

| experiment | extra lag [points] | density of the matter shocked before 0.1 ns | its pressure |
|---|---|---|---|
| pressure 15% low before 0.1 ns | 1.63 / 2.49 | 1.18 / 1.18 | 1.00 |
| the same, impulse given back at 0.10-0.12 ns | 0.16 / 0.26 | 1.16 / 1.14 | 1.00 |
| only the entropy lowered by hand at 0.1 ns | 0.01 / 0.04 | 1.17 / 1.17 | 1.00 |

**One snapshot holds the history of the shock.** For a strong shock p rho^-gamma of an element gives D at the moment it was shocked, and dt = dm/(rho_0 D) gives the path of the shock. From a single snapshot of rho and p of a run, without the solution: m_s(t) to 1% in Cu, Al and Test 4 over the whole recoverable time, and to 2% in Test 3 from 0.06 to 2 ns. Not tested with noise or with a real EOS.

### The impulse law for rho_0 = rho_c x^-omega (`omega_lag.py`)

rho_0(m) = C m^-nu, nu = omega/(1-omega), C = rho_c^(1+nu) (1-omega)^-nu. Momentum: m_s u_1 ~ I = int p_f dt, u_1 = 2D/(gamma+1), D = (dm_s/dt)/rho_0(m_s). Hence

    m_s^((2-omega)/(1-omega)) ~ (gamma+1)/2 (2-omega)/(1-omega) C J,   J = int I dt

With p_f ~ t^tau_s: I = p_f t/(1+tau_s) ~ t^(1+tau_s), J = I t/(2+tau_s), and m_s ~ t^((2+tau_s)(1-omega)/(2-omega)), the exact exponent. An early hole Delta I (constant once the pressure has recovered) gives Delta J = Delta I t and

    lag = (1-omega)/(2-omega) (2+tau_s) Delta I / I(t) ~ t^-(1+tau_s)     for every omega

Hydro only, pressure 15% low before 0.1 ns, lag at 2 / 50 ns: 1.63 / 0.28, 2.49 / 0.41, 3.04 / 0.51 points for omega = 1/2, 0, -1/2; formula 1.48 / 0.25, 2.23 / 0.38, 2.67 / 0.45. Measured slopes -0.548, -0.561, -0.557 against -0.552. The formula is about 10% low because it takes the mean velocity as u_1.

### The density error follows from the lag (`kin.py`, `fig_pressure_response.py`)

Two shocks cross the same element at different times. With m_s ~ t^a and to first order in the lag l(t):

    Sigma_sim/Sigma = (D_sim/D)^2 = 1 - (2/a)(l + dl/dln t) at the time t_s when the element was shocked     (runs: 1-10%)

For an early error, l ~ t^-(1+tau_s) and t_s = t (m/m_s)^(1/a), so that

    rho_sim/rho - 1 = (-2 tau_s/(gamma a)) l(t) (m/m_s)^(-(1+tau_s)/a)

One number, the present lag, gives the density error of the whole shocked region: to about 15% in Tests 1 and 3 and in Cu at 50 ns, up to 30% low in Cu at 2 ns. An error phi t^-q with q < 1+tau_s gives l = (1-omega)/(2-omega) (1+tau_s)(2+tau_s)/[(1+tau_s-q)(2+tau_s-q)] phi(t) (patching, uniform tests: 1.2, 0.7, 1.1, 1.0 (Pi-1) against 1.0, 0.7, 1.0, 0.8 in hydro only with the piston at the front and p_f). Not valid for the patching of Test 4.

Sec. V of the paper is built on this since 24 Dec, 17:00 (green).
