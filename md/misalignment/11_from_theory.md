# 11. What the main paper takes from simulations, now calculated (24 Dec 2026, evening)

Closes items 1 and part of 2 of "Is the theory closed?" in [10](10_causes_all_tests.md). Code: `src/continuation/snapshot_and_combined_2026-12-24/`. No simulation enters the theory.

## In one paragraph
The ablated plasma starts thin and cold, so its pressure is too low by an amount that depends almost only on t/t_eq. The similarity family of the united paper gives this amount. The shock then integrates it. The shock is also slowed by the ablated mass, and the two effects are not independent: the shock can only leave the heat front once the front has slowed to the speed of the shock, and the slab has the mass m_s - m_f, not m_s. One equation of motion contains all of this.

## 1. Pressure deficit at a given t/t_eq
| t/t_eq | 1 | 2.5 | 5 | 7 | 10 | 20 |
|---|---|---|---|---|---|---|
| two temperatures (Au / Cu / Al) [%] | 13.1 / 12.4 / 14.1 | 7.5 / 7.1 / 7.3 | 3.7 / 3.7 / 3.4 | 2.3 / 2.5 / 2.1 | 1.1 / 1.5 / 1.1 | -0.1 / 0.4 / 0.2 |
| transport (Au / Cu / Al) [%] | 17.1 / 16.6 / 18.7 | 11.1 / 10.7 / 11.3 | 6.6 / 6.5 / 6.5 | 4.7 / 4.8 / 4.6 | 3.0 / 3.3 / 3.1 | 0.9 / 1.5 / 1.3 |

- The main paper reads from the runs: 7% at 2.5, 2-4% at 7, < 1% above 20, 16% at 0.4 in gold. Theory: 7.1-7.5, 2.1-2.5, < 0.5, 17.1.
- Directly against the runs of Tests 1, 3, 5, 6: within 0.8 points at all times.
- Lag due to the equilibration at 2 ns, theory / run: Test 1 1.1 / 1.4, Test 3 0.9 / 1.0, Test 5 4.3 / 4.5, Test 6 5.9 / 6.0.
- The fitted coefficient 0.25 of the rule 0.25 (t/t_eq)^(-2/3): theory 0.20-0.25 in the uniform tests, 0.25-0.33 in dense walls.

## 2. The combined term
Runs at solid density and at 100 times this density: at the same optical depth the lag is smaller at the solid density by a constant fraction (Al 19-22%, Cu 9-14%, Au 12-20%), although the pressure deficit is the same to 1.5 points. So it is mechanics, not radiation:

    (m_s - m_f)(m_s'' + nu m_s'^2/m_s) + m_s'^2 = (r+2)/2 rho_0(m_s) p_+(t),     start: m_s = m_f, m_f'^2 = (r+2)/2 rho_0 p_+

| m_s theory / S8 at 0.5 ns | Test 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| patched | 1.065 | 1.050 | 1.033 | 1.198 | 1.122 | 1.181 |
| product, full lag | 0.993 | 1.000 | 1.001 | 1.058 | 0.984 | 0.974 |
| one equation | 1.006 | 1.003 | 1.007 | **1.152** | 0.995 | 0.992 |
| hydrodynamics of the slab, same start | 1.015 | 1.001 | - | 1.33 | 0.997 | 0.980 |

Honest accuracy 1-2% at 0.5 ns: the ODE assumes a uniform velocity. Test 4 fails, because the first-order correction of the front pressure is used where m_f/m_s is of order one.

## 3. The transport part of the lag (closes item 4 of "Is the theory closed?" in [10](10_causes_all_tests.md))
| at 2 ns | Test 1 | Test 5 | Test 6 |
|---|---|---|---|
| transport minus diffusion, theory / run [points] | 0.8 / 0.8 | 1.8 / 1.9 | 2.2 / 2.4 |
| removed by the bath x 1.066, theory [%] | 63 | 57 | 53 |

The runs give 55-70%. In the calculation the rest is the finite optical depth by construction (`bathfrac.py`). At 50 ns: Test 5 0.6 / 0.7, Test 6 0.7 / 0.8 points, 68-69% removed.

## 4. The coefficient 0.6 of (Pi - 1)
First-order theory: 0.60, 0.69, 0.64 in Tests 1, 5, 6 at 2 ns; the one-temperature runs give 0.5-0.6. Front pressure above p_f: 1.3, 1.1, 1.5% against 1.1, 1.0, 2.0% (+-0.9 in Test 6). Test 4: 8% against 13%.

In the main paper since 24 Dec, 19:50 (Secs. V B, C, F, G, green, waiting for approval), cited as "in preparation".

## Still open
- Test 4: size of the front pressure (first order gives 1.08 p_f at 2 ns, the run 1.12) and the 6% lead of the heat front. Needs a coupled or second-order solution.
- At T = 1.5 the lag is still 17-18% (of its value) too large in Cu and Al.
