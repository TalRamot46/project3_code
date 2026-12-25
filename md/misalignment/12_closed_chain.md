# 12. The chain from t/t_eq to the two errors is closed (25 Dec 2026)

Code: `src/test_misalignment/chain_2026-12-25/`. Results: `results/misalignment/chain_2026-12-25/`. Paper: Sec. V D and Appendix H (purple, waiting for approval).

## In one paragraph
Everything that goes wrong in the shocked region goes through one function of time, phi(t): how much the pressure at the heat front is too low. Two independent causes make phi: the patching (Pi - 1) and the slow equilibration (t/t_eq). The lag of the shock and the density error are two different averages of the history of phi.

## The equations
    phi(t) = 0.6 (Pi - 1) + F(t/t_eq),        F(x) = 0.2/(1 + x/4)^2
    phi_1 = (1+tau_s) int_0^1 phi(zt) z^tau_s dz                     missing part of the impulse J
    phi_2 = (1+tau_s)(2+tau_s) int_0^1 phi(zt) z^tau_s (1-z) dz      missing part of int J dt
    lag            = (1-omega)/(2-omega) phi_2(t)
    density error  = (2/gamma) [phi_1 - (1+tau_s)/(2+tau_s) phi_2]  at t_s = t (m/m_s)^(1/a_s)

Old Eqs. (91), (92) and (94) are limits of these: a power law, an early error, and the density after an early error.

## What is exact, what is calculated, what is fitted
| Step | Status |
|---|---|
| temperature gap (G/4) t_eq/t | exact to first order; G is a formula |
| phi_eq depends on t/t_eq only (for one material and tau) | exact for m_f << m_s without radiation energy (counting of dimensionless groups) |
| values of F | read from pairs of runs (diffusion against one temperature), Tests 1-3, 5, 6; about 1 point for x > 5, up to 5 points before (noise of Tests 1, 2). A calculation exists (united paper; it gives 0.23/(1+x/3.2)^2), but **the main paper must not cite or mention that paper** (Tal, 25 Dec) |
| why F has this size | one-zone model without fitted numbers: lags 1.1, 0.9, 0.7, 5.9, 6.5% |
| phi -> lag, density | momentum law, uniform velocity; first order |
| 0.6 (Pi - 1) | measured in runs |
| Pi - 1 | exact from the solution; close to -(omega+tau_s)/[(2-omega)(1+tau_s)] m_f/m_s (within 7%), zero for omega = -tau_s, where the shocked matter has a constant velocity |

## Checks at 2 ns (Tests 1, 2, 3, 5, 6)
- lag from the equilibration: theory 1.6, 0.9, 1.0, 4.6, 5.5%; runs 1.4, 1.1, 1.0, 4.5, 6.0%.
- total lag of the diffusion runs from the single formula: 3.5, 1.1, 1.0, 6.6, 8.9%. Solution corrected by (1 - lag): error of the shock position at most 0.55 points; runs 3.0, 1.5, 1.1, 6.0, 8.8%.
- density error: within 25% in Tests 1, 5, 6; 10% in Test 3 for m/m_s > 0.05.

## A correction of the intuition
A lower temperature does not mean a lower pressure at the same place. At t/t_eq = 7 the matter at y = 0.05 is 3-5% colder, but 10-14% denser, and its pressure is 4-6% higher. The front pressure is lower because it is the recoil of the blow-off, J ~ m_f c_T.

## Gaps
- Test 4: the chain does not hold (m_f/m_s is not small, the patched solution does not exist before 0.09 ns). Equilibration lag 1.9% instead of 0.8%, total 3.2% instead of 5.0% at 50 ns.
- F for t/t_eq < 1 is above the runs by 1-5 points.
- The product term (patching x equilibration) is neglected. The united paper has it.
- Transport adds a third part of phi, not included in F.

## Correction to the density formula (25 Dec, 03:00)
The density error is the entropy term minus the pressure that is still missing now: rho_sim/rho - 1 = (2/gamma)[phi_1 - (1+tau_s)/(2+tau_s) phi_2]_(t_s) - phi(t)/gamma. Eq. (92) of the paper has the first term only. This is right for the equilibration, whose phi vanishes, but not for the patching. With both causes: density of the diffusion runs within 1-2.5 points at 2 ns (without the term 3-6 points too high near the shock), entropy within about 4%.
