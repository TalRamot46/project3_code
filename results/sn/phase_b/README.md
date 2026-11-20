# Phase B (S5): reading the radiation-only results

Numbers: `summary.md`. Figures: `figures/test*_radiation_only.png` (one per test) and
`figures/summary_vs_optical_depth.png`.

* **Gate: S_N and diffusion agree where the layer is thick.** In every test the heat
  fronts agree to 0.6-3%, and the surface temperatures to 0.5%. The difference is localized
  at the front, with S_N's front behind diffusion's. In the surface cell it is +-0.5%.
* **Gate: convergence in N.** S_4 to S_32 agree to <1e-4 in the front and <1e-5 in T_s.
  The S_N-vs-diffusion difference does not shrink with N, so it is **transport physics,
  not angular discretization**.
* **Energy** closes to 1e-12 or better in every run (Theorem 2 inside rad_hydro_sim).
* **Ordering.** The difference follows the hot layer's optical depth T(2 ns):
  Test 6 (Al, T = 5.7, -3.1%) > Test 5 (Cu, 11.7, -1.5%) > Test 4 (Au w=-0.5, 15, -0.9%) >
  Test 2 (22.6) > Test 1 (27.3), i.e. like 1/T (`summary_vs_optical_depth.png`). The plan
  expected Test 4 above Test 5. Without hydro, however, Test 4's low-density surface layer
  is not thinner than Cu's hot layer (15 vs 11.7 mean free paths), so the ordering by 1/T
  is the expected one. Test 3 (w=+0.5) is the outlier: T = 179, yet it shows -0.7%. Its
  graded mesh leaves cells many mean free paths thick at the front (the DD fixup
  region, plan finding 5). That is the likely cause, but it was not isolated here.
  Phase D's mesh study shows the same mechanism on Test 1: DD + fixup's front
  differs from LD's by 13% at 250 cells and by 0.4% at 2500.
* **<mu^2> at the surface** stays at 1/3 to within 2.5% (0.325 in Al, the thinnest).
  At the bath face the incoming half-range is isotropic by construction, and the
  outgoing half is close to isotropic because the hot layer is >5 mean free paths thick.
* **Cost.** S_16 is 3-5x faster than the diffusion solve, except in Test 3, where the
  optically thick surface cells need ~600 source iterations per step (c_eff -> 1).
  That is the case for DSA (S10).
