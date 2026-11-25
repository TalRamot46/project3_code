# Test 2: Au, ω = 0, T_s ∝ t^τ, τ = 158/1285: final comparison with the semi-analytic solution

![final](final_test2.png)

## Why this test needs what it needs

The rising surface temperature keeps the shocked pressure profile nearly flat (tau_s = -0.12), so Pi - 1 = 0.006 although m_f/m_s = 8%: the patch is nearly exact and the test is the cleanest benchmark of the set.

**Corrections used**

- 30 K target
- graded surface mesh
- relay start at 0.2 ns (t/t_eq = 9.8)
- late time (20 ns)

**Not used, and why**

- calibrated baths (gold, equilibrium)
- analytic start (patched-profile marks)

## Fronts against time

![fronts](fronts.png)

## Numbers

Fronts and pressure: run over the solution's. Shocked region (1.5 m_f to 0.97 of the nearer shock): median (range) over cells. IMC: mean of the seeds' profiles. Pressure: the largest in 15 cells beyond the heat front.

| run | t [ns] | heat front | shock | front pressure | ρ shocked | entropy shocked | u shocked |
|---|---|---|---|---|---|---|---|
| before: 2T diffusion, cold, 300 K, paper bath | 2 | 0.993 | 0.999 | 0.953 | 0.999 (0.971–1.029) | 0.996 (0.994–1.000) | 0.9974 |
| before: IMC, cold, 300 K, paper bath (3 seeds) | 2 | 0.988 | 0.985 | 0.949 | 1.011 (0.971–1.054) | 0.977 (0.922–1.010) | 0.9936 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 2 | 0.993 | 0.995 | 1.014 | 0.999 (0.959–1.043) | 0.995 (0.990–1.001) | 0.9970 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 5 | 0.991 | 0.995 | 1.001 | 0.997 (0.957–1.036) | 0.996 (0.991–1.001) | 0.9965 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 10 | 0.990 | 0.995 | 1.008 | 0.996 (0.965–1.037) | 0.995 (0.991–1.001) | 0.9959 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 20 | 0.989 | 0.995 | 0.995 | 0.996 (0.970–1.032) | 0.995 (0.990–1.000) | 0.9951 |
| 2T diffusion, relay at 0.2 ns | 2 | 0.990 | 0.990 | 1.011 | 1.006 (0.948–1.032) | 0.983 (0.972–1.056) | 0.9943 |
| 2T diffusion, relay at 0.2 ns | 5 | 0.990 | 0.992 | 1.001 | 1.006 (0.960–1.037) | 0.987 (0.972–0.992) | 0.9956 |
| 2T diffusion, relay at 0.2 ns | 10 | 0.989 | 0.993 | 0.995 | 1.003 (0.958–1.043) | 0.990 (0.977–0.993) | 0.9956 |
| 2T diffusion, relay at 0.2 ns | 20 | 0.988 | 0.994 | 0.994 | 0.999 (0.971–1.028) | 0.990 (0.986–0.993) | 0.9950 |
| IMC, relay at 0.2 ns (3 seeds) | 2 | 0.988 | 0.985 | 1.027 | 1.012 (0.918–1.085) | 0.971 (0.921–1.070) | 0.9905 |
| 2T diffusion, analytic start at 0.2 ns | 2 | 0.995 | 0.988 | 1.008 | 1.012 (0.968–1.098) | 0.981 (0.890–1.000) | 0.9940 |
| 2T diffusion, analytic start at 0.2 ns | 5 | 0.992 | 0.990 | 1.012 | 1.009 (0.959–1.047) | 0.985 (0.952–0.992) | 0.9956 |
| 2T diffusion, analytic start at 0.2 ns | 10 | 0.991 | 0.992 | 0.999 | 1.004 (0.961–1.036) | 0.989 (0.970–0.993) | 0.9961 |
| 2T diffusion, analytic start at 0.2 ns | 20 | 0.990 | 0.994 | 0.995 | 1.001 (0.969–1.033) | 0.991 (0.982–0.993) | 0.9957 |
| IMC, analytic start at 0.2 ns (3 seeds) | 2 | 0.988 | 0.980 | 1.053 | 1.022 (0.943–1.096) | 0.957 (0.881–1.048) | 0.9883 |


## Reproduce

```
uv run python -m test_misalignment.final_results --queue test2 --jobs 2
uv run python -m test_misalignment.final_figures test2
```
Every run is cached as `results/final/test2/runs/<run>.npz` with `<run>.json` (configuration, command); cached runs are never recomputed. Interactive slider: `slider/index.html`.
