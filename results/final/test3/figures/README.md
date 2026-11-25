# Test 3: Au, ω = +0.5: final comparison with the semi-analytic solution

![final](final_test3.png)

## Why this test needs what it needs

omega = +1/2: the shock sweeps ~200 times the ablated mass, so the matter shocked during the non-equilibrium first ~0.1 ns is 21% of the shocked mass and fills half of a log-mass plot. Its entropy deficit (0.83 diffusion, 0.79 IMC) is frozen in the adiabatic shocked region. Equilibrium from the start removes it completely; the patch is exact here.

**Corrections used**

- 30 K target
- graded surface mesh (first cell 1e-4 mg/cm^2, 3% growth)
- 0.3% growth in the shocked region
- relay start at 0.1 ns (chi = 1000 to 0.1 ns, then chi = 1 / IMC)

**Not used, and why**

- calibrated baths (gold, equilibrium)
- late time: Pi - 1 < 1e-3, the patch is exact

## Fronts against time

![fronts](fronts.png)

## Numbers

Fronts and pressure: run over the solution's. Shocked region (1.5 m_f to 0.97 of the nearer shock): median (range) over cells. IMC: mean of the seeds' profiles. Pressure: the largest in 15 cells beyond the heat front.

| run | t [ns] | heat front | shock | front pressure | ρ shocked | entropy shocked | u shocked |
|---|---|---|---|---|---|---|---|
| before: 2T diffusion, cold, 300 K, paper bath | 1 | 0.991 | 1.000 | 0.955 | 0.942 (0.351–0.975) | 1.076 (1.068–3.709) | 0.9931 |
| before: 2T diffusion, cold, 300 K, paper bath | 2 | 0.990 | 1.000 | 0.955 | 0.943 (0.419–0.970) | 1.077 (1.068–2.961) | 0.9935 |
| before: IMC, cold, 300 K, paper bath (3 seeds) | 1 | 0.980 | 0.986 | 0.953 | 0.970 (0.501–1.083) | 1.027 (0.948–2.237) | 0.9802 |
| before: IMC, cold, 300 K, paper bath (3 seeds) | 2 | 0.984 | 0.990 | 0.956 | 0.970 (0.580–1.098) | 1.038 (0.949–1.829) | 0.9851 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 1 | 0.990 | 0.998 | 1.005 | 0.991 (0.950–1.032) | 1.009 (0.999–1.069) | 0.9993 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 2 | 0.990 | 0.999 | 0.999 | 0.992 (0.960–1.027) | 1.006 (0.998–1.051) | 0.9989 |
| 2T diffusion, relay at 0.1 ns | 1 | 0.990 | 0.996 | 1.001 | 0.990 (0.946–1.033) | 1.005 (0.983–1.054) | 0.9935 |
| 2T diffusion, relay at 0.1 ns | 2 | 0.989 | 0.996 | 1.000 | 0.994 (0.953–1.031) | 1.004 (0.983–1.054) | 0.9947 |
| IMC, relay at 0.1 ns | 1 | 0.987 | 0.993 | 1.020 | 0.983 (0.907–1.049) | 1.007 (0.959–1.053) | 0.9854 |
| IMC, relay at 0.1 ns | 2 | 0.987 | 0.993 | 1.113 | 1.001 (0.865–1.126) | 1.005 (0.957–1.058) | 0.9897 |
| 2T diffusion, analytic start at 0.1 ns | 1 | 0.994 | 0.998 | 0.994 | 0.997 (0.945–1.035) | 1.000 (0.985–1.070) | 0.9983 |
| 2T diffusion, analytic start at 0.1 ns | 2 | 0.991 | 0.998 | 0.995 | 0.995 (0.945–1.023) | 1.000 (0.985–1.070) | 0.9974 |
| IMC, analytic start at 0.1 ns (3 seeds) | 1 | 0.990 | 0.993 | 1.032 | 0.991 (0.884–1.073) | 1.001 (0.958–1.072) | 0.9888 |
| IMC, analytic start at 0.1 ns (3 seeds) | 2 | 0.988 | 0.994 | 1.017 | 0.998 (0.903–1.092) | 1.001 (0.958–1.072) | 0.9901 |


## Reproduce

```
uv run python -m test_misalignment.final_results --queue test3 --jobs 2
uv run python -m test_misalignment.final_figures test3
```
Every run is cached as `results/final/test3/runs/<run>.npz` with `<run>.json` (configuration, command); cached runs are never recomputed. Interactive slider: `slider/index.html`.
