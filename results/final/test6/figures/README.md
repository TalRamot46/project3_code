# Test 6: Al, ω = 0: final comparison with the semi-analytic solution

![final](final_test6.png)

## Why this test needs what it needs

Aluminum is the least coupled material: its solution is self-consistent only after ~2 ns, i.e. at the paper's time itself. The paper-time comparison therefore needs the flux-calibrated bath; the late-time comparison uses the relay at 2 ns. At 2 ns the shock is 3% behind and the shocked entropy 7% low at any coupling, consistent with the patch (1 - 1/Pi = 5.6%); at 50 ns the one-temperature limit is within 2% (shock) and 4.6% (entropy), the relayed runs keep ~2% more entropy deficit (finite coupling after the relay), and IMC's heat front is ~1% behind diffusion's (marginally thin ablated layer).

**Corrections used**

- 30 K target
- graded surface mesh
- relay / analytic start at 2 ns (t/t_eq = 7.5)
- flux-calibrated bath for the cold start at 2 ns
- late time (50 ns)

**Not used, and why**

- T-calibrated bath (overdrives: heat front +14%, front pressure +30%)
- start at 0.1 ns (t/t_eq = 0.6): relaxes to non-equilibrium within ~1 ns

## Fronts against time

![fronts](fronts.png)

## Numbers

Fronts and pressure: run over the solution's. Shocked region (1.5 m_f to 0.97 of the nearer shock): median (range) over cells. IMC: mean of the seeds' profiles. Pressure: the largest in 15 cells beyond the heat front.

| run | t [ns] | heat front | shock | front pressure | ρ shocked | entropy shocked | u shocked |
|---|---|---|---|---|---|---|---|
| before: 2T diffusion, cold, 300 K, paper bath | 2 | 0.950 | 0.916 | 0.928 | 1.099 (1.027–1.185) | 0.825 (0.760–0.861) | 0.9581 |
| before: IMC, cold, 300 K, paper bath (3 seeds) | 2 | 0.914 | 0.890 | 0.902 | 1.131 (1.041–1.252) | 0.773 (0.699–0.819) | 0.9432 |
| 2T, cold, flux-calibrated bath | 2 | 1.016 | 0.961 | 1.050 | 1.046 (0.998–1.094) | 0.922 (0.880–0.945) | 0.9844 |
| IMC, cold, flux-calibrated bath | 2 | 0.979 | 0.936 | 1.042 | 1.073 (1.007–1.152) | 0.867 (0.814–0.907) | 0.9693 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 2 | 1.008 | 0.971 | 1.061 | 1.020 (0.971–1.075) | 0.931 (0.913–0.958) | 0.9762 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 5 | 1.001 | 0.974 | 1.048 | 1.018 (0.976–1.073) | 0.937 (0.917–0.963) | 0.9787 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 10 | 0.997 | 0.975 | 1.046 | 1.019 (0.980–1.075) | 0.943 (0.920–0.963) | 0.9805 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 20 | 0.995 | 0.977 | 1.043 | 1.018 (0.977–1.077) | 0.949 (0.924–0.964) | 0.9830 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 50 | 0.993 | 0.980 | 1.039 | 1.017 (0.985–1.071) | 0.954 (0.932–0.964) | 0.9859 |
| 2T, cold, T-calibrated bath | 2 | 1.137 | 1.056 | 1.118 | 0.927 (0.861–0.970) | 1.148 (1.113–1.240) | 1.0265 |
| 2T diffusion, relay at 2 ns | 2 | 1.008 | 0.971 | 1.056 | 1.022 (0.973–1.078) | 0.930 (0.914–0.956) | 0.9765 |
| 2T diffusion, relay at 2 ns | 5 | 0.991 | 0.972 | 1.006 | 1.007 (0.970–1.054) | 0.933 (0.915–0.976) | 0.9704 |
| 2T diffusion, relay at 2 ns | 10 | 0.987 | 0.970 | 1.014 | 1.019 (0.978–1.053) | 0.931 (0.915–0.976) | 0.9753 |
| 2T diffusion, relay at 2 ns | 20 | 0.986 | 0.971 | 1.012 | 1.025 (0.982–1.053) | 0.933 (0.915–0.976) | 0.9802 |
| 2T diffusion, relay at 2 ns | 50 | 0.987 | 0.975 | 1.017 | 1.027 (0.990–1.062) | 0.937 (0.915–0.976) | 0.9843 |
| IMC, relay at 2 ns (3 seeds) | 2 | 1.008 | 0.971 | 1.056 | 1.022 (0.973–1.078) | 0.930 (0.914–0.956) | 0.9765 |
| IMC, relay at 2 ns (3 seeds) | 5 | 0.978 | 0.970 | 1.000 | 0.993 (0.958–1.045) | 0.933 (0.898–0.967) | 0.9609 |
| IMC, relay at 2 ns (3 seeds) | 10 | 0.974 | 0.965 | 1.022 | 1.016 (0.968–1.053) | 0.926 (0.895–0.976) | 0.9689 |
| IMC, relay at 2 ns (3 seeds) | 20 | 0.975 | 0.965 | 1.017 | 1.030 (0.958–1.077) | 0.920 (0.884–0.990) | 0.9754 |
| IMC, relay at 2 ns (3 seeds) | 50 | 0.979 | 0.970 | 1.061 | 1.036 (0.925–1.170) | 0.924 (0.802–1.079) | 0.9814 |
| 2T diffusion, analytic start at 2 ns | 2 | 0.998 | 1.000 | 1.068 | 1.000 (1.000–1.000) | 1.001 (1.001–1.001) | 1.0002 |
| 2T diffusion, analytic start at 2 ns | 5 | 0.995 | 0.989 | 0.991 | 0.940 (0.918–1.081) | 1.001 (0.834–1.020) | 0.9597 |
| 2T diffusion, analytic start at 2 ns | 10 | 0.995 | 0.976 | 1.010 | 0.965 (0.934–1.106) | 1.000 (0.834–1.020) | 0.9686 |
| 2T diffusion, analytic start at 2 ns | 20 | 0.995 | 0.973 | 1.016 | 1.016 (0.956–1.132) | 0.935 (0.834–1.020) | 0.9780 |
| 2T diffusion, analytic start at 2 ns | 50 | 0.994 | 0.975 | 1.016 | 1.029 (0.968–1.130) | 0.935 (0.834–1.004) | 0.9834 |
| IMC, analytic start at 2 ns (3 seeds) | 2 | 0.998 | 1.000 | 1.068 | 1.000 (1.000–1.000) | 1.001 (1.001–1.001) | 1.0002 |
| IMC, analytic start at 2 ns (3 seeds) | 5 | 0.981 | 0.987 | 0.995 | 0.918 (0.897–1.072) | 1.000 (0.813–1.020) | 0.9481 |
| IMC, analytic start at 2 ns (3 seeds) | 10 | 0.981 | 0.971 | 1.037 | 0.954 (0.911–1.116) | 0.992 (0.806–1.025) | 0.9611 |
| IMC, analytic start at 2 ns (3 seeds) | 20 | 0.983 | 0.967 | 1.044 | 1.022 (0.933–1.147) | 0.920 (0.799–1.051) | 0.9735 |
| IMC, analytic start at 2 ns (3 seeds) | 50 | 0.985 | 0.970 | 1.092 | 1.038 (0.917–1.193) | 0.920 (0.792–1.079) | 0.9815 |


## Reproduce

```
uv run python -m test_misalignment.final_results --queue test6 --jobs 2
uv run python -m test_misalignment.final_figures test6
```
Every run is cached as `results/final/test6/runs/<run>.npz` with `<run>.json` (configuration, command); cached runs are never recomputed. Interactive slider: `slider/index.html`.
