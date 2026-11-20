# Test 5: Cu, ω = 0: final comparison with the semi-analytic solution

![final](final_test5.png)

## Why this test needs what it needs

Copper's ablated plasma is marginally thin (optical depth ~3 at 2 ns) and its coupling slow: t/t_eq reaches 7 only at 1.3 ns. At 2 ns the paper bath leaves the matter 6% colder than the radiation at the surface and the energy 10% short; the flux-calibrated bath delivers the solution's energy. From the relay at 1.5 ns the runs stay in equilibrium. What remains at 2 ns (shock 1.6% behind, shocked entropy 3.5% low) is mostly the patch (1 - 1/Pi = 3%); at 50 ns the relayed runs keep a ~1% larger entropy deficit than the one-temperature limit, the imprint of the finite coupling just after the relay. IMC's heat front is ~1% behind diffusion's at late times: the ablated copper is only a few optical depths thick.

**Corrections used**

- 30 K target
- graded surface mesh
- relay start at 1.5 ns (t/t_eq = 7.9; surface 4.1)
- flux-calibrated bath for the cold start at 2 ns
- late time (50 ns)

**Not used, and why**

- T-calibrated bath: forcing the matter at the surface to T_s puts the radiation at 1.06 T_s and overdrives the ablation (+24% energy)
- analytic start before ~1.3 ns: the seeded equilibrium decays to the cold start's non-equilibrium

## Fronts against time

![fronts](fronts.png)

## Numbers

Fronts and pressure: run over the solution's. Shocked region (1.5 m_f to 0.97 of the nearer shock): median (range) over cells. IMC: mean of the seeds' profiles. Pressure: the largest in 15 cells beyond the heat front.

| run | t [ns] | heat front | shock | front pressure | ρ shocked | entropy shocked | u shocked |
|---|---|---|---|---|---|---|---|
| before: 2T diffusion, cold, 300 K, paper bath | 2 | 0.979 | 0.946 | 0.953 | 1.067 (1.023–1.139) | 0.877 (0.806–0.906) | 0.9772 |
| before: IMC, cold, 300 K, paper bath (3 seeds) | 2 | 0.960 | 0.925 | 0.940 | 1.093 (1.037–1.196) | 0.832 (0.745–0.871) | 0.9669 |
| 2T, cold, flux-calibrated bath | 2 | 1.037 | 0.985 | 1.030 | 1.019 (0.978–1.066) | 0.972 (0.906–0.988) | 0.9977 |
| IMC, cold, flux-calibrated bath | 2 | 1.019 | 0.966 | 1.016 | 1.043 (0.993–1.128) | 0.923 (0.822–0.962) | 0.9885 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 2 | 1.003 | 0.985 | 1.024 | 1.013 (0.978–1.038) | 0.964 (0.949–0.981) | 0.9903 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 5 | 1.000 | 0.986 | 1.014 | 1.011 (0.977–1.038) | 0.968 (0.952–0.981) | 0.9911 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 10 | 0.997 | 0.987 | 1.013 | 1.011 (0.973–1.036) | 0.971 (0.955–0.981) | 0.9919 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 20 | 0.996 | 0.989 | 1.014 | 1.010 (0.985–1.034) | 0.974 (0.959–0.981) | 0.9925 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 50 | 0.994 | 0.990 | 1.007 | 1.008 (0.991–1.023) | 0.977 (0.964–0.981) | 0.9930 |
| 2T diffusion, relay at 1.5 ns | 2 | 1.010 | 0.984 | 0.999 | 1.014 (0.980–1.109) | 0.964 (0.950–0.978) | 0.9906 |
| 2T diffusion, relay at 1.5 ns | 5 | 0.996 | 0.985 | 0.997 | 0.997 (0.967–1.037) | 0.967 (0.954–1.002) | 0.9832 |
| 2T diffusion, relay at 1.5 ns | 10 | 0.993 | 0.983 | 1.007 | 1.008 (0.978–1.042) | 0.967 (0.953–1.002) | 0.9871 |
| 2T diffusion, relay at 1.5 ns | 20 | 0.992 | 0.984 | 1.001 | 1.011 (0.982–1.044) | 0.966 (0.953–1.002) | 0.9904 |
| 2T diffusion, relay at 1.5 ns | 50 | 0.991 | 0.986 | 1.001 | 1.013 (0.985–1.031) | 0.967 (0.953–1.002) | 0.9921 |
| IMC, relay at 1.5 ns (3 seeds) | 2 | 1.008 | 0.984 | 0.995 | 1.009 (0.977–1.097) | 0.965 (0.943–0.984) | 0.9888 |
| IMC, relay at 1.5 ns (3 seeds) | 5 | 0.988 | 0.983 | 1.022 | 0.985 (0.944–1.032) | 0.967 (0.926–1.013) | 0.9749 |
| IMC, relay at 1.5 ns (3 seeds) | 10 | 0.985 | 0.978 | 1.036 | 1.006 (0.928–1.105) | 0.961 (0.874–1.082) | 0.9810 |
| IMC, relay at 1.5 ns (3 seeds) | 20 | 0.985 | 0.978 | 1.060 | 1.014 (0.958–1.061) | 0.956 (0.913–1.038) | 0.9867 |
| IMC, relay at 1.5 ns (3 seeds) | 50 | 0.986 | 0.981 | 1.112 | 1.018 (0.946–1.070) | 0.956 (0.912–1.041) | 0.9895 |
| 2T diffusion, analytic start at 1.5 ns | 2 | 1.000 | 0.999 | 0.941 | 0.996 (0.866–1.024) | 1.000 (1.000–1.021) | 0.9984 |
| 2T diffusion, analytic start at 1.5 ns | 5 | 0.995 | 0.989 | 0.993 | 0.975 (0.953–1.064) | 1.000 (0.880–1.021) | 0.9805 |
| 2T diffusion, analytic start at 1.5 ns | 10 | 0.996 | 0.983 | 0.998 | 0.982 (0.964–1.075) | 1.000 (0.880–1.021) | 0.9841 |
| 2T diffusion, analytic start at 1.5 ns | 20 | 0.995 | 0.983 | 0.999 | 0.989 (0.971–1.079) | 1.000 (0.880–1.021) | 0.9904 |
| 2T diffusion, analytic start at 1.5 ns | 50 | 0.994 | 0.986 | 1.001 | 1.014 (0.976–1.086) | 0.967 (0.880–1.021) | 0.9924 |
| IMC, analytic start at 1.5 ns (3 seeds) | 2 | 0.998 | 0.999 | 0.929 | 0.996 (0.867–1.025) | 1.000 (0.985–1.023) | 0.9983 |
| IMC, analytic start at 1.5 ns (3 seeds) | 5 | 0.986 | 0.988 | 0.999 | 0.961 (0.904–1.049) | 0.999 (0.881–1.087) | 0.9703 |
| IMC, analytic start at 1.5 ns (3 seeds) | 10 | 0.986 | 0.978 | 1.013 | 0.978 (0.936–1.067) | 0.996 (0.883–1.059) | 0.9778 |
| IMC, analytic start at 1.5 ns (3 seeds) | 20 | 0.987 | 0.978 | 1.072 | 1.008 (0.898–1.102) | 0.963 (0.865–1.125) | 0.9859 |
| IMC, analytic start at 1.5 ns (3 seeds) | 50 | 0.988 | 0.981 | 1.101 | 1.019 (0.872–1.126) | 0.954 (0.831–1.169) | 0.9892 |
| 2T, cold, T-calibrated bath | 2 | 1.202 | 1.119 | 1.135 | 0.856 (0.820–0.921) | 1.366 (1.287–1.438) | 1.0534 |


## Reproduce

```
uv run python -m test_misalignment.final_results --queue test5 --jobs 2
uv run python -m test_misalignment.final_figures test5
```
Every run is cached as `results/final/test5/runs/<run>.npz` with `<run>.json` (configuration, command); cached runs are never recomputed. Interactive slider: `slider/index.html`.
