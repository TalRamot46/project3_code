# Test 1: Au, ω = 0, T_s = 1 HeV: final comparison with the semi-analytic solution

![final](final_test1.png)

## Why this test needs what it needs

Gold is opaque and strongly coupled: equilibrium is reached by ~10 ps. The remaining 3.5-5% entropy deficit of the shocked matter at 2 ns is the patching error (Pi - 1 = 0.027), present identically in the one-temperature limit (~1% more is the matter shocked before t/t_eq ~ 7), and it shrinks toward 20 ns as Pi -> 1.

**Corrections used**

- 30 K target (cold-target limit of the solution)
- graded surface mesh (first cell 1e-4 mg/cm^2)
- relay start at 0.1 ns (t/t_eq = 6.7 on the solution): chi = 1000 to 0.1 ns, then chi = 1 / IMC
- late time (20 ns) where the patch indicator Pi - 1 falls from 0.027 to 0.015

**Not used, and why**

- calibrated baths: the gold surface is in equilibrium after ~0.1 ns (T_rad/T_m = 1.003 at 2 ns), so the paper bath already delivers the solution's flux; calibration changes the fronts by < 2%
- analytic start: it imposes the patched profile with its pressure step at m_f; the 2T code relaxes from it and leaves entropy marks down to 0.82 of the solution's

## Fronts against time

![fronts](fronts.png)

## Numbers

Fronts and pressure: run over the solution's. Shocked region (1.5 m_f to 0.97 of the nearer shock): median (range) over cells. IMC: mean of the seeds' profiles. Pressure: the largest in 15 cells beyond the heat front.

| run | t [ns] | heat front | shock | front pressure | ρ shocked | entropy shocked | u shocked |
|---|---|---|---|---|---|---|---|
| before: 2T diffusion, cold, 300 K, paper bath | 2 | 0.995 | 0.986 | 0.973 | 1.018 (0.985–1.038) | 0.968 (0.942–0.974) | 0.9927 |
| before: IMC, cold, 300 K, paper bath (3 seeds) | 2 | 0.990 | 0.971 | 0.972 | 1.041 (0.986–1.127) | 0.936 (0.854–0.972) | 0.9889 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 2 | 0.995 | 0.984 | 1.023 | 1.019 (0.965–1.059) | 0.965 (0.943–0.973) | 0.9916 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 5 | 0.993 | 0.986 | 1.018 | 1.016 (0.973–1.044) | 0.969 (0.952–0.977) | 0.9929 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 10 | 0.992 | 0.987 | 1.015 | 1.014 (0.963–1.055) | 0.972 (0.956–0.980) | 0.9932 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 20 | 0.991 | 0.990 | 1.003 | 1.012 (0.976–1.042) | 0.976 (0.963–0.980) | 0.9938 |
| 2T diffusion, relay at 0.1 ns | 2 | 0.994 | 0.980 | 1.023 | 1.026 (0.965–1.059) | 0.953 (0.941–0.996) | 0.9898 |
| 2T diffusion, relay at 0.1 ns | 5 | 0.992 | 0.983 | 1.013 | 1.025 (0.968–1.058) | 0.958 (0.941–0.971) | 0.9922 |
| 2T diffusion, relay at 0.1 ns | 10 | 0.991 | 0.985 | 1.014 | 1.022 (0.969–1.054) | 0.964 (0.941–0.975) | 0.9932 |
| 2T diffusion, relay at 0.1 ns | 20 | 0.990 | 0.988 | 1.004 | 1.017 (0.975–1.044) | 0.970 (0.950–0.977) | 0.9937 |
| IMC, relay at 0.1 ns (3 seeds) | 2 | 0.993 | 0.975 | 1.053 | 1.028 (0.919–1.152) | 0.943 (0.843–1.072) | 0.9855 |
| IMC, relay at 0.1 ns (3 seeds) | 5 | 0.992 | 0.979 | 1.082 | 1.031 (0.912–1.276) | 0.950 (0.800–1.071) | 0.9900 |
| IMC, relay at 0.1 ns (3 seeds) | 10 | 0.992 | 0.982 | 1.130 | 1.024 (0.942–1.126) | 0.956 (0.878–1.049) | 0.9912 |
| IMC, relay at 0.1 ns (3 seeds) | 20 | 0.993 | 0.986 | 1.106 | 1.021 (0.953–1.144) | 0.965 (0.850–1.040) | 0.9930 |
| 2T diffusion, analytic start at 0.1 ns | 2 | 1.000 | 0.978 | 1.016 | 1.030 (0.967–1.156) | 0.945 (0.821–0.996) | 0.9885 |
| 2T diffusion, analytic start at 0.1 ns | 5 | 0.996 | 0.981 | 1.014 | 1.029 (0.969–1.158) | 0.953 (0.821–0.967) | 0.9914 |
| 2T diffusion, analytic start at 0.1 ns | 10 | 0.994 | 0.984 | 1.011 | 1.026 (0.969–1.065) | 0.958 (0.916–0.972) | 0.9927 |
| 2T diffusion, analytic start at 0.1 ns | 20 | 0.993 | 0.986 | 1.004 | 1.020 (0.975–1.053) | 0.966 (0.929–0.975) | 0.9937 |
| IMC, analytic start at 0.1 ns (3 seeds) | 2 | 0.997 | 0.970 | 1.059 | 1.040 (0.894–1.202) | 0.928 (0.762–1.127) | 0.9834 |
| IMC, analytic start at 0.1 ns (3 seeds) | 5 | 0.994 | 0.975 | 1.078 | 1.041 (0.974–1.186) | 0.934 (0.805–0.990) | 0.9883 |
| IMC, analytic start at 0.1 ns (3 seeds) | 10 | 0.993 | 0.979 | 1.105 | 1.033 (0.900–1.229) | 0.947 (0.798–1.057) | 0.9905 |
| IMC, analytic start at 0.1 ns (3 seeds) | 20 | 0.992 | 0.983 | 1.098 | 1.026 (0.962–1.154) | 0.957 (0.844–1.033) | 0.9928 |


## Reproduce

```
uv run python -m test_misalignment.final_results --queue test1 --jobs 2
uv run python -m test_misalignment.final_figures test1
```
Every run is cached as `results/final/test1/runs/<run>.npz` with `<run>.json` (configuration, command); cached runs are never recomputed. Interactive slider: `slider/index.html`.
