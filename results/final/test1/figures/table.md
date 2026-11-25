# Test 1: Au, ω = 0, T_s = 1 HeV: final runs against the semi-analytic solution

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
