# Test 4: Au, ω = -0.5: final comparison with the semi-analytic solution

![final](final_test4.png)

## Why this test needs what it needs

omega = -1/2: the medium is light near the surface and the piston sweeps little mass, so m_f/m_s = 28% and the patched solution's pressure at the cut is 1.20 p_f. The simulations (diffusion, IMC and the one-temperature limit alike) have their shock 12% behind and the shocked entropy 20% below the patched solution: this is the patch, not the codes. It converges slowly, as m_f/m_s ~ t^-0.42.

**Corrections used**

- 30 K target
- graded surface mesh
- relay start at 0.3 ns (m_f ~ m_s before 0.1 ns)
- late time (50 ns): Pi - 1 falls from 0.20 to 0.047

**Not used, and why**

- calibrated baths: the flux-calibrated bath halves the shock gap but moves the heat front and the front pressure further off; no drive reconciles a structural error
- analytic start: the patched profile carries a 20% pressure step at m_f; its relaxation leaves entropy 0.70 of the solution's

## Fronts against time

![fronts](fronts.png)

## Numbers

Fronts and pressure: run over the solution's. Shocked region (1.5 m_f to 0.97 of the nearer shock): median (range) over cells. IMC: mean of the seeds' profiles. Pressure: the largest in 15 cells beyond the heat front.

| run | t [ns] | heat front | shock | front pressure | ρ shocked | entropy shocked | u shocked |
|---|---|---|---|---|---|---|---|
| before: 2T diffusion, cold, 300 K, paper bath | 2 | 1.060 | 0.875 | 1.102 | 1.138 (1.091–1.186) | 0.782 (0.745–0.803) | 0.9636 |
| before: IMC, cold, 300 K, paper bath (3 seeds) | 2 | 1.053 | 0.868 | 1.100 | 1.147 (1.041–1.282) | 0.771 (0.694–0.850) | 0.9623 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 2 | 1.064 | 0.879 | 1.172 | 1.142 (1.059–1.191) | 0.785 (0.749–0.804) | 0.9652 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 5 | 1.028 | 0.905 | 1.098 | 1.111 (1.038–1.159) | 0.835 (0.790–0.858) | 0.9802 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 10 | 1.014 | 0.921 | 1.069 | 1.096 (1.022–1.146) | 0.858 (0.815–0.886) | 0.9867 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 20 | 1.004 | 0.936 | 1.048 | 1.083 (1.006–1.131) | 0.878 (0.836–0.909) | 0.9913 |
| 2T, $\chi = 1000$ (one-temperature limit), cold | 50 | 0.997 | 0.952 | 1.028 | 1.065 (1.004–1.109) | 0.904 (0.862–0.930) | 0.9938 |
| 2T diffusion, relay at 0.3 ns | 2 | 1.065 | 0.877 | 1.171 | 1.145 (1.066–1.191) | 0.780 (0.744–0.801) | 0.9641 |
| 2T diffusion, relay at 0.3 ns | 5 | 1.027 | 0.902 | 1.097 | 1.114 (1.042–1.164) | 0.831 (0.785–0.855) | 0.9795 |
| 2T diffusion, relay at 0.3 ns | 10 | 1.013 | 0.920 | 1.069 | 1.098 (1.032–1.150) | 0.856 (0.811–0.884) | 0.9865 |
| 2T diffusion, relay at 0.3 ns | 20 | 1.004 | 0.934 | 1.048 | 1.085 (1.010–1.135) | 0.876 (0.833–0.907) | 0.9912 |
| 2T diffusion, relay at 0.3 ns | 50 | 0.997 | 0.951 | 1.027 | 1.066 (1.001–1.110) | 0.902 (0.860–0.929) | 0.9938 |
| IMC, relay at 0.3 ns (3 seeds) | 2 | 1.070 | 0.876 | 1.198 | 1.139 (1.037–1.235) | 0.773 (0.701–0.828) | 0.9597 |
| IMC, relay at 0.3 ns (3 seeds) | 5 | 1.029 | 0.901 | 1.144 | 1.119 (1.014–1.221) | 0.823 (0.751–0.909) | 0.9769 |
| IMC, relay at 0.3 ns (3 seeds) | 10 | 1.013 | 0.917 | 1.151 | 1.101 (0.985–1.254) | 0.850 (0.735–0.958) | 0.9844 |
| IMC, relay at 0.3 ns (3 seeds) | 20 | 1.006 | 0.933 | 1.130 | 1.086 (0.832–1.472) | 0.874 (0.613–1.148) | 0.9892 |
| IMC, relay at 0.3 ns (3 seeds) | 50 | 0.997 | 0.950 | 1.188 | 1.070 (0.913–1.295) | 0.900 (0.735–1.119) | 0.9930 |
| 2T diffusion, analytic start at 0.3 ns | 2 | 1.057 | 0.862 | 1.100 | 1.177 (1.071–1.267) | 0.703 (0.650–0.732) | 0.9321 |
| 2T diffusion, analytic start at 0.3 ns | 5 | 1.033 | 0.879 | 1.070 | 1.150 (1.069–1.234) | 0.773 (0.711–0.805) | 0.9653 |
| 2T diffusion, analytic start at 0.3 ns | 10 | 1.019 | 0.897 | 1.054 | 1.137 (1.049–1.216) | 0.806 (0.746–0.846) | 0.9796 |
| 2T diffusion, analytic start at 0.3 ns | 20 | 1.009 | 0.915 | 1.039 | 1.122 (1.032–1.192) | 0.835 (0.776–0.879) | 0.9885 |
| 2T diffusion, analytic start at 0.3 ns | 50 | 1.000 | 0.937 | 1.025 | 1.093 (1.014–1.158) | 0.872 (0.813–0.911) | 0.9939 |
| IMC, analytic start at 0.3 ns (3 seeds) | 2 | 1.057 | 0.858 | 1.124 | 1.189 (1.080–1.313) | 0.688 (0.618–0.757) | 0.9251 |
| IMC, analytic start at 0.3 ns (3 seeds) | 5 | 1.033 | 0.874 | 1.143 | 1.163 (0.929–1.412) | 0.758 (0.596–0.980) | 0.9634 |
| IMC, analytic start at 0.3 ns (3 seeds) | 10 | 1.019 | 0.893 | 1.123 | 1.137 (0.922–1.459) | 0.799 (0.609–0.998) | 0.9764 |
| IMC, analytic start at 0.3 ns (3 seeds) | 20 | 1.011 | 0.912 | 1.219 | 1.125 (0.873–1.529) | 0.833 (0.598–1.073) | 0.9875 |
| IMC, analytic start at 0.3 ns (3 seeds) | 50 | 1.001 | 0.935 | 1.207 | 1.097 (0.956–1.339) | 0.868 (0.696–1.019) | 0.9909 |


## Reproduce

```
uv run python -m test_misalignment.final_results --queue test4 --jobs 2
uv run python -m test_misalignment.final_figures test4
```
Every run is cached as `results/final/test4/runs/<run>.npz` with `<run>.json` (configuration, command); cached runs are never recomputed. Interactive slider: `slider/index.html`.
