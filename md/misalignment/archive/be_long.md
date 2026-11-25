# Be to 1 μs: seeded at 100 ns (diffusion; IMC not feasible)

2026-11-20. The Be twin of `al_long` / `cu_long` (`src/test_misalignment/al_long.py`, `al_long_figures.py` with `LONG_MAT=be`). Be is the preset of `light_analytic_start.py` (Shussman's `Be.m`, ρ₀ = 1.85 g/cm³, T_s = 1 HeV, τ = 0). Results: `results/misalignment/be_long/{runs,figures}`; slider page `figures/slider/` (claude.ai artifact "Be ablation to 1 μs").

## 1. The seed time

t/t_eq on the solver's own profile, median (surface):

| t | 2 ns | 10 | 50 | **100** | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|
| t/t_eq | 0.46 (0.37) | 1.4 (1.15) | 4.4 (3.6) | **7.3 (5.8)** | 11.8 (9.5) | 22.6 (18) | 37 (30) |
| m_f / m_s | 21% | 15% | 11% | 9.7% | 8.5% | 7.1% | 6.2% |

Be meets gold's condition (median ≥ 6.7, surface ≥ 3.5) only at ~100 ns: its coupling grows as t^0.71. Seeded at 100 ns, run to 1 μs (t/t_eq ≈ 37; shock at 2.8 g/cm²). Domain 3.25 g/cm²; cells 0.2 mg/cm² across the ablated layer (42 mg/cm² at the seed, 174 at 1 μs), 0.3% growth to 2 mg/cm² beyond; time step capped at 10 ps. 30 K target, paper bath.

## 2. Results at 1 μs (diffusion)

![fronts](../../../results/misalignment/be_long/figures/fronts.png)

![profiles](../../../results/misalignment/be_long/figures/profiles.png)

| start | run | heat front | shock | entropy of shocked matter, median |
|---|---|---|---|---|
| cold | 2T, χ = 1 | 0.962 | 0.964 | 0.920 |
| cold | 2T, χ = 1000 | 0.971 | 0.978 | 0.949 |
| seeded at 100 ns | 2T, χ = 1 | 0.976 | 0.979 | 0.946 |
| seeded at 100 ns | 2T, χ = 1000 | 0.983 | 0.984 | 0.959 |

- **The seed helps, as in Al and Cu**: χ = 1 seeded gains 1.4 (heat) and 1.5 (shock) points over the cold start.
- **The residual is larger than Cu's (~1.7% on both fronts at χ = 1000) and not numerical**: twice the cells, or a 5× smaller time step, change the fronts by ≤ 0.05% (`seeded_chi1000_refine2`, `seeded_chi1000_dt2ps`).
- **The heat front's lag grows in time** (0.8% at 200 ns, 1.7% at 1 μs) while m_f/m_s falls: not the pure patching error. Not explained.
- **The outermost plasma does not stay in equilibrium.** t_eq ∝ ρ^−(λ+μ) diverges as the surface rarefaction thins toward vacuum, and Be has the largest λ + μ (0.74; Au 0.34, Al 0.37, Cu 0.43). In the seeded χ = 1 run the first ~20 cells (~4 mg/cm²) fall to 0.87–0.94 HeV under radiation at 1.0 HeV after the seed; even χ = 1000 from the cold start has 0.93 in the first cell at 1 μs.

## 3. IMC: not feasible with the current code

Both IMC runs (seeded and cold, 2500 + 2500 packets) reached only steps 94 and 283 in 50 min, i.e. weeks for the run. The cause is Be's opacity law in the cold target: σ = ρ^(1+λ)/(g T^α) with α = 4.89 gives 3×10²⁵ cm⁻¹ at 30 K (Al 1×10¹⁸, Au 2×10¹²; at 300 K still 4×10²⁰). IMC's effective scattering in such cells (Fleck factor f → 0) makes every packet that enters the target take an astronomical number of events. A remedy would be a hybrid (DDMC, or a diffusion treatment of optically thick cells), or a temperature floor in the opacity of the cold target. The started runs were stopped; diffusion is the result here.

## 4. Reproduce

```
export LONG_MAT=be
uv run python -m test_misalignment.al_long --run cold_2T seeded_2T cold_chi1000 seeded_chi1000      # ~3 min each
LONG_REFINE=2 uv run python -m test_misalignment.al_long --run seeded_chi1000 --tag _refine2
LONG_DTMAX=2e-12 uv run python -m test_misalignment.al_long --run seeded_chi1000 --tag _dt2ps
uv run python -m test_misalignment.al_long_figures
```
