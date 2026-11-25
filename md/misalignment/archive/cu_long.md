# Cu (Test 5) to 50 ns: seeded at 1.5 ns

2026-11-20. The Cu twin of [al_long.md](al_long.md): same code (`al_long.py`, `al_long_figures.py` with `LONG_MAT=cu`), same setup (30 K target, paper bath, cold start and the solver's profile seeded at t₀, 2T χ = 1, 2T χ = 1000, IMC seeds 1–3 with 5000 + 5000 packets per step). Results: `results/misalignment/cu_long/{runs,figures}`; slider page `figures/slider/` (claude.ai artifact "Cu ablation to 50 ns").

## 1. The seed time

The criterion (test3_transparency.md § 4.6, al_long.md § 1) is the coupling t/t_eq on the solver's own profile, not its optical depth: gold's working seed at 0.1 ns has t/t_eq = 6.7 (surface 3.5) but an optical depth of the hot plasma of only ~2.6.

| t | 0.1 ns | 0.5 | 1 | **1.5** | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|---|---|---|
| t/t_eq, median | 0.94 | 3.3 | 5.7 | **≈ 7.9** | 9.9 | 20 | 35 | 60 | 124 |
| t/t_eq, surface | 0.48 | 1.7 | 3.0 | **≈ 4.1** | 5.1 | 10.5 | 18 | 31 | 64 |
| optical depth, T > T_s/2 | 0.92 | 1.7 | 2.3 | ≈ 2.7 | 3.0 | 4.3 | 5.7 | 7.4 | 10.6 |
| m_f / m_s | 17% | 12% | 10% | ≈ 9% | 8% | 7% | 5.5% | 4.6% | 3.7% |

Cu meets gold's condition from ~1.3 ns; seeded at 1.5 ns (m_f = 1.55 mg/cm², 78 cells across it). Domain 320 mg/cm² (1.15 × the solver's shock at 50 ns), 2745 cells (seeded) and 2833 (cold). Diffusion 2–3 min per run, IMC 18–25 min; energy conserved to 3×10⁻¹² (diffusion), 9×10⁻¹² (IMC).

## 2. Results at 50 ns

![fronts](../../../results/misalignment/cu_long/figures/fronts.png)

![profiles](../../../results/misalignment/cu_long/figures/profiles.png)

Over the solver's (full table: `figures/table.md`):

| start | run | heat front | shock | entropy of shocked matter, median |
|---|---|---|---|---|
| cold | 2T, χ = 1 | 0.990 | 0.980 | 0.950 |
| cold | 2T, χ = 1000 | 0.994 | 0.990 | 0.977 |
| cold | IMC | 0.983 | 0.973 | 0.932 |
| seeded at 1.5 ns | 2T, χ = 1 | 0.994 | 0.986 | 0.967 |
| seeded at 1.5 ns | 2T, χ = 1000 | 0.998 | 0.990 | 0.977 |
| seeded at 1.5 ns | IMC | 0.988 | 0.981 | 0.955 |

- **The seed works as in Al.** Seeded, the 2T run with Cu's coupling is within 0.4 points of χ = 1000 on both fronts (cold start: 0.4 and 1.0 points), and IMC gains 0.5 (heat) and 0.8 (shock) points and 2.3 points of entropy over its cold start.
- **The residual is half of Al's.** χ = 1000, from either start: shock 1.0% behind, entropy of the later-shocked matter −2.3% (Al: 2.0% and 5%). It scales with the solver's patching error, m_f/m_s = 9% at the seed against 16% in Al, and is again independent of the coupling.
- **IMC is about one point behind diffusion** on the shock and half a point on the heat front, with entropy 1–2 points lower, as in Al and gold.
- **The seam mark** (matter shocked just after 1.5 ns, ~35–40 mg/cm² at 50 ns) is ~0.88–0.90 in entropy, shallower than Al's 0.83–0.85.

## 3. Answer

For Cu, seeding the solver's profile at **t₀ ≈ 1.5 ns** (t/t_eq ≈ 8 on the solver's profile, surface ≈ 4) removes the start-up non-equilibrium; what remains against the solver is ~1% in the shock and ~2% in the entropy, the solver's own patching error. IMC from that start is within 1.2% (heat) and 1.9% (shock) of the solver at 50 ns.

## 4. Reproduce

```
export LONG_MAT=cu
uv run python -m rad_hydro_sim.verification.al_long --run cold_2T seeded_2T cold_chi1000 seeded_chi1000 cold_imc1 cold_imc2 cold_imc3 seeded_imc1 seeded_imc2 seeded_imc3
uv run python -m rad_hydro_sim.verification.al_long_figures
```
