# 07 — Final results: every test with every correction (20 Nov 2026)

The final comparison for the paper. Each test is run with the protocol that the investigation (docs 01–06) arrived at, against the "before" runs of Phase C, and every run is cached and reproducible.

**Where things are**

| what | where |
|---|---|
| run driver (specs, run names, cache, queue) | `src/test_misalignment/final_results.py` |
| per-test figures, tables, sliders, READMEs | `src/test_misalignment/final_figures.py` → `results/final/<test>/figures/` |
| paper figures (ratio panels, coupling, memory, patch, structure) | `src/test_misalignment/paper_figures.py` → `results/final/paper/` |
| relay start (save a state, restart from it) | `src/rad_hydro_sim/simulation/iterator.py` (`initial_condition="from_state"`, `save_state_at`); test `tests/test_relay_start.py` |
| cached runs | `results/final/<test>/runs/<run>.npz` + `<run>.json` (config, command, wall time, steps, energy error) |
| convergence | `results/final/convergence.md` |
| interactive sliders | `results/final/<test>/figures/slider/index.html` (and one claude.ai artifact per test) |

## The protocol

1. **30 K target** (cold-target limit of the solution; 300 K costs 8% entropy in gold) — cause E.
2. **Graded surface mesh**: first cell 10⁻⁴ mg/cm², 3% growth through the ablated layer, 0.3% in the shocked region — causes D, F.
3. **Relay start** (new). Run cold from t = 0 with χ = 1000 (the one-temperature limit the solution assumes) to t₀, save the full state, and continue from it with χ = 1 (diffusion) or IMC. t₀ is where the solution's own coupling reaches t/t_eq ≈ 7: 0.1 ns (Tests 1, 3), 0.2 ns (Test 2), 0.3 ns (Test 4), 1.5 ns (Cu), 2 ns (Al). It replaces the analytic (seeded) start, which imposes the patched profile and leaves entropy marks (0.82 in Test 1, 0.70 in Test 4). The relayed diffusion run stays within ~1% of the χ = 1000 run everywhere.
4. **Late times** (20 ns for Tests 1–2, 50 ns for Tests 4–6) where the patch indicator Π − 1 is smaller.
5. **Flux-calibrated bath** only as the alternative for Cu and Al at 2 ns from a cold start; the T-calibrated bath overdrives (shown in the sliders, not in the paper).

Run names: `<start>_<physics>[_<bath>][_h2][_L<ns>]` with start cold | seeded | relay, physics 2T | chiN | imcK (seed K), bath tcal | fcal, h2 = halved cells, L = long run. `python -m test_misalignment.final_results --list` shows them; `--status` shows what is cached.

## Results (ratios to the solution; shocked region = 1.5 m_f … 0.97 m_s, median)

| test | t | before (2T) shock / entropy | χ=1000 | relay 2T | relay IMC (3 seeds) | Π⁻¹ |
|---|---|---|---|---|---|---|
| 1 | 2 ns | 0.986 / 0.968 | 0.984 / 0.965 | 0.980 / 0.953 | 0.975 / 0.943 | 0.974 |
| 1 | 20 ns | | 0.990 / 0.976 | 0.988 / 0.970 | 0.986 / 0.965 | 0.985 |
| 2 | 2 ns | 0.999 / 0.996 | 0.995 / 0.995 | 0.990 / 0.983 | 0.985 / 0.971 | 0.994 |
| 3 | 2 ns | 1.000 / 1.077 | 0.999 / 1.006 | 0.996 / 1.004 | 0.993 / 1.005 | 1.000 |
| 4 | 2 ns | 0.875 / 0.782 | 0.879 / 0.785 | 0.877 / 0.780 | 0.876 / 0.773 | 0.833 |
| 4 | 50 ns | | 0.952 / 0.904 | 0.951 / 0.902 | 0.950 / 0.900 | 0.955 |
| 5 | 2 ns | 0.946 / 0.877 | 0.985 / 0.964 | 0.984 / 0.964 | 0.984 / 0.965 | 0.971 |
| 5 | 50 ns | | 0.990 / 0.977 | 0.986 / 0.967 | 0.981 / 0.956 | 0.987 |
| 6 | 2 ns | 0.916 / 0.825 | 0.971 / 0.931 | 0.971 / 0.930 | (= χ1000 at relay) | 0.944 |
| 6 | 50 ns | | 0.980 / 0.954 | 0.975 / 0.937 | 0.970 / 0.924 | 0.972 |

(IMC: mean of three seeds, except Test 3: one relay seed; its three analytic-start seeds give 0.994 / 1.001. The per-test `table.md` files are regenerated from the caches and are authoritative.)

**Reading it.**
- Gold (1–4): the relay is almost free (equilibrium by ~10 ps); what remains is the patch, ≈ 1 − Π⁻¹, plus ~1% from matter shocked before t/t_eq ≈ 7. Test 2 (Π − 1 = 0.006) is the percent-level benchmark; Test 3 (Π − 1 < 10⁻³) sits on the solution once the start is right.
- Test 4: every run — before, χ = 1000, relay, IMC — is within 1.5% of every other and 12% behind the solution at 2 ns. The error is the solution's patch, not the codes; it decays slowly (5% at 50 ns).
- Cu, Al: equilibrium only at 1.3–2 ns. Relay (or flux-calibrated bath at 2 ns) recovers the fronts; the remaining entropy deficit follows Π. At 50 ns the relayed runs keep ~1–2% more entropy deficit than χ = 1000 (finite coupling just after t₀), and IMC's heat front is 0.5–1% behind diffusion's: the ablated layer is only a few optical depths thick, the one real transport effect in the study.

Per-test pages with figures, "uses / not used / why" and the full tables: `results/final/test{1..6}/figures/README.md`.

## Reproduce

```
cd src
uv run python -m test_misalignment.final_results --queue test1 test2 test4 test5 test6 --jobs 2   # missing runs only
uv run python -m test_misalignment.final_results --run test3 relay_imc1                       # one run
uv run python -m test_misalignment.final_figures test1 test2 test3 test4 test5 test6            # tables, figures, sliders, READMEs
uv run python -m test_misalignment.final_figures test1 test2 test4 test5 test6 --only convergence
uv run python -m test_misalignment.paper_figures coupling memory patch structure test1 test2 test3 test4 test5 test6
```

## Open item: the long χ = 1000 runs (21 Nov)

`cold_chi1000_L500/L1000` (to 0.5–1 µs, Tests 1, 4, 5, 6) were run for the patch-collapse figure. Two findings, not yet resolved, so the paper's `patch` figure uses only the standard runs (to 20–50 ns):
- **Test 1**: at late times the entropy deficit levels off at ≈ 2% while 1 − 1/Π falls below 1%. Either a residual early-time memory or the coarser shocked-region cells of the long runs.
- **Test 4**: at equal Π the long run gives a larger deficit than the standard run, i.e. the long runs are not mesh-converged.
Figure with the long runs: `results/final/paper/patch_with_long_runs.png` (`PATCH_LONG=1 python -m test_misalignment.paper_figures patch`). Next step: rerun the long runs with the standard 0.3%-growth mesh (and h/2) before using them.
