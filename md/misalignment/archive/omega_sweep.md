# Gold ω sweep: heat front and shock against time

Gold, 1 HeV, τ = 0 (Test 4's material and drive) with the density ρ₀x^(−ω) for ω = −0.8 … +0.8 in steps of 0.2 (simulated up to +0.6; +0.8 has the solver only, §2). For each ω: the heat front (x_f, m_f) and the shock (x_s, m_s) against time, from diffusion with the paper bath, diffusion with the flux-calibrated bath, IMC (mean of seeds 1–3) with both baths (ω ≤ +0.6), and the semi-analytic `AblationSolver` (the same for both baths). Background on the baths: `../bath_calibration.md`.

| file | content |
|---|---|
| `results/misalignment/02_omega_sweep/figures/fronts_omega<ω>.png` | one per ω (`m0.8` = −0.8, `p0.2` = +0.2): x_f, m_f, x_s, m_s against t, with each simulation's deviation from the solver at 2 ns |
| `results/misalignment/02_omega_sweep/figures/fronts_vs_omega.png` | the deviations at 2 ns against ω, one panel per quantity |
| `results/misalignment/02_omega_sweep/figures/mesh_convergence.png` | the same on the default and on a finer mesh (§ Mesh convergence) |
| `results/misalignment/02_omega_sweep/figures/profiles/<bath>/omega<ω>.png` | ρ, p, u, T against mass at 1, 1.5 and 2 ns, full domain, linear axes: diffusion and IMC (mean of seeds 1–3) under that bath (`paper_bath/`, `calibrated_flux_bath/`) against the solver, as the per-bath figures of `results/phase_c/figures/`. On the graded meshes (ω ≥ +0.4) the ablated layer is a sliver of the domain; the velocity inset shows it |

## Deviation from the solver at 2 ns

Simulation vs. `AblationSolver`, in %; + means the simulation is ahead.

| ω | run | x_f | m_f | x_s | m_s |
|---|---|---|---|---|---|
| −0.8 | diffusion, paper | −6.7 | +17.6 | −9.0 | −15.8 |
| | IMC, paper | −7.2 | +17.1 | −9.5 | −16.6 |
| | diffusion, flux-calibrated | −0.2 | +34.1 | −2.7 | −5.0 |
| | IMC, flux-calibrated | −0.7 | +33.3 | −3.1 | −5.8 |
| −0.6 | diffusion, paper | −7.2 | +9.6 | −9.4 | −14.9 |
| | IMC, paper | −7.8 | +8.9 | −10.0 | −15.7 |
| | diffusion, flux-calibrated | −1.9 | +21.2 | −4.0 | −6.6 |
| | IMC, flux-calibrated | −2.4 | +20.3 | −4.6 | −7.4 |
| −0.4 | diffusion, paper | −5.4 | +3.8 | −6.8 | −9.7 |
| | IMC, paper | −6.1 | +3.3 | −7.5 | −10.6 |
| | diffusion, flux-calibrated | −2.4 | +8.9 | −3.6 | −5.2 |
| | IMC, flux-calibrated | −3.1 | +8.5 | −4.3 | −6.2 |
| −0.2 | diffusion, paper | −3.1 | +1.0 | −3.3 | −4.2 |
| | IMC, paper | −4.0 | +0.9 | −4.5 | −5.7 |
| | diffusion, flux-calibrated | −1.8 | +3.1 | −1.7 | −2.3 |
| | IMC, flux-calibrated | −2.7 | +2.9 | −2.9 | −3.7 |
| 0 | diffusion, paper | −2.4 | −0.1 | −0.7 | −0.8 |
| | IMC, paper | −3.6 | −0.3 | −2.4 | −2.5 |
| | diffusion, flux-calibrated | −1.7 | +0.7 | +0.2 | 0.0 |
| | IMC, flux-calibrated | −2.8 | +0.6 | −1.5 | −1.7 |
| +0.2 | diffusion, paper | −4.7 | −0.5 | +0.7 | +0.5 |
| | IMC, paper | −6.0 | −0.6 | −1.4 | −1.2 |
| | diffusion, flux-calibrated | −4.6 | −0.2 | +1.2 | +0.9 |
| | IMC, flux-calibrated | −6.0 | −0.3 | −0.9 | −0.8 |
| +0.4 | diffusion, paper | −8.9 | −1.3 | −0.8 | −3.3 |
| | IMC, paper | −10.8 | −2.1 | −2.0 | −3.6 |
| | diffusion, flux-calibrated | −8.7 | −1.2 | −0.5 | −3.2 |
| | IMC, flux-calibrated | −10.5 | −2.0 | −1.7 | −3.5 |
| +0.6 | diffusion, paper | not resolved | 0.0 | +6.3 | −0.1 |
| | IMC, paper | not resolved | +0.8 | +2.5 | −1.8 |
| | diffusion, flux-calibrated | not resolved | +0.2 | +6.7 | −0.1 |
| | IMC, flux-calibrated | not resolved | +1.1 | +3.3 | −1.3 |

What it shows:
- **The shock follows the trend of `../../misalignment/02_patching.md`.** It agrees within ~1% for ω = 0 and +0.2 and falls behind steadily as ω decreases, to −15 … −16% in mass at ω ≤ −0.6, where the ablated mass is a large fraction of the shocked mass.
- **The flux-calibrated bath roughly halves or thirds the shock deficit for ω < 0** (−16 → −5% at ω = −0.8). It does so by driving more energy in, so the heat front's *mass* m_f runs further ahead (+17 → +34%); its *position* x_f then lands on the solver's. For ω ≥ 0 the two baths agree within ~1%.
- **IMC follows diffusion** within 0.1–2.1 percentage points on every quantity, under both baths; its shock is consistently slightly behind diffusion's, by 0.3–1.7 points in mass.
- **x_f for ω > 0 is limited by the cell at the front**, while m_f agrees within ~1%. The front's position is interpolated between cell centres, and the heated cell holding it is 0.1–0.5 µm wide, against x_f = 3.3 µm (+0.2), 1.0 µm (+0.4) and 0.19 µm (+0.6). Taking the position from the dense side of the front instead (the first cold cell, stepped back to m_f) gives −2.1% at +0.2 and −7.9% at +0.4, so part of the x_f deficit there is real and part is this interpolation; for ω ≤ 0 the two definitions agree within 0.7 points. At +0.6 the heated cell (0.53 µm) is wider than x_f itself, so x_f is not resolved and is left out of the summary.
- **ω = +0.6** (graded mesh, 1.14 million steps): the heat front's mass and the shock's mass agree with the solver to 0.1%; the shock position is +6.3% ahead, which fits the low density behind the ablation front that Test 3 shows on the same mesh (`../phase_c_tests3to6_results.md`). IMC's shock position is much closer to the solver (+2.6%), as in Test 3, where IMC's density behind the front is higher than diffusion's and nearer the solver's: the likely cause is gray diffusion without a flux limiter preheating the cold dense matter ahead of the front.
  > **2026-11-07:** for Test 3 that cause is corrected in `../../misalignment/03_startup.md` § 2: the low density is the overdriven shock of the first picoseconds, while the ablated layer is thinner than a surface cell, kept in the matter's entropy. It is not a preheat ahead of the front. The two codes differ in how their radiation solvers heat those unresolved cells. ω = +0.6 on the same mesh is likely the same; not checked.

## What was run, and what was skipped

| ω | mesh | paper bath | flux calibration | IMC |
|---|---|---|---|---|
| −0.8 … −0.2 | 400 cells, uniform in mass | diffusion, 39–49 s | 7 runs (flux matched to 0.2–1.0%), then diffusion, 19–35 s | 3 seeds (1–3) per bath, 1–2 min each |
| 0 | 657, uniform in mass | 76 s | converged after 4 runs; then diffusion, 32 s | 3 seeds (1–3) per bath, ~1.7 min each (seeds 2, 3) |
| +0.2 | 1510, uniform in mass | 186 s | converged after 3 runs; then diffusion, 100 s | 3 seeds (1–3) per bath, 4.3 min each (seeds 2, 3; seed 1 7–10 min on a laptop) |
| +0.4 | 347, graded (Test 3's) | 555 s | converged after 3 runs (0.16%); then diffusion | 3 seeds (1–3) per bath, 27–28 min each (seeds 2, 3; seed 1 ~50 min on a laptop) |
| +0.6 | 347, graded | ~1 h of compute, 1.14 million steps, with the first step at 10⁻¹² t_end (below) | converged after 3 runs (0.17%); then diffusion, 11 min | 3 seeds (1–3) per bath, 94–98 min each (seeds 2, 3; seed 1 2–2.4 h on a laptop) |
| +0.8 | — | **not simulated** (below); the solver exists | — | — |

The uniform-mass meshes put ≥ 40 cells across the ablated layer at 2 ns (cells = 40 × 1.15 m_s/m_f, 400 to 2000). From ω = +0.4 the shocked mass is ≥ 100× the ablated one, so the graded mesh of Test 3 is used. Its shocked region has coarse cells, which costs a few % in the shock (Test 3: −2% on this mesh).

### Mesh convergence

`results/misalignment/02_omega_sweep/figures/mesh_convergence.png`: every ω again on a finer mesh (`--fine`), both baths: 2.5× the cells of the uniform-mass mesh for ω ≤ +0.2 (1000 to 3775 cells), and Test 3's fine-mesh cap of 0.3 mg/cm² per cell on the graded mesh for ω ≥ +0.4. The flux tables are the default mesh's.
- **ω ≤ −0.4:** every front moves by ≤ 0.5 points: the trend with ω is converged.
- **ω = −0.2 … +0.2:** up to 1.3 points on the shock (ω = 0: m_s −0.8 → −2.0%; +0.2: +0.5 → −0.8%), so at small |ω| the remaining differences of 1–2% are of the order of the mesh error.
- **What sets the mesh error on the uniform-mass meshes is the number of cells across the ablated layer**, not the cells at the shock: the shift in m_s with refinement is 0.3, 0.1, 0.1, 0.7, 1.2 and 1.3 points for 197, 130, 81, 47, 39 and 39 layer cells (ω = −0.8 … +0.2). The layer is the drive: refining it moves m_f by up to 0.7 points and the shock follows. The default rule of 40 cells per layer is therefore marginal (~1% on the shock); ≥ 80 cells keeps it ≤ 0.3%.
- **ω = +0.4:** the cap moves the shock mass from −3.3% to −0.7% while x_s, m_f and the 127 layer cells do not change: here the error was the coarse shocked region, whose 1–12 mg/cm² cells quantize the shock's mass coordinate (−3.3% of 144 mg/cm² is ~5 mg/cm², about half a cell). In dense shocked matter a large mass offset is a tiny position offset, so x_s was right all along; x_f stays at −8.7%.
- **ω = +0.6:** m_s −0.1 → +1.8%, x_s +6.3 → +5.6%; x_f stays unresolved, since the cap does not refine the heated cell at the front.

### ω = +0.6 and +0.8

- **The first time step at ω = +0.6.** The first two rad-hydro steps are fixed at 10⁻¹⁰ t_end and not limited by the CFL, because the drive is singular as t → 0. At ω = +0.6 the surface cell is 1.2×10⁻¹⁵ cm thick at ρ = 4×10¹⁰ g/cm³. The first step heats it ~2000×, its sound speed then gives c_s dt/dx ≈ 6, and the compatible energy update, a fixed point contracting like (c_s dt/dx)², diverges at t = 0. A smaller CFL or step cap does not help; `SimulationConfig.dt_first_frac = 1e-12` does (default 1e-10, unchanged elsewhere).
- **The solver at ω ≥ 0.75.** Menahem's `PistonShock` starts `fsolve` from a fixed guess where the shock-root function is flat at −1, and fails although the root exists (ω = 0.8: ξ_s = 4.137, piston pressure matched). The sweep uses `omega_sweep.BracketedPistonShock`, which finds it with `brentq` over a scanned bracket and gives the same root as `fsolve` to 10⁻⁶ for ω ≤ 0.7.
- **Why ω = +0.8 is not simulated.** With x(m) = (0.2 m/ρ₀)⁵ the whole ablated layer, 1.46 mg/cm², lies within 10⁻²⁴ cm of the surface, so any mesh that resolves the heat front has densities above 10²⁰ g/cm³. With first steps of 10⁻¹², 10⁻¹⁴ and 10⁻¹⁶ t_end the run fails at once: the energy update, then a collapsing cell, then non-finite opacities. Running it would need a regularized density near the surface, which is no longer the problem the solver solves.

## Reproduce

```
uv run python -m rad_hydro_sim.verification.omega_sweep --run=-0.8 --imc       # likewise -0.6 ... 0.0
uv run python -m rad_hydro_sim.verification.omega_sweep --run=0.2
uv run python -m rad_hydro_sim.verification.omega_sweep --run=0.4
uv run python -m rad_hydro_sim.verification.omega_sweep --run=0.6 --no-flux
uv run python -m rad_hydro_sim.verification.omega_sweep --run=-0.8 --no-paper --imc-flux   # IMC with the flux bath
uv run python -m rad_hydro_sim.verification.omega_sweep --run=-0.8 --fine                    # the finer mesh, both baths
uv run python -m rad_hydro_sim.verification.omega_sweep --figures                                   # all figures
uv run python -m rad_hydro_sim.verification.omega_sweep --profiles                                  # only profiles/
```

Runs are cached in `results/omega_sweep{,_calibrated_flux}/`, the flux tables in `src/rad_hydro_sim/data/bath_correction/SWEEP_*_flux.txt`. The solver for each ω reuses Test 4's heat solver, which does not depend on ω, and builds only its own `PistonShock`, in about a second. At ω = −0.5 it reproduces Test 4's solver exactly.


## Addendum 2026-11-06: IMC with 3 seeds

IMC in the tables and figures above is now the mean of seeds 1–3; before, it was seed 1 alone. Seeds 2 and 3 were run in a cloud session (4 cores, one process per run) for every ω and both baths, 32 runs, all completed; the diffusion runs and seed 1 were reused from the cache unchanged, and the diffusion rows are identical to before. Run times: about 1 min for ω = −0.8 … −0.2, 1.7 min at ω = 0, 4.3 min at +0.2, 27–28 min at +0.4 and 94–98 min at +0.6.

The largest change of any IMC deviation against the seed-1 values is 0.1 percentage points, as printed to one decimal (for example m_f at ω = −0.8, paper bath: +17.0 → +17.1%). The IMC seed-to-seed scatter is therefore small next to the differences between IMC and diffusion (0.1–2.1 points), and no conclusion changed: IMC follows diffusion, its shock sits slightly behind diffusion's, and the trends with ω and the effect of the flux-calibrated bath are as stated above.

## Addendum 2026-11-07: the figures on the fine mesh

Every figure in this folder now shows the fine mesh of § Mesh convergence: 2.5× the cells for ω ≤ +0.2 (1000–3775 cells, uniform in mass) and the graded mesh with cells ≤ 0.3 mg/cm² for ω ≥ +0.4 (744 and 2710 cells). That covers `results/misalignment/02_omega_sweep/figures/fronts_omega<ω>.png`, `results/misalignment/02_omega_sweep/figures/fronts_vs_omega.png` and `results/misalignment/02_omega_sweep/figures/profiles/`, for diffusion and for IMC (the mean of seeds 1–3) under both baths. The fine-mesh IMC runs (48) and the flux-bath diffusion run at ω = +0.6, which was missing, ran in cloud sessions (4 cores, one process per run). Run times per IMC run: 3–4 min for ω ≤ −0.2, 5 min at 0, 13 min at +0.2, 28 min at +0.4 and 1.7 h at +0.6. All runs completed, with energy errors ≤ 1.2×10⁻⁹.

The table under § Deviation from the solver at 2 ns is the default mesh. On the fine mesh, with the change from the default mesh in percentage points in parentheses:

| ω | run | x_f | m_f | x_s | m_s |
|---|---|---|---|---|---|
| −0.8 | diffusion, paper | −6.6 (+0.1) | +17.7 (+0.1) | −8.8 (+0.2) | −15.5 (+0.3) |
|  | IMC, paper | −7.3 (−0.1) | +16.6 (−0.4) | −9.6 (−0.1) | −16.7 (−0.1) |
|  | diffusion, flux-calibrated | −0.0 (+0.2) | +34.4 (+0.3) | −2.5 (+0.2) | −4.5 (+0.5) |
|  | IMC, flux-calibrated | −0.9 (−0.2) | +32.9 (−0.5) | −3.4 (−0.2) | −6.1 (−0.2) |
| −0.6 | diffusion, paper | −7.3 (−0.1) | +9.5 (−0.1) | −9.5 (−0.1) | −14.8 (+0.1) |
|  | IMC, paper | −7.8 (+0.0) | +8.7 (−0.3) | −10.0 (+0.0) | −15.6 (+0.1) |
|  | diffusion, flux-calibrated | −1.9 (+0.0) | +21.2 (+0.0) | −4.1 (−0.1) | −6.5 (+0.1) |
|  | IMC, flux-calibrated | −2.5 (−0.1) | +20.2 (−0.2) | −4.6 (+0.0) | −7.3 (+0.1) |
| −0.4 | diffusion, paper | −5.5 (−0.1) | +3.5 (−0.3) | −7.0 (−0.2) | −9.8 (−0.1) |
|  | IMC, paper | −6.1 (−0.1) | +2.8 (−0.5) | −7.6 (+0.0) | −10.5 (+0.1) |
|  | diffusion, flux-calibrated | −2.6 (−0.2) | +8.7 (−0.2) | −3.8 (−0.2) | −5.3 (−0.1) |
|  | IMC, flux-calibrated | −3.1 (+0.0) | +7.9 (−0.5) | −4.3 (+0.0) | −6.1 (+0.1) |
| −0.2 | diffusion, paper | −3.4 (−0.3) | +0.6 (−0.4) | −4.0 (−0.7) | −4.9 (−0.7) |
|  | IMC, paper | −4.1 (+0.0) | −0.1 (−1.0) | −4.9 (−0.4) | −5.9 (−0.2) |
|  | diffusion, flux-calibrated | −2.0 (−0.2) | +2.6 (−0.5) | −2.4 (−0.7) | −3.0 (−0.7) |
|  | IMC, flux-calibrated | −2.8 (−0.1) | +1.9 (−1.0) | −3.3 (−0.4) | −4.0 (−0.3) |
| 0 | diffusion, paper | −2.3 (+0.1) | −0.7 (−0.6) | −1.9 (−1.2) | −2.0 (−1.2) |
|  | IMC, paper | −3.2 (+0.3) | −1.5 (−1.3) | −3.1 (−0.7) | −3.2 (−0.7) |
|  | diffusion, flux-calibrated | −1.8 (−0.1) | −0.0 (−0.7) | −1.1 (−1.3) | −1.2 (−1.2) |
|  | IMC, flux-calibrated | −2.7 (+0.1) | −0.8 (−1.4) | −2.3 (−0.7) | −2.4 (−0.7) |
| +0.2 | diffusion, paper | −3.2 (+1.5) | −1.2 (−0.7) | −1.0 (−1.7) | −0.8 (−1.3) |
|  | IMC, paper | −4.4 (+1.6) | −1.9 (−1.3) | −2.4 (−1.0) | −2.0 (−0.8) |
|  | diffusion, flux-calibrated | −2.9 (+1.7) | −0.9 (−0.7) | −0.5 (−1.7) | −0.4 (−1.3) |
|  | IMC, flux-calibrated | −3.8 (+2.1) | −1.6 (−1.3) | −1.9 (−1.0) | −1.6 (−0.8) |
| +0.4 | diffusion, paper | −8.7 (+0.2) | −1.3 (+0.0) | −0.9 (−0.1) | −0.7 (+2.6) |
|  | IMC, paper | −10.6 (+0.3) | −2.2 (+0.0) | −2.5 (−0.5) | −1.7 (+1.9) |
|  | diffusion, flux-calibrated | −8.5 (+0.2) | −1.2 (+0.0) | −0.5 (+0.0) | −0.5 (+2.7) |
|  | IMC, flux-calibrated | −10.3 (+0.1) | −1.9 (+0.0) | −2.1 (−0.4) | −1.4 (+2.1) |
| +0.6 | diffusion, paper | not resolved | −0.0 (+0.0) | +5.6 (−0.7) | +1.8 (+1.9) |
|  | IMC, paper | not resolved | +0.9 (+0.1) | +2.3 (−0.3) | +0.5 (+2.2) |
|  | diffusion, flux-calibrated | not resolved | +0.2 (+0.0) | +6.1 (−0.6) | +2.1 (+2.2) |
|  | IMC, flux-calibrated | not resolved | +1.2 (+0.0) | +2.8 (−0.6) | +0.8 (+2.1) |

- **For ω ≤ 0 every entry moves ≤ 1.4 points.**
- **ω = +0.2:** x_f moves 1.6–2.1 points towards the solver, and x_s moves 1.7 points.
- **ω = +0.4 and +0.6:** the shock mass moves 1.9–2.7 points (largest: +0.4, flux bath, −3.2 → −0.5%). This is the shocked-region quantization described in § Mesh convergence; the other fronts move ≤ 0.7 points.
- **x_f at +0.6 is still not resolved.** The fine mesh does not refine the heated cell at the front either.
- **IMC follows diffusion on the fine mesh as on the default one:** within 1.9 points for ω ≤ +0.4 (x_f at +0.4), and 3.3 points on x_s at +0.6.
- **`results/misalignment/02_omega_sweep/figures/mesh_convergence.png` now has IMC as well**, default against fine mesh, and IMC moves with the mesh as diffusion does.
- **No conclusion changes.** The trends with ω, the effect of the flux-calibrated bath and the agreement of IMC with diffusion are as stated above, now on the mesh of the figures.
