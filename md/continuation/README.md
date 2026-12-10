# Continuation papers: the code, in order

**Start here.** This folder explains the code behind the continuation papers written by the "Gray model paper and study guide" session (10 Dec 2026). The papers themselves are in `project3_docs/continuation_papers/`.

| paper | text | code | state |
|---|---|---|---|
| I: generalized patching (the O(ε) correction) | `paper1_generalized_patching/paper1.tex` | `src/continuation/paper1/` (organized, this doc) | written; code organized and verified |
| II: gray two-temperature model | being written | `src/continuation/twoT_*.py`, `paper2_figures.py` (the Gray session is still writing them) | in progress: organize when that session ends |
| III: binary EOS | being written | `src/continuation/binary_*.py` (same) | in progress: organize when that session ends |

Paper I's code is mapped item by item in [paper1_code_map.md](paper1_code_map.md).

---

## Paper I in plain words: what the code computes

The first paper's (S–M) solution glues two self-similar pieces:
- a heat wave in the ablated layer (0 < m < m_f), computed as if its front were at rest;
- a piston-driven shock, with the piston at m = 0, cut at m_f.

The glue (the "patch") neglects three things, all of relative size ε = m_f/m_s:
1. the front moves and decelerates, so the ablated plasma feels a body force in the front's frame;
2. the front swallows target mass, and with it momentum;
3. across a swallowing front the pressure jumps by ṁ_f²V₊.

Paper I adds these three effects in three steps, each a piece of code.

1. **Exponents and the critical line** (`theory_extensions/critical_line.py`). ε ∝ t^γ, with γ = a_up − a_u. On the line ω\*(τ) we have γ = 0, ε is constant, and the coupled problem is exactly self-similar.
2. **The exact coupled solution on that line** (`theory_extensions/coupled_critical.py`, the POC-1 solver). It is Menahem's heat ODE with a moving front, plus a self-similar adiabatic slab, plus the jump conditions, solved by a fixed point in the front velocity. This gives Table I and Figs. 3–4.
3. **Off the line, first order in ε.**
   - Ablated region (`theory_extensions/heat_first_order.py`): f = f₀ + g(t) f₁, where f₁ solves Menahem's equations linearized, with exponents shifted by γ and the body force as source. It gives dp̃_f/dg (Table II and Fig. 5).
   - Shocked region (`theory_extensions/target_hydro.py`): no similarity form exists, so the target is integrated exactly by 1-D Lagrangian hydro. It is driven at the moving front m_f(t) by p_f(1 + g dp̃_f/dg / p̃_f) − ṁ_f²V₊, with swept cells removed along with their momentum (Eq. pb). This gives Table III and Fig. 6.
4. **Check against rad-hydro** (`rad_hydro_sim`, through `test_misalignment/final_results.py`): one-temperature runs (χ = 1000), cold start, Marshak bath.

`src/continuation/paper1/model.py` walks through step 3 and the S–M baseline in about 150 lines with docstrings. It imports the theory-extension modules, which are unchanged.

## The files

```
src/continuation/
  paper1/                 <- added 10 Dec evening: the organized layer (start here)
    config.py             every knob: tests and times, model cells and drive, sim refinement, chi, boundary
    model.py              S-M baseline + first-order model, step by step
    sims.py               rad-hydro reruns with a refinement factor; reading run files
    run.py                command line (numbers / constants / model / sim / compare / figure / runs / paper-figures)
    README.md             pointer to this doc
  paper1_tests.py         original (Gray session): the Table III / Fig. 6 numbers -> results/continuation/paper1/tests_*.json
  paper1_figures.py       original: the paper's 7 figures (run.py paper-figures calls it)
  front_pressure_check.py original: a diagnostic of the front pressure (not in the paper)
results/continuation/paper1/
  tests_*.json            original outputs (used by paper1_figures.py)
  constants.json          Table II (run.py constants)
  model/<test>_n<cells>.json        model shock masses per target resolution
  runs/<test>_<bc>_chi<chi>_r<refine>.npz + .json   rad-hydro reruns (same keys as the paper's runs;
                                                    the copies on the PC are np.savez_compressed, np.load reads them the same)
  compare/<test>__<sim>__n<cells>.json              sim/model tables
  figures/<test>_shock_vs_sims.png                  sim/model for several runs
```

The original scripts were not moved or edited. `paper1/model.py` re-implements `paper1_tests.py` with parameters and comments, and the outputs are **identical**: tests_test1.json matches to 0.0 relative difference.

## How to …

Run from `project3_code/`; prefix with `uv run` if you use uv.

```bash
# see every number of the paper, recomputed (Tables I-III, line errors, criterion): ~1.5 min
python src/continuation/paper1/run.py numbers

# a simulation with a little more cells (default refine = 1.5 in config.py), then compare and plot
python src/continuation/paper1/run.py sim test1                      # ~1.5 min (Test 4 ~1.5 min, Cu/Al ~3-5 min)
python src/continuation/paper1/run.py compare test1 --sim test1_Marshak_chi1000_r1.5
python src/continuation/paper1/run.py figure test1 --sims paper test1_Marshak_chi1000_r1.5

# other variants
python src/continuation/paper1/run.py sim test4 --refine 2 --chi 1           # 2x cells, physical 2T coupling
python src/continuation/paper1/run.py sim test2 --bc Dirichlet --t-end 2     # Dirichlet surface temperature
python src/continuation/paper1/run.py model test4 --cells 6000               # finer model target
python src/continuation/paper1/run.py model test4 --drives rigid             # the old fix-B closure, for comparison
python src/continuation/paper1/run.py runs                                   # list what has been run
```

- **Change a default:** edit `config.py`. That covers the times compared, `MODEL["n_cells"]`, `SIM["refine"]`, `SIM["chi"]`, `SIM["bc"]` and `SIM["t_end_ns"]`.
- **Change the physics of the model:** edit `front_drive` in `model.py`, for example to try another jump term.
- Every run saves its npz and a json holding the exact case, config and the command that made it.

## Convergence (10 Dec 2026, runs in `results/continuation/paper1/runs/`)

Two resolutions enter every sim/model ratio, and both were tested (cells in each run are in `run.py runs`):
- **(a) the rad-hydro mesh:** `run.py sim <test> --refine r`, with r = 1, 1.5, 2, 3 for Tests 1 and 4 and r = 1, 1.5 for Cu and Al. `--refine 1` reproduces the paper's Test 1 run bit for bit (m_heat identical, 1529 cells, 70 959 steps).
- **(b) the model's target mesh:** `--cells` and `--mesh`.

**Finding 1: the paper's model target is not converged at early times.**
- Paper I runs one target simulation through all times, with uniform cells sized for the *last* time (`mesh="single"`). At 2 ns, Test 4's shocked region then holds only about 100 of the 3000 cells.
- Sizing the mesh for each time (`mesh="per_time"`) converges: 3000 and 6000 cells agree to ≤ 0.2% at every time in every test.

First-order model, sim/model, paper's simulations:

| test | mesh | 0.5 ns | 1 ns | 2 ns | 5 ns | 10 ns | 50 ns |
|---|---|---|---|---|---|---|---|
| 4 | single 1500 | 1.000 | 0.973 | 0.980 | 0.998 | 1.001 | 1.004 |
| 4 | single 3000 (paper) | 0.980 | 0.961 | **0.974** | 0.997 | 1.000 | 1.004 |
| 4 | single 12000 | 0.955 | 0.950 | 0.968 | 0.994 | 0.999 | 1.004 |
| 4 | per_time 3000 | 0.943 | 0.944 | **0.966** | 0.993 | 0.999 | 1.004 |
| 4 | per_time 6000 | 0.942 | 0.943 | 0.965 | 0.993 | 0.999 | 1.004 |
| 1 | single 3000 (paper) | 1.013 | 1.013 | 1.004 | 1.002 | 1.000 | — |
| 1 | per_time 3000 | 1.006 | 1.010 | 1.002 | 1.001 | 0.999 | — |
| 5 | single 3000 (paper) | 1.034 | 1.024 | 1.015 | 1.010 | 1.006 | 1.003 |
| 5 | per_time 3000 | 1.017 | 1.015 | 1.010 | 1.007 | 1.005 | 1.003 |
| 6 | single 3000 (paper) | 1.044 | 1.028 | 1.022 | 1.013 | 1.009 | 1.003 |
| 6 | per_time 3000 | 1.027 | 1.020 | 1.018 | 1.011 | 1.008 | 1.003 |

**Finding 2: the simulated shock moves by up to about 1% with the sim mesh before about 5 ns, and by ≤ 0.5% after 10 ns (Test 4 at 20 ns: 0.5%; elsewhere ≤ 0.3%).**
- Test 1: the paper's run differs by ±0.3% at 1–10 ns; r = 1.5, 2 and 3 agree with each other to 0.1–0.3%.
- Test 4: the paper's run is 1.3% (1 ns) and 0.7% (2 ns) low against r = 3, and at 0.5 ns the result is still mesh-dependent (r = 3 drops by about 1%).
- Cu and Al: changes of ≤ 0.3%. Their r = 1 here is the `final_results` mesh, not `al_long`'s; see code-map note 2.

**Best estimates (both sides refined: per_time model at 3000 cells, finest sim) against Table III, first-order column:**

| test | finest sim | 2 ns: paper → refined | 10 ns: paper → refined | 50 ns: paper → refined |
|---|---|---|---|---|
| 1 | r3 | 1.004 → 1.005 | 1.000 → 1.003 | — |
| 2 | paper (h/2) | 1.001 → 1.001 | — | — |
| 4 | r3 | 0.974 → 0.972 | 1.000 → 0.999 | 1.004 → 1.005 |
| 5 | r1.5 | 1.015 → 1.009 | 1.006 → 1.005 | 1.003 → 1.003 |
| 6 | r1.5 | 1.022 → 1.018 | 1.009 → 1.007 | 1.003 → 1.003 |

What changes for the paper:
- At 2 and 10 ns, Table III's Test 1 and Test 4 values hold to about 0.3%, but only because the two resolution errors partly cancel.
- At 0.5–1 ns, Fig. 6's Test 4 first-order curve is too optimistic. Converged, it is about 0.94–0.96, not 0.96–0.98.
- The Cu/Al over-correction at 2 ns is smaller than stated: about 0.9% and 1.8%, not 1.5% and 2.2%.
- With both sides refined, the drive *without* the jump term (`f1`) matches Test 1 to 0.1% at every time, and Cu and Al to ≤ 0.7% from 2 ns on (≤ 1% at 0.5–1 ns). The full model (`f1+jump`) over-corrects Tests 1, 5 and 6 by 0.5%, 0.9% and 1.8% at 2 ns. Test 4 still needs the jump: at 2 ns f1 gives 0.940 and f1+jump 0.972. That makes the jump term's ω-dependence a question for the paper's open point on Cu/Al. Compare the `f1` and `f1+jump` columns with `run.py compare test1 --sim r3 --mesh per_time`.

Full tables: `results/continuation/paper1/convergence_<test>.md` (`run.py convergence <test>`). Figures: `results/continuation/paper1/figures/<test>_shock_vs_sims_{single,per_time}.png`.

## Open points found while organizing

1. **Table I's fourth digit** cannot be reproduced from the stored POC-1 runs (differences ≤ 0.0005; code map, note 1).
2. **Model resolution** (Finding 1). The paper says 1500 → 3000 target cells changes m_s by ≤ 0.5% after 2 ns and by ≤ 1.5% at 0.5 ns. For Test 4 the changes are 0.6% and 2.1%, and the single mesh has not converged even at 12000 cells. Use `mesh="per_time"` for the paper's numbers. `config.MODEL["mesh"]` stays `"single"` only so that `run.py numbers` reproduces the paper as written.
3. **Sim mesh** (Finding 2). The paper's four-digit ratios are uncertain at the 0.3–1% level before 5 ns and to ≤ 0.5% after 10 ns.
5. **f1 vs f1+jump in Cu/Al and Test 1** (see the bullets above): a physics question for the paper, not a code issue.
4. `results/final/test{1,4}/runs/cold_chi1000_h2.json` exist without their npz, so the 2× runs had been configured but not kept. `run.py sim --refine 2` reproduces them: same cell counts, 2440 and 2474.
