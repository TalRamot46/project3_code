# Low-opacity test (23 Dec 2026): can one theory cover patching, non-equilibrium and optical thinness?

Written for the question about Paper 2. Status note: project doc `claude/low_opacity_plan_2026-12-23.md`. Nothing here is in a paper yet.
Paths in the scripts are those of the cloud workspace (`/home/claude/w/uni`, `/home/claude/w/new`); change them before running.

- `rth.c`, `rth.py`: 1-D Lagrangian radiation hydrodynamics, mesh logarithmic in mass. Radiation: diffusion, or quasi-steady gray transport (16 angles, variable Eddington factor). Radiation energy and retardation neglected (switch `rt` adds the energy). Build: `gcc -O3 -march=native -ffast-math -fno-finite-math-only -shared -fPIC -o librth.so rth.c -lm`.
- `ode.c`, `ode1.py`, `ode2.py`: exact x/t solution (opacity ~ T^-al rho^lam / m, constant bath, uniform density): ODE shooting with the Eddington factor iterated. Build: `gcc -O3 -march=native -shared -fPIC -o libode.so ode.c -lm`.
- `g1.py`: the same problem as a simulation. `chk.py`: comparison of the two.
- `r1.py`: copper, aluminum and gold runs. `coll.py`: collapse on t/t1. `comp.py`: real copper and aluminum against the stored S8 and IMC runs (`stored.json`, from `results/misalignment/{cu,al}_long`). `paper1_factors.json`: Paper 1 results (`cmpc.json`).
- `fig.py` -> `low_opacity_test.png`. `runs_time_series.json`: fronts of all runs; name = material_r(density factor)_(1T, 2T, TR = transport)_d(mesh)_T(drive in 100 eV)_k(opacity factor).

Note (23 Dec 2026, evening): `exact_solution.npz` was up to 0.5% off, because the ODE integration lost the separatrix close to the surface. The corrected solution is `ex3_Al_*` in `results/continuation/finite_depth_2026-12-23/runs/`, made with `finite_depth_2026-12-23/ode3.py`.
