# Theory of Paper 2 (thin to thick), 23 Dec 2026

Build the C libraries first: `gcc -O3 -march=native -shared -fPIC ss.c -o libss.so -lm`, the same for `pist2.c` (libpist2.so) and `rth.c` (librth.so). Paths at the top of the scripts point to the cloud workspace (`/home/claude/w/...`) and must be changed.

| File | What it does |
|---|---|
| `ss.c`, `ss.py` | ODE integrator; `Thin` = thin limit, `Thick` = equilibrium diffusion |
| `loc.py` | one member of the family (transport, two temperatures) at a given depth |
| `fam2.py` | full family: `python3 fam2.py Cu 1 6` (material, bath factor b, cycles; optional drive exponent, `marshak` = two-temperature diffusion) |
| `p2theory.py` | one interface: closed formula, family, lag by momentum law (`mom`) and by hydrodynamics (`pist`) |
| `rth.c`, `rth.py` | the simulation code (one temperature, two temperatures, transport) |
| `blind.py`, `blind_e.py` | prediction first, then simulation (Be, Pb) |
| `nums.py`, `tests.py`, `cmpb.py` | comparison of theory and simulations, all numbers of the text |
| `paper2g_figs.py`, `paper2g_fill.py` | figures and tables of the paper (`template.tex` -> `finite_optical_depth.tex`) |
| `results/continuation/thin_to_thick_2026-12-23/` | solved families (pkl), blind simulations (npz) |

Natural units: see Eq. (8) of the paper. That = (t/t*)^eta, depth T = D*That.
