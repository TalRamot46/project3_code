# Finite optical depth (follow-up paper 2), 23 Dec 2026
Units: cm, g, ns, 100 eV, 1e18 erg/g-type scaling inside the C codes (see rth.py).

| File | What it does |
|---|---|
| rth.c, rth.py | Lagrangian radiation hydrodynamics: gray S_N through a variable Eddington factor, or diffusion. Build: gcc -O3 -march=native -shared -fPIC -o librth.so rth.c -lm |
| r1.py | Dense-wall runs (1T diffusion and transport): `python3 r1.py Cu 100 TR 0.01 50 1 1 1` |
| tau.py, taun2.py | Drives T ~ t^tau and their comparison with the closed formula |
| p2lib.py, milfit.py, closed.py | Drive deficit, missing impulse, lag, fits of (phi0, Tc) for the Marshak and the Milne bath |
| froz.py | Copper at constant optical depth (no memory) |
| ode.c, ode1.py, ode3.py | Exact x/t solution. USE ode3.py. ode1.py alone loses the separatrix close to the surface |
| g1.py, g1d.py | Simulation of the x/t problem. USE g1d.py (resolves the corona to 1e-13 g/cm2) |
| mg.c, mg.py, mgt.py, mgx.py | Multigroup version and its runs |
| indep.py, scal.py | The same scaling test with the project's own S8 code |
| mult.py | Opacity multiplier from the front position |
| paper2f_figs.py, paper2f_tables.py | Figures and tables of the paper |

Results: `ex3_Al_*` = exact solution (final). The older `exact_Al_*` files were up to 0.5% off and were not copied.
Paths inside the scripts point to /home/claude/w; change U in p2lib.py and W in paper1_figs.py.
