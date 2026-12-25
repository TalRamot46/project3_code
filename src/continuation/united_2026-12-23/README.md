# United follow-up paper: "How a radiation-driven shock approaches self-similarity" (23 Dec 2026)

Units: cm, g, ns, heV; energies in 1e18 erg/g. Paths inside the scripts point to the cloud workspace (/home/claude/w/one, thy, uni); set them before running.
The older modules (p2theory, paper2g_figs, rth, loc, ...) are in ../thin_to_thick_2026-12-23.

| file | what it does |
|---|---|
| ex.py, ex.c | exact solution of the complete problem (shock, slab, heat front, two temperatures, angular transport) on the line where both ratios are constant; `line(M,tau)` gives the exponents |
| ex2.py | the same, with the corona integrated to the surface. USE THIS ONE: the power-law corona of ex.py is wrong by up to 1% in p near the end of the line |
| el5.py | all members used in the paper -> line2.pkl, log el5.log |
| sl.py | simulation with a graded density and opacity, for the comparison with the line |
| rth2.c, rth2.py | radiation hydrodynamics with a separate EOS coefficient for the shocked matter |
| alD.py, bathsim.py | aluminum shock velocity and ablation rates at a constant hohlraum temperature (transport and diffusion) |
| tgt.c, tgt.py, t5core.py, t7.py, t8.py, exp6.py | the same quantities from the theory, without simulation -> exp6.json |
| bench6.py | the six benchmarks: patched, + ablated mass, + both |
| paper3_figs.py, paper3_fill.py, template.tex | figures and tables of the paper (no hand-typed numbers in the tables except Table IV) |
