# One snapshot of the shocked matter; the deficit against t/t_eq; the combined term (24 Dec 2026, evening)

Follow-up of `md/misalignment/10_causes_all_tests.md`. Summary: `md/misalignment/11_from_theory.md`. Results and logs: `results/continuation/snapshot_and_combined_2026-12-24/`.
Paths in the scripts are those of the cloud session (`/home/claude/w/...`): `p3` = project3_code, `thy` = `../thin_to_thick_2026-12-23` with its results, `uni` = `../finite_depth_2026-12-23` with its runs, `one` = `../united_2026-12-23` with its results.
Build: `gcc -O3 -march=native -shared -fPIC -o liblag.so lag.c -lm`

## snapshot/ (draft "What a shock wave knows about its drive", Sec. VI)
| script | what |
|---|---|
| snapinv.py | **the method**: `path` (rho, p against m -> path of the shock) and `drive` (characteristics -> p(m*,t) up to the snapshot); ideal gas and Mie-Grueneisen |
| lag.c, hyd.py | Lagrangian hydrodynamics with both equations of state, records p(t) at fixed masses |
| t1.py, pulses.py | ideal gas, six and eight drives, without and with 2% noise |
| rad.py | the S8 runs of the six tests; imc.py: Monte Carlo runs |
| dens.py | density alone + time since the start (self-similar pressure profile, exponent from the path) |
| noise.py | noise and spatial resolution |
| info.py, info2.py | linear response and uncertainty: which measurement fixes which part of the drive |
| t2.py, t3.py, chi.py | aluminum with a real equation of state, wrong equation of state, amplification 1/(1-chi) |
| figdata.py, fig_snap.py, edit_s.py | figure and text edits |

## combined/ (united paper, Secs. IV E, VI C, VII)
| script | what |
|---|---|
| univ.py, teq.py | deficit of the ablation pressure against t/t_eq from the similarity family |
| eqlag.py | the same against the 1T/2T runs of the main paper, and the lag |
| meas.py | combined term measured: runs at solid and at 100 x solid density |
| ode2.py | one ODE for the shock mass with the front as moving boundary; start when the front slows to the speed of the shock |
| sixb.py, sixh.py | six benchmarks with the ODE, and with hydrodynamics instead of it |
| sens.py | sensitivity to the start |
| final.py, figs_u.py, edit_u.py | numbers, figures and text edits |
