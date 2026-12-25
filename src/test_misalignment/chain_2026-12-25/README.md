# From t/t_eq to the lag of the shock and the density error (25 Dec 2026)

Behind Sec. V D and Appendix H of the paper. Idea and results: `md/misalignment/12_closed_chain.md`.
Paths in the scripts are those of the cloud session: `/home/claude/w/p3` = `project3_code`, `/home/claude/w/thy` = `../causes_2026-12-24` with `libhy.so` and `libhs.so` built there.

| script | what |
|---|---|
| run_def.py | deficit of the front pressure, 2T run / one-temperature run, against t/t_eq -> phi_runs.pkl |
| onezone.py | exact scaling exponents of the ablated layer with f, kappa_0; quasi-steady one-zone closure (too small in gold, not used) |
| dyn.py | one-zone model in time, Eqs. `eq:one_zone`, `eq:one_zone_p`; no fitted number |
| chain.py | averages phi_1, phi_2, lag and density error for any phi(t); closed form F = 0.23/(1 + x/3.2)^2 fitted to the calculated deficits |
| dens.py | density error against the runs -> dens_runs.pkl; sensitivity of the one-zone model |
| tot.py | accuracy of F, total lag from phi = 0.6 (Pi-1) + F |
| fig_theory.py | Fig. 26, `figs/response_theory.pdf` |
| edit_secV_short.py | the edit of `manuscript.tex` (24 Dec, 17:43 version -> 25 Dec version) |
| edit_no_next_paper.py, refit.py, nums2.py, pi.py | 25 Dec, 02:30: next paper taken out of the text; F fitted to the runs; numbers of App. H; closed form of Pi - 1 |
