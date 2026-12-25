# Causes of the misalignment, all six tests (24 Dec 2026)

Behind Sec. V C of the paper and `md/misalignment/10_causes_all_tests.md`. Results: `results/misalignment/causes_2026-12-24/`.

Set the paths in `base.py` (R = `project3_code/results/`, and `PAPER` in `src/paper_validity.py`). Build:

    gcc -O3 -march=native -shared -fPIC -o libhy.so hy.c -lm
    gcc -O3 -march=native -shared -fPIC -o libhs.so hs.c -lm

| script | what | output |
|---|---|---|
| a3.py | hydro only from t = 0: p_f of the solution at m = 0 or at m_f(t); front mass and pressure of each run, and crossed. **Not valid for Test 4** (no separate shocked region before 0.1 ns) | hydro_only_cold_start.txt |
| a4.py | hydro only from the state of a run, Test 4 | hydro_only_test4.txt |
| a8.py | the same from 0.1 ns, Tests 1, 2, 5, 6; the budget of the shock lag | hydro_only_from_state_and_budget.txt |
| a5.py | transport with the Marshak and the Milne coefficient in the bath (needs `rth.c`, `rth.py` of `src/continuation/thin_to_thick_2026-12-23`) | transport_bath.txt, runs/*.npz |
| a6.py, a7.py | flux, optical depth and entropy of the shocked region in all runs | optical_depth_and_adiabaticity.txt, no_heating_behind_shock.txt |
| a9.py | Test 3: extremes of density, temperature, entropy | - |
| c1.py | front pressure of the one-temperature runs | front_pressure.txt |
