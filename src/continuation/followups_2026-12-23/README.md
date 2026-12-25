# Calculations for the two follow-up papers (23 Dec 2026)

Papers: `project3_docs/continuation_papers/pof_2026-12-23/`. Stored results: `results/continuation/followups_2026-12-23/`.

The scripts were run in a Linux workspace with fixed paths. To rerun them: put this folder at `/home/claude/w/new`, link `/home/claude/w/p3` to `project3_code`,
move `first_order_front.py fo.py fo6.py eig.py t4.py t5.py recalc.py` and `eig.json fo_test*.json` one level up (`/home/claude/w`), and compile the two C files:

    gcc -O3 -march=native -shared -fPIC -o libtarget.so target.c -lm
    gcc -O3 -march=native -shared -fPIC -o libtt.so tt.c -lm

(Windows file systems ignore case: `sim2t.py` is stored as `sim2_Tsw.py` and `sim2T.py` as `sim2_twoT.py`.)

## Paper 1
| Result | Script |
|---|---|
| Converged eigenvalues xi_f, P_f | `eig.py` -> `eig.json` |
| First-order coefficients (Table II) | `first_order_front.py`, `fo6.py <test> <y values>` -> `fo_<test>.json` |
| Coupled solution on the critical line (Table I, Figs. 3, 4) | `exact.py`, `line15.py`, `tab1.py`; linear check `lin0.py` |
| Shock mass, heat front (Tables III, IV, Figs. 7-9) | `cmp.py` -> `cmpc.json`; target hydro `target.c` / `tm.py`; check against the coupled solution `chkT2.py` |
| Response law K(q) (Fig. 5) | `kappa.py` |
| Profiles (Figs. 1, 3, 6) | `prof1.py` |
| Simulations | `sim2.py`, `sim2_Tsw.py` (binary EOS), `linesim.py` (critical line) |
| Figures | `paper1_figs.py` |

## Paper 2
| Result | Script |
|---|---|
| Two-temperature solver | `tt.c`, `tt.py` |
| Complete two-temperature solution (Table II, Fig. 3) | `exact2T.py`, `slab2T.py`, `cmp2T.py`, `stat2T.py` |
| Approach to equilibrium (Fig. 2) | `corona.py`, `cfit.py`; Table I from `results/continuation/paper2/family.json` with the converged equilibrium values |
| Uniform target (Table III) | `fam.py` |
| Gap (Fig. 4), memory (Fig. 5) | `gap.py`, `mem.py` |
| Simulations | `linesim2T.py` (`PLANCK_L=1e3` selects the Planck law), `sim2_twoT.py` |
| Figures | `paper2_figs.py` |

## What replaces what
- `src/theory_extensions/heat_first_order.py` gives first-order coefficients that depend on where the integration starts when the time shift is not zero (3-10% in gold and copper, 25% in aluminum). Use `first_order_front.py`.
- `src/theory_extensions/target_hydro.py` evaluates the viscous heating at the old time level. This lowers m_s by 0.1-0.2% for r = 0.25 and by up to 1% for r2 = 2.1 at cfl = 0.4. `target.c` centers it in time.
- `src/theory_extensions/coupled_critical.py` drops the enthalpy of the swallowed matter. `exact.py` keeps it.
