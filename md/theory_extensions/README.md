# Theory extensions of the Shussman/Menahem self-similar solver

Goal: generalise the solver by adding dimensional parameters and their groups Π_k(t) = Π_k0 t^{γ_k}. The three cases are:

- an exact self-similar family when γ_k = 0;
- a perturbation series otherwise;
- marching in Π for groups of order one.

| doc | content | status |
|---|---|---|
| [01_poc1_coupled_critical_line.md](01_poc1_coupled_critical_line.md) | coupled ablation + shock on the critical line ω\*(τ); rad-hydro check at the Garnier point; response to the external review | **done; validated against rad-hydro** |
| [02_poc2_first_order_off_line.md](02_poc2_first_order_off_line.md) | first-order body-force correction off the line (Tests 1, 4): heat-region pressure explained to ≤1%; heat-front lead is O(ε²); POC-3 plan | **done**: Test 4 shock error −13% → −3.7% (2 ns), −8% → −0.5% (10 ns) |

Groups:

| group | meaning | effect it carries |
|---|---|---|
| ε = m_f/m_s | the patch | relevant combination c_u ε |
| Λ = κ_Pκ_R m_f² ∼ t/t_eq | 2T coupling | |
| 1/τ_R | transport | |

Code: `src/theory_extensions/` (run from that folder; `_paths.py` sets up imports without an install). Results: `results/theory_extensions/` (*.npz runs are git-ignored and kept on disk).

| [03_poc3_two_temperature.md](03_poc3_two_temperature.md) | 2T near-LTE: coupling map (t^{79/96}, Garnier t^{32/23}), χ sweep, slaved interior gap validated; 2T shock deficit is early-time memory | partial |
