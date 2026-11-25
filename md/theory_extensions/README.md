# Theory extensions of the Shussman/Menahem self-similar solver

Goal: generalise the solver by adding dimensional parameters and their groups Π_k(t) = Π_k0 t^{γ_k}. The three cases are:

- an exact self-similar family when γ_k = 0;
- a perturbation series otherwise;
- marching in Π for groups of order one.

| doc | content | status |
|---|---|---|
| [01_poc1_coupled_critical_line.md](01_poc1_coupled_critical_line.md) | coupled ablation + shock on the critical line ω\*(τ); rad-hydro check at the Garnier point; response to the external review | **done; validated against rad-hydro** |

Groups:

| group | meaning | effect it carries |
|---|---|---|
| ε = m_f/m_s | the patch | relevant combination c_u ε |
| Λ = κ_Pκ_R m_f² ∼ t/t_eq | 2T coupling | |
| 1/τ_R | transport | |

Code: `src/theory_extensions/` (run from that folder; `_paths.py` sets up imports without an install). Results: `results/theory_extensions/` (*.npz runs are git-ignored and kept on disk).
