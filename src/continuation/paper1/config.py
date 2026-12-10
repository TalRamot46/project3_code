"""Paper I (generalized patching): every knob in one place.

Edit this file to change what the pipeline does; nothing else needs to change.
  - which benchmark tests, at which times                    -> TESTS
  - the model's resolution and drive                          -> MODEL
  - the rad-hydro runs: mesh refinement, coupling, boundary   -> SIM
  - where things are read from and written to                 -> paths below

The physics lives in model.py (the semi-analytic side) and sims.py (the rad-hydro side);
run.py is the command line.  See md/continuation/README.md for the walkthrough.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]          # project3_code/
RESULTS = REPO / "results"
OUT = RESULTS / "continuation" / "paper1"           # everything this package writes goes under here
SOLVERS = RESULTS / "patching_poc"                  # pickled S-M AblationSolvers of the first paper (solver_<label>.pkl)

# --------------------------------------------------------------------------- benchmarks
# label:   the S-M solver pickle (results/patching_poc/solver_<label>.pkl), i.e. the first paper's test
# times:   ns at which shock masses are compared (Paper I, Fig. 6 and Table III)
# paper_sim: the rad-hydro run the paper used (relative to results/); "sim tag" = "paper" selects it
TESTS = {
    "test1": dict(label="test1_full", material="Au", times=[0.5, 1, 2, 5, 10, 20],
                  paper_sim="final/test1/runs/cold_chi1000.npz", paper_bc="Marshak"),
    "test2": dict(label="test2_full", material="Au", times=[0.5, 1, 1.5, 2],
                  paper_sim="theory_extensions/poc2/sim/test2_Dirichlet_h2_{t:.3f}ns.npz", paper_bc="Dirichlet"),
    "test3": dict(label="test3_smooth", material="Au", times=[2],            # constants only (Table II): eps = 0.005
                  paper_sim=None, paper_bc=None),
    "test4": dict(label="test4_full", material="Au", times=[0.5, 1, 2, 5, 10, 20, 50],
                  paper_sim="final/test4/runs/cold_chi1000.npz", paper_bc="Marshak"),
    "test5": dict(label="test5_full", material="Cu", times=[0.5, 1, 2, 5, 10, 20, 50],
                  paper_sim="misalignment/cu_long/runs/cold_chi1000.npz", paper_bc="Marshak"),
    "test6": dict(label="test6_full", material="Al", times=[0.5, 1, 2, 5, 10, 20, 50],
                  paper_sim="misalignment/al_long/runs/cold_chi1000.npz", paper_bc="Marshak"),
}
SHOCK_TESTS = ("test1", "test2", "test4", "test5", "test6")   # the tests of Fig. 6 / Table III
T_TABLE_NS = 2.0                                               # the time of Table II (first-order constants)

# --------------------------------------------------------------------------- the model (target side)
# The shocked target is integrated by a 1-D Lagrangian hydro code (theory_extensions/target_hydro.py),
# driven at the moving front m_f(t).  Paper I used n_cells = 3000 (1500 -> 3000 changes m_s by <= 0.5% after 2 ns).
MODEL = dict(
    n_cells=3000,          # target cells (uniform in mass); the knob for model convergence
    # "single":   one target run for all times, mesh sized for the LAST time (what the paper did). At early times the
    #             shocked region then has few cells (Test 4: ~100 of 3000 at 2 ns), and m_s is not converged there.
    # "per_time": one target run per comparison time, each with its mesh sized for that time: converged with
    #             3000 cells at every time (see md/continuation/README.md, "Convergence").
    mesh="single",
    m_max_factor=1.4,      # target extends to m_max_factor x the patched m_s at the last time
    cfl=0.4, q_quad=1.5, q_lin=0.3,   # TargetHydro numerics (its defaults)
    # drives applied at the front, Paper I Eq. (pb):
    #   "rigid"   : the zeroth-order (S-M) ablation pressure p_f(t)        -> the old "fix B" closure
    #   "f1"      : first-order pressure p_f (1 + g dPf/dg / Pf)            -> no jump term
    #   "f1+jump" : first order minus the swallowing jump mdot_f^2 V+       -> the Paper I model
    drives=("f1", "f1+jump"),
)

# --------------------------------------------------------------------------- the rad-hydro runs
# One-temperature limit (radiation-matter coupling x chi), 30 K cold start, graded mass mesh, as in the paper.
# refine = how many times finer than the paper's mesh: every cell mass (surface layer and shocked region)
# is divided by `refine`.  refine = 2 is the repo's "_h2" convention; 1.5 is "a little more cells".
# Cell counts at refine = 1 (paper): Test 1 1529, Test 4 1546, Test 5 ~2800, Test 6 ~2400.
# Run time grows roughly like refine^2 (cells x time steps): Test 1 at refine 1 ~1 min, at 2 ~2.5 min.
SIM = dict(
    refine=1.5,
    chi=1000.0,            # 1000 = the solver's one-temperature limit; 1 = physical two-temperature coupling
    bc="Marshak",          # "Marshak" (the paper bath) or "Dirichlet" (surface temperature imposed, no Marshak gap)
    t_end_ns=None,         # None = the test's own end time (20 ns Test 1, 50 ns Tests 4-6, 2 ns Test 2)
    n_frames=400,          # stored profile frames (the front series is stored at every step)
)


def sim_tag(test, refine=None, chi=None, bc=None):
    """File stem of a run made by sims.py, e.g. test1_Marshak_chi1000_r1.5."""
    refine = SIM["refine"] if refine is None else refine
    chi = SIM["chi"] if chi is None else chi
    bc = SIM["bc"] if bc is None else bc
    return f"{test}_{bc}_chi{chi:g}_r{refine:g}"
