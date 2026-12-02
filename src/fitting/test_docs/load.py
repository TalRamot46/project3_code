import os
from paths import CACHE
import pickle, numpy as np, scipy.integrate, warnings
warnings.filterwarnings("ignore")
if not hasattr(scipy.integrate, "simps"): scipy.integrate.simps = scipy.integrate.simpson
if not hasattr(np, "trapz"): np.trapz = np.trapezoid
import project3_code.menahem_new.ablation_solver_og  # noqa  (class path for unpickle)
def load(k):
    s = pickle.load(open(os.path.join(CACHE, f"cache_test{k}.pkl"), "rb"))
    for o in (s.heat_solver, s.shock_solver):
        o.ode_solver = scipy.integrate.ode(o.fode).set_integrator(o.ode_scheme)
    return s

SEPARATRIX = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "patching_poc"))


def separatrix_path(k):
    """results/patching_poc/separatrix_test<k>_*.npz (test_misalignment/hiprec_separatrix.py), or None."""
    import glob
    hits = sorted(glob.glob(os.path.join(SEPARATRIX, f"separatrix_test{k}_*.npz")))
    return hits[0] if hits else None


def load_heat_tight(k):
    """The subsonic solution used for the fits.  Preferred: the high-precision separatrix table (exact down to
    y ~ 1e-10; xi_f, P_f and S0 from it, P(0) = 0, U(0) = -inf).  Fallback: the rtol 1e-11 re-shot pickle."""
    from tight import refresh
    sep = separatrix_path(k)
    if sep is not None:
        from project3_code.menahem_new.separatrix_install import install
        h = load(k).heat_solver
        return install(h, sep)
    kk = 1 if k in (3, 4) else k   # Tests 3, 4 share Test 1's subsonic solution (no omega, rho0 dependence)
    h = pickle.load(open(os.path.join(CACHE, f"heat_tight_test{kk}.pkl"), "rb"))
    return refresh(h)
