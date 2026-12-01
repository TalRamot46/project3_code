"""Paper figures: each test's profiles at one time, semi-analytic solution vs 2T diffusion (chi = 1, cold start).

    uv run python -m test_misalignment.final_tests_figures [test1 test2 ...]

results/final_tests/<test>_profiles_<t>ns.{png,pdf}: 2x2 panels, density on log-log, temperature, velocity and
pressure on semi-log x, over the Lagrangian mass from 0.01 mg/cm^2 to a round mass beyond the shock.  The analytic
curves near the ablation surface come from the high-precision separatrix tables (analytic_solver,
hiprec_separatrix.py), so they reach the left edge and match the free-surface runs there.  Labels are
typeset by LaTeX (text.usetex, Computer Modern serif).  The simulation is drawn on its own cells.

Runs (all 2T diffusion, chi = 1, cold start from t = 0, 30 K target, the final-results mesh and paper bath):
  test1, test2, test4  results/final/<test>/runs/cold_2T.npz            (final_results.py)
  test3                results/misalignment/test3_photon_leakage/runs/long_cold_2T.npz  (to 50 ns, rezoned)
  test5, test6         results/misalignment/{cu,al}_long/runs/cold_2T.npz (final_results.EXISTING)
"""
from __future__ import annotations

import logging
import sys

import numpy as np

logging.disable(logging.INFO)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

from test_misalignment import final_figures as FF
from test_misalignment import final_results as F

OUT = F.REPO / "results" / "final_tests"
K_EV = 11604.5
RHO_FLOOR = 1e-6                                     # g/cm^3: lowest density shown (axis starts at the decade below the data)
M_LO = 1e-2                                          # mg/cm^2
SIM_COLOR, SOL_COLOR, IMC_COLOR = "#1f5fa8", "#111111", "#2e9e44"
IMC_RUN = "imc1"                                     # cold-start IMC drawn on top (seed 1)
TIMES = {"test1": 2e-9, "test2": 2e-9, "test3": 5e-8, "test4": 5e-8, "test5": 5e-8, "test6": 5e-8}
LABEL = {"test1": r"Test 1 (Au, $\omega = 0$)", "test2": r"Test 2 (Au, $\omega = 0$)",
         "test3": r"Test 3 (Au, $\omega = 1/2$)", "test4": r"Test 4 (Au, $\omega = -1/2$)",
         "test5": r"Test 5 (Cu, $\omega = 0$)", "test6": r"Test 6 (Al, $\omega = 0$)"}

STYLE = dict({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                     "text.latex.preamble": r"\usepackage{amsmath}", "font.size": 12, "axes.linewidth": 0.9,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.major.size": 5, "xtick.minor.size": 2.5, "ytick.major.size": 5, "ytick.minor.size": 2.5,
                     "legend.frameon": False})


SOLVER_CACHE = F.REPO / "results" / "patching_poc"          # untracked; *_bisect.pkl next to the originals


def tight_solver(test):
    """The test's AblationSolver with its heat-wave part re-shot at rtol 1e-11, atol 1e-15 (dopri5) and P_f bisected.

    With the default tolerance (rtol 1e-6) the subsonic solution is not converged near the ablation surface
    (m/m_f <~ 0.03: P -> 0, V -> inf), which is why final_figures.solver_on_grid cuts at 2e-3 m_f.  Tightening the
    ODE is not enough: the shooting for P(0) = 0 converges P_f only to fsolve's xtol (1e-8), and above the root
    P(0) ~ (P_f - P_f*)^0.3, so a residual surface pressure P(0) ~ 4e-3 P_f remains and holds the density at the
    surface finite (the analytic curve flattens at m/m_f <~ 1e-2, a factor ~25 above the free-surface diffusion run
    at 1e-4 m_f).  NumericalParameters.P0_bisect bisects P_f to adjacent doubles between a crashing and a P(0) > 0
    shot, leaving P(0) ~ 1e-4 P_f; the analytic profile then matches the diffusion run to <~ 4% down to 1e-3 m_f.
    The shock part is kept as it was built.  Cached as results/patching_poc/solver_<label>_bisect.pkl."""
    import pickle
    import scipy.integrate
    path = SOLVER_CACHE / f"solver_{FF.SOLVER_PKL[test]}_bisect.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    s = FF.solver(test)
    h = s.heat_solver
    h.ode_solver = scipy.integrate.ode(h.fode).set_integrator("dopri5", rtol=1e-11, atol=1e-15, nsteps=10**7)
    sys.modules[type(h).__module__].NumericalParameters.P0_bisect = True
    for k in ("xsi_f", "Pf", "V0", "Vp0", "P0", "Pp0", "U0", "T0", "xsi_min"):
        setattr(h, k, None)
    h.find_xsi_f()
    with open(path, "wb") as f:
        pickle.dump(s, f)
    return s


def analytic_solver(test):
    """tight_solver(test) with its heat-wave profiles taken from the high-precision separatrix table
    (test_misalignment.hiprec_separatrix -> results/patching_poc/separatrix_<label>.npz) when one exists.

    In double precision the inward shot cannot follow the solution to the surface: it is a separatrix (exactly
    isothermal there, V ~ 1/xi, P ~ xi, U ~ ln xi), and round-off pushes the shot off it at xi ~ 1e-3 xi_f (Au) to
    ~1e-2 xi_f (Al), after which the analytic density flattens.  The table is shot at 200 bits with P_f bisected to
    ~1e-50 and xi_f refined to T(surface) = 1, and follows the separatrix to xi ~ 1e-10 xi_f.  xi_f and P_f of the
    heat solver are replaced by the table's (Al: xi_f + 1.1e-4 relative, Au: + 1.2e-6); the shock part is kept."""
    import types
    from scipy.interpolate import CubicSpline
    s = tight_solver(test)
    path = SOLVER_CACHE / f"separatrix_{FF.SOLVER_PKL[test]}.npz"
    if not path.exists():
        return s
    d = np.load(path)
    h = s.heat_solver
    h.xsi_f, h.Pf = float(d["xsi_f"]), float(d["Pf"])
    lx = np.log(d["xi"])
    spl = {"V": CubicSpline(lx, np.log(d["V"])), "P": CubicSpline(lx, np.log(d["P"])),
           "Vp": CubicSpline(lx, np.log(-d["Vp"])), "Pp": CubicSpline(lx, np.log(d["Pp"])),
           "U": CubicSpline(lx, d["U"])}
    xi_lo, xi_hi = float(d["xi"][0]), float(d["xi"][-1])

    def profiles(self, *, xsi_vec, xsi_f=None, Pf=None):
        xsi_vec = np.asarray(xsi_vec, float)
        out = {k: np.full(xsi_vec.size, np.nan) for k in ("V", "Vp", "P", "Pp", "U")}
        tab = (xsi_vec >= xi_lo) & (xsi_vec <= xi_hi)
        lv = np.log(xsi_vec[tab])
        out["V"][tab], out["P"][tab] = np.exp(spl["V"](lv)), np.exp(spl["P"](lv))
        out["Vp"][tab], out["Pp"][tab] = -np.exp(spl["Vp"](lv)), np.exp(spl["Pp"](lv))
        out["U"][tab] = spl["U"](lv)
        for i in np.flatnonzero(xsi_vec > xi_hi):
            if xsi_vec[i] < self.xsi_f:
                out["V"][i], out["Vp"][i], out["P"][i], out["Pp"][i], out["U"][i] = \
                    self.get_asymptotic_solution_near_front(xsi=xsi_vec[i])
            else:
                for k in out:
                    out[k][i] = np.inf
        out["T"] = self.get_T(V=out["V"], P=out["P"])
        out["S"] = self.get_S(V=out["V"], Vp=out["Vp"], P=out["P"], Pp=out["Pp"])
        return out

    h.get_self_similar_profiles = types.MethodType(profiles, h)
    return s


def analytic_on_grid(test, t, grid, cut=1e-6):
    """Like final_figures.solver_on_grid, from analytic_solver (the separatrix table) and down to cut x m_f."""
    s, case = analytic_solver(test), FF.case_of(test)
    mf = float(s.heat_solver.ablated_mass(time=t))
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    res = {k: np.full(grid.size, np.nan) for k in ("rho", "p", "u", "T")}
    ok = (grid > cut * mf) & (grid < 0.999 * ms)
    sol = s.solve(mass=grid[ok], time=t)
    for key, name in (("rho", "density"), ("p", "pressure"), ("u", "velocity"), ("T", "temperature")):
        res[key][ok] = np.asarray(sol[name])
    ahead = grid >= ms
    w = case.omega
    x = ((1 - w) * grid[ahead] / case.rho0) ** (1 / (1 - w))
    rho_a = case.rho0 * x ** (-w)
    res["rho"][ahead] = rho_a
    res["T"][ahead] = case.T_initial_Kelvin
    res["u"][ahead] = 0.0
    res["p"][ahead] = case.r * rho_a * case.f_Kelvin * case.T_initial_Kelvin**case.beta_Rosen * rho_a**(-case.mu)
    return res, mf, ms


def run_frame(test, t, physics="2T"):
    """(t, cell-centre mass [g/cm^2], rho, p, u, T) of the test's cold run (physics 2T or imc1) nearest t."""
    if test == "test3":
        d = dict(np.load(F.REPO / "results" / "misalignment" / "test3_photon_leakage" / "runs" / f"long_cold_{physics}.npz"))
        k = int(np.argmin(np.abs(np.log(d["t"] / t))))
        n = int(d["ncell"][k])
        m = d["m"][k][:n].astype(float)
        q = {s: np.asarray(d[s][k][:n], float) for s in ("rho", "p", "u", "T_material")}
        t0 = float(d["t"][k])
    else:
        d = dict(np.load(F.run_path(test, f"cold_{physics}")))
        t0, m, rho, p, u, T, _ = FF.frame(d, t)
        m = np.asarray(m, float)
        q = dict(rho=np.asarray(rho, float), p=np.asarray(p, float), u=np.asarray(u, float), T_material=np.asarray(T, float))
    if abs(np.log(t0 / t)) > 0.01:
        raise ValueError(f"{test}: nearest frame {t0:.4g} s is not {t:.4g} s")
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    return t0, mc, q


def imc_frame(test, t):
    """run_frame of the cold IMC run, or None when it does not exist."""
    try:
        return run_frame(test, t, IMC_RUN)
    except FileNotFoundError:
        return None

def nice_ceiling(x):
    """The smallest round mass (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 x 10^k) above x."""
    e = np.floor(np.log10(x))
    for f in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if f * 10**e >= x:
            return f * 10**e


def mass_axis(ax, m_hi):
    ax.set_xscale("log")
    ax.set_xlim(M_LO, m_hi)
    decades = [10.0**k for k in range(int(np.log10(M_LO)), int(np.floor(np.log10(m_hi))) + 1)]
    ticks = sorted(set(decades + [m_hi]))
    if len(ticks) > 1 and ticks[-1] / ticks[-2] < 3:      # keep the end tick, drop a crowding decade label
        crowd = ticks[-2]
    else:
        crowd = None
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    fmt = lambda v, _: "" if crowd is not None and abs(v / crowd - 1) < 1e-9 else rf"${v:g}$"
    ax.xaxis.set_major_formatter(FuncFormatter(fmt))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=30))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Lagrangian mass $m$ [mg\,cm$^{-2}$]")
    ax.grid(which="major", alpha=0.22, lw=0.6)


def figure(test):
    # load everything first: unpickling a solver and importing the presets (FF.case_of) reset rcParams
    analytic_solver(test)
    FF.case_of(test)
    run_frame(test, TIMES[test])
    imc_frame(test, TIMES[test])
    with plt.rc_context(STYLE):
        _figure(test)


def _figure(test):
    t = TIMES[test]
    t0, mc, sim = run_frame(test, t)
    imc = imc_frame(test, t)
    s = analytic_solver(test)
    mf = float(s.heat_solver.ablated_mass(time=t0))
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t0))[0])
    m_hi = nice_ceiling(1.1 * ms * 1e3)                          # mg/cm^2: a round mass just beyond the shock
    grid = np.unique(np.concatenate((np.geomspace(M_LO * 1e-3, m_hi * 1e-3, 4000),
                                     np.linspace(0.97 * mf, 1.03 * mf, 400), np.linspace(0.995 * ms, 1.005 * ms, 200))))
    sol, _, _ = analytic_on_grid(test, t0, grid)

    qty = (("rho", r"density $\rho$ [g\,cm$^{-3}$]", 1.0, True),
           ("T", r"temperature $T$ [eV]", 1 / K_EV, False),
           ("u", r"velocity $u$ [km\,s$^{-1}$]", 1e-5, False),
           ("p", r"pressure $P$ [Mbar]", 1e-12, False))
    simkey = {"rho": "rho", "T": "T_material", "u": "u", "p": "p"}
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    for ax, (key, lab, sc, loglog) in zip(axes.ravel(), qty):
        ax.plot(grid * 1e3, sol[key] * sc, color=SOL_COLOR, lw=1.6, label="analytic", zorder=3)
        ax.plot(mc * 1e3, sim[simkey[key]] * sc, color=SIM_COLOR, lw=2.6, alpha=0.85, label="diffusion", zorder=2)
        if imc is not None:
            ax.plot(imc[1] * 1e3, imc[2][simkey[key]] * sc, color=IMC_COLOR, lw=1.3, label="IMC", zorder=4)
        mass_axis(ax, m_hi)
        if loglog:
            ax.set_yscale("log")
            vis = (mc * 1e3 >= M_LO) & (mc * 1e3 <= m_hi)
            vals = np.r_[sim["rho"][vis], sol["rho"][np.isfinite(sol["rho"])]]
            if imc is not None:
                vals = np.r_[vals, imc[2]["rho"][(imc[1] * 1e3 >= M_LO) & (imc[1] * 1e3 <= m_hi)]]
            vals = vals[vals > 0]
            lo = max(RHO_FLOOR, 10.0 ** np.floor(np.log10(vals.min())))
            ax.set_ylim(lo, 10.0 ** np.ceil(np.log10(vals.max() * 1.5)))
        else:                                                   # linear: fit what is inside the mass window
            vis = (mc * 1e3 >= M_LO) & (mc * 1e3 <= m_hi)
            vals = np.r_[sim[simkey[key]][vis], sol[key][np.isfinite(sol[key])]] * sc
            if imc is not None:
                vals = np.r_[vals, imc[2][simkey[key]][(imc[1] * 1e3 >= M_LO) & (imc[1] * 1e3 <= m_hi)] * sc]
            lo, hi = vals.min(), vals.max()
            pad = 0.05 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(lab)
    axes[0, 0].legend(loc="lower right", fontsize=12)
    fig.suptitle(LABEL[test] + rf" at $t = {t * 1e9:g}$ ns", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=2.0)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{test}_profiles_{t * 1e9:g}ns"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  wrote {stem}.png  (frame t = {t0 * 1e9:.4g} ns, m_s = {ms * 1e3:.4g} mg/cm^2, axis to {m_hi:g})")


def main(argv=None):
    tests = (argv if argv is not None else sys.argv[1:]) or list(TIMES)
    for test in tests:
        figure(test)


if __name__ == "__main__":
    main()
