"""Paper figures: each test's profiles at one time, semi-analytic solution vs 2T diffusion (chi = 1, cold start).

    uv run python -m test_misalignment.final_tests_figures [test1 test2 ...] [--paper]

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
import os, sys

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
SN_RUN = "sn8"                                       # cold-start deterministic S_8 transport (src/sn), paper mode
SN_TESTS = ("test1", "test2", "test3", "test4", "test5", "test6")  # Test 3: run_frame picks long_cold_sn8_keepab (ablated cells never merged)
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
    heat solver are replaced by the table's, S0 is its surface limit, and the shock is re-driven with the new front
    pressure (menahem_new.separatrix_install)."""
    from menahem_new.separatrix_install import install, redrive_shock
    if test in _ANALYTIC:
        return _ANALYTIC[test]
    s = tight_solver(test)
    path = SOLVER_CACHE / f"separatrix_{FF.SOLVER_PKL[test]}.npz"
    if path.exists():
        install(s.heat_solver, path)
        redrive_shock(s)
    _ANALYTIC[test] = s
    return s


_ANALYTIC = {}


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


def test3_run(physics, t):
    """The Test 3 run file for this physics: the ablated layer never merged (_keepab: cells inside 1.5 m_f(50 ns)) when
    it exists.  The merged IMC run's front runs ahead after 2 ns (teleportation in thick merged cells),
    md/misalignment/08_photon_leakage.md.  IMC after 40 ns: _keepab_ic, the average of two continuations with
    implicit capture and a per-cell census comb (test3_imc_highstats.py --low-noise), else _keepab_hi (20 x more source
    packets, analog: one packet makes a pressure peak at 50 ns).  The original run's noise is ~7% in the shocked pressure."""
    runs = F.REPO / "results" / "misalignment" / "test3_photon_leakage" / "runs"
    if F.paper_run(physics) != physics:                 # transport: the runs with B_bath x 1.066
        return runs / f"long_cold_{physics}_keepab_milne{'_ic' if physics == 'imc1' and t > 4.01e-8 else ''}.npz"
    names = [f"long_cold_{physics}_keepab.npz", f"long_cold_{physics}.npz"]
    if t > 4.01e-8:
        names = [f"long_cold_{physics}_keepab_ic.npz", f"long_cold_{physics}_keepab_hi.npz"] + names
    return next((runs / n for n in names if (runs / n).exists()), runs / names[-1])


def run_frame(test, t, physics="2T"):
    """(t, cell-centre mass [g/cm^2], rho, p, u, T) of the test's cold run (physics 2T or imc1) nearest t."""
    if test == "test3":
        d = dict(np.load(test3_run(physics, t)))
        k = int(np.argmin(np.abs(np.log(d["t"] / t))))
        n = int(d["ncell"][k])
        m = d["m"][k][:n].astype(float)
        q = {s: np.asarray(d[s][k][:n], float) for s in ("rho", "p", "u", "T_material")}
        t0 = float(d["t"][k])
    else:
        d = dict(np.load(F.run_path(test, f"cold_{F.paper_run(physics)}")))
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

def sn_frame(test, t):
    """run_frame of the cold S_N run, or None when it does not exist."""
    try:
        return run_frame(test, t, SN_RUN)
    except (FileNotFoundError, KeyError):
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
    tex = plt.rcParams["text.usetex"]                 # PoF paper style: plain sans-serif tick labels
    fmt = lambda v, _: "" if crowd is not None and abs(v / crowd - 1) < 1e-9 else (rf"${v:g}$" if tex else f"{v:g}")
    ax.xaxis.set_major_formatter(FuncFormatter(fmt))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=30))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Lagrangian mass $m$ [mg\,cm$^{-2}$]")
    ax.grid(which="major", alpha=0.22, lw=0.6)


PAPER_STYLE = {"font.size": 15, "axes.labelsize": 19, "xtick.labelsize": 15, "ytick.labelsize": 15,
               "legend.fontsize": 16}
PAPER_OUT = OUT / "paper"                           # untitled, larger labels: figs/Test<N>_profiles_sim.pdf
IMC_LW = 2.5                                        # paper mode: IMC solid, slightly wider, so that it shows behind the dashes
DASH_LW, DASH_ON, DASH_OFF = 1.7, 9.4, 12.7         # paper mode: every other curve dashed, one pattern [points]


def plot_dashed(ax, m, q, k, **kw):
    """Draw q(m) dashed, with the pattern of the k-th curve (0, 1, 2) shifted by k/3 of the period: where the curves
    coincide their dashes lie side by side, so none of them hides the others.

    The pattern starts at the left edge of the axis and is measured along the running median of the curve, not along
    the curve itself: matplotlib's own dashes follow every zigzag, so the cell-to-cell ripple of the S_N pressure
    would fill the gaps and the curve would look solid.  The data drawn are the raw data.  Call it after the axis
    limits and the layout are final (the pattern is laid out in points on the page)."""
    from scipy.ndimage import median_filter
    lo, hi = ax.get_xlim()
    ok = np.isfinite(q) & (m > 0)
    m, q = m[ok], q[ok]
    i0, i1 = max(np.searchsorted(m, lo) - 1, 0), min(np.searchsorted(m, hi) + 1, m.size)
    m, q = m[i0:i1], q[i0:i1]
    to_pt = 72.0 / ax.figure.dpi
    x, y = ax.transData.transform(np.c_[m, q]).T * to_pt                        # points on the page
    ys = median_filter(y, size=15, mode="nearest")
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(ys)))]
    s -= np.interp(ax.transData.transform((lo, q[0]))[0] * to_pt, x, s)         # s = 0 at the left edge
    period = DASH_ON + DASH_OFF
    start = np.arange(np.floor(s[0] / period) - 1, np.ceil(s[-1] / period) + 1) * period + k * period / 3
    xs, qs = [], []
    for a in start:
        a, b = max(a, s[0]), min(a + DASH_ON, s[-1])
        if b <= a:
            continue
        inside = (s > a) & (s < b)
        xs += [np.interp(a, s, x), *x[inside], np.interp(b, s, x), np.nan]
        qs += [np.interp(a, s, y), *y[inside], np.interp(b, s, y), np.nan]
    xy = ax.transData.inverted().transform(np.c_[xs, qs] / to_pt)
    ax.plot(xy[:, 0], xy[:, 1], ls="-", solid_capstyle="butt", lw=DASH_LW, **kw)


def figure(test, paper=False):
    # load everything first: unpickling a solver and importing the presets (FF.case_of) reset rcParams
    analytic_solver(test)
    FF.case_of(test)
    run_frame(test, TIMES[test])
    imc_frame(test, TIMES[test])
    sn_frame(test, TIMES[test])
    import paper_style as ps                       # src/paper_style.py: the figure style of the published PoF papers
    with plt.rc_context(ps.RC if paper else STYLE):
        _figure(test, paper)


def _figure(test, paper=False):
    t = TIMES[test]
    t0, mc, sim = run_frame(test, t)
    imc = imc_frame(test, t)
    sn = sn_frame(test, t) if paper and test in SN_TESTS else None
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
    if paper:                                      # PoF style: symbol and roman unit only
        import paper_style as ps
        qty = (("rho", ps.lab(r"\rho", "g/cm^3"), 1.0, True), ("T", ps.lab("T", "eV"), 1 / K_EV, False),
               ("u", ps.lab("u", "km/s"), 1e-5, False), ("p", ps.lab("p", "Mbar"), 1e-12, False))
    simkey = {"rho": "rho", "T": "T_material", "u": "u", "p": "p"}
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8) if paper else (12.8, 9.2))
    for ax, (key, lab, sc, loglog) in zip(axes.ravel(), qty):
        if paper:      # IMC solid, all other curves dashed (drawn below, once the layout is final)
            if imc is not None:
                ax.plot(imc[1] * 1e3, imc[2][simkey[key]] * sc, color="black", ls="-", lw=IMC_LW, zorder=2)
        else:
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
    if paper:
        import paper_style as ps
        for ax in axes.ravel():
            ax.set_xlabel(ps.lab("m", "mg/cm^2"))
        from matplotlib.lines import Line2D
        curves = [("Transport $S_N$", "blue", 2, 3.5, sn), ("Diffusion", "#00cc00", 1, 3, (t0, mc, sim)),
                  ("Analytic", "red", 0, 4, (t0, grid, {simkey[q]: sol[q] for q in simkey}))]
        curves = [c for c in curves if c[4] is not None]
        handles = [Line2D([], [], color=c, lw=DASH_LW, ls=(0, (DASH_ON / DASH_LW, DASH_OFF / DASH_LW)), label=name)
                   for name, c, *_ in curves]
        if imc is not None:
            handles.insert(0, Line2D([], [], color="black", lw=IMC_LW, label="Transport IMC"))
        axes[0, 0].legend(handles=handles, loc="upper left",                    # samples: two whole dashes
                          handlelength=(2 * DASH_ON + DASH_OFF) / plt.rcParams["legend.fontsize"])
        if os.environ.get("NO_TITLES", "0") != "1":
            fig.suptitle(ps.title(f"Test {test[-1]}"), fontsize=18, y=1.0)
        fig.tight_layout(h_pad=1.6, w_pad=1.6)
        for ax, (key, _, sc, _) in zip(axes.ravel(), qty):
            limits = ax.get_xlim(), ax.get_ylim()
            for _, color, k, z, (_, m, q) in curves:
                plot_dashed(ax, m * 1e3, q[simkey[key]] * sc, k, color=color, zorder=z)
            ax.set(xlim=limits[0], ylim=limits[1])
        PAPER_OUT.mkdir(parents=True, exist_ok=True)
        stem = PAPER_OUT / f"Test{test[-1]}_profiles_sim"
    else:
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
    args = list(argv if argv is not None else sys.argv[1:])
    paper = "--paper" in args
    tests = [a for a in args if a != "--paper"] or list(TIMES)
    for test in tests:
        figure(test, paper=paper)


if __name__ == "__main__":
    main()
