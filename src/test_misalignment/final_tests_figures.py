"""Paper figures: each test's profiles at one time, semi-analytic solution vs 2T diffusion (chi = 1, cold start).

    uv run python -m test_misalignment.final_tests_figures [test1 test2 ...]

results/final_tests/<test>_profiles_<t>ns.{png,pdf}: 2x2 panels, density on log-log, temperature, velocity and
pressure on semi-log x, over the Lagrangian mass from 0.01 mg/cm^2 to a round mass beyond the shock.  Labels are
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
M_LO = 1e-2                                          # mg/cm^2
SIM_COLOR, SOL_COLOR = "#1f5fa8", "#111111"
TIMES = {"test1": 2e-9, "test2": 2e-9, "test3": 5e-8, "test4": 5e-8, "test5": 5e-8, "test6": 5e-8}
LABEL = {"test1": r"Test 1 (Au, $\omega = 0$)", "test2": r"Test 2 (Au, $\omega = 0$)",
         "test3": r"Test 3 (Au, $\omega = 1/2$)", "test4": r"Test 4 (Au, $\omega = -1/2$)",
         "test5": r"Test 5 (Cu, $\omega = 0$)", "test6": r"Test 6 (Al, $\omega = 0$)"}

STYLE = dict({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                     "text.latex.preamble": r"\usepackage{amsmath}", "font.size": 12, "axes.linewidth": 0.9,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.major.size": 5, "xtick.minor.size": 2.5, "ytick.major.size": 5, "ytick.minor.size": 2.5,
                     "legend.frameon": False})


def run_frame(test, t):
    """(t, cell-centre mass [g/cm^2], rho, p, u, T) of the test's cold 2T run nearest t."""
    if test == "test3":
        d = dict(np.load(F.REPO / "results" / "misalignment" / "test3_photon_leakage" / "runs" / "long_cold_2T.npz"))
        k = int(np.argmin(np.abs(np.log(d["t"] / t))))
        n = int(d["ncell"][k])
        m = d["m"][k][:n].astype(float)
        q = {s: np.asarray(d[s][k][:n], float) for s in ("rho", "p", "u", "T_material")}
        t0 = float(d["t"][k])
    else:
        d = dict(np.load(F.run_path(test, "cold_2T")))
        t0, m, rho, p, u, T, _ = FF.frame(d, t)
        m = np.asarray(m, float)
        q = dict(rho=np.asarray(rho, float), p=np.asarray(p, float), u=np.asarray(u, float), T_material=np.asarray(T, float))
    if abs(np.log(t0 / t)) > 0.01:
        raise ValueError(f"{test}: nearest frame {t0:.4g} s is not {t:.4g} s")
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    return t0, mc, q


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
    with plt.rc_context(STYLE):      # set here: loading a solver pickle imports modules that reset rcParams
        _figure(test)


def _figure(test):
    t = TIMES[test]
    t0, mc, sim = run_frame(test, t)
    s = FF.solver(test)
    mf = float(s.heat_solver.ablated_mass(time=t0))
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t0))[0])
    m_hi = nice_ceiling(1.1 * ms * 1e3)                          # mg/cm^2: a round mass just beyond the shock
    grid = np.unique(np.concatenate((np.geomspace(M_LO * 1e-3, m_hi * 1e-3, 4000),
                                     np.linspace(0.97 * mf, 1.03 * mf, 400), np.linspace(0.995 * ms, 1.005 * ms, 200))))
    sol, _, _ = FF.solver_on_grid(test, t0, grid)

    qty = (("rho", r"density $\rho$ [g\,cm$^{-3}$]", 1.0, True),
           ("T", r"temperature $T$ [eV]", 1 / K_EV, False),
           ("u", r"velocity $u$ [km\,s$^{-1}$]", 1e-5, False),
           ("p", r"pressure $P$ [Mbar]", 1e-12, False))
    simkey = {"rho": "rho", "T": "T_material", "u": "u", "p": "p"}
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    for ax, (key, lab, sc, loglog) in zip(axes.ravel(), qty):
        ax.plot(grid * 1e3, sol[key] * sc, color=SOL_COLOR, lw=1.6, label="analytic", zorder=3)
        ax.plot(mc * 1e3, sim[simkey[key]] * sc, color=SIM_COLOR, lw=2.6, alpha=0.85, label="diffusion", zorder=2)
        mass_axis(ax, m_hi)
        if loglog:
            ax.set_yscale("log")
            vis = (mc * 1e3 >= M_LO) & (mc * 1e3 <= m_hi)
            vals = np.r_[sim["rho"][vis], sol["rho"][np.isfinite(sol["rho"])]]
            vals = vals[vals > 0]
            lo = max(1e-4, 10.0 ** np.floor(np.log10(vals.min())))
            ax.set_ylim(lo, 10.0 ** np.ceil(np.log10(vals.max() * 1.5)))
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
