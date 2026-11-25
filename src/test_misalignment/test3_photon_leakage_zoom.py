"""Study test3_photon_leakage: the paper-style figures (md/misalignment/08_photon_leakage.md § 2, § 5).

    uv run python -m test_misalignment.test3_photon_leakage_figures --only zoom profiles

zoom(): test3_shocked_zoom_profiles.{png,pdf} — 2x2 (rho, T / u, P), linear values over log y = m/m_s(t) from
0.8 m_f/m_s to 1, solver (thin black) vs 2T diffusion (chi = 1, cold start; colour = time, 0.1/0.5/2/5 ns);
test3_shocked_zoom_flux.{png,pdf} — the radiative flux F over linear y from 0 to 1.1 m_f/m_s.  zoom(times=(2e-9,))
writes the *_2ns versions.
profiles(t, run): test3_profiles_<t>ns.{png,pdf} — the whole domain at one time, density log-log, T, u, P semi-log x,
m from 0.01 to 2000 mg/cm^2.
The simulation is drawn on its own cells (no interpolation); m_f and m_s are the solver's.
"""
from __future__ import annotations

import logging

import numpy as np

logging.disable(logging.INFO)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

from test_misalignment import final_figures as FF
from test_misalignment import test3_photon_leakage_figures as G

TEST = "test3"
TIMES = (0.1e-9, 0.5e-9, 2e-9, 5e-9)
K_EV = 11604.5
C_LIGHT, A_RAD = 2.99792458e10, 7.5657e-15
CMAP = LinearSegmentedColormap.from_list("t", ["#f2a541", "#d1495b", "#6a3d9a", "#1f4e9c"])
SOL = dict(color="#111111", lw=1.0, zorder=3)
SIM_LW = 2.2
RUN = "cold_2T"
SIM_LABEL = r"2T diffusion, $\chi = 1$, cold start"


def colours():
    if len(TIMES) == 1:
        return {TIMES[0]: "#1f4e9c"}
    return {t: CMAP(i / (len(TIMES) - 1)) for i, t in enumerate(TIMES)}


def solver_profile(t, y):
    s = FF.solver(TEST)
    mf = float(s.heat_solver.ablated_mass(time=t))
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    res, _, _ = FF.solver_on_grid(TEST, t, y * ms)
    return res, mf, ms


def sim_profile(d, t, ms):
    k = int(np.argmin(np.abs(np.log(d["t"] / t))))
    n = int(d["ncell"][k])
    m = d["m"][k][:n].astype(float)
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    f = {q: np.asarray(d[s][k][:n], float) for q, s in
         (("rho", "rho"), ("p", "p"), ("u", "u"), ("T", "T_material"), ("Trad", "T_rad"))}
    return mc / ms, f, float(d["t"][k])


def flux(y, ms, prof, case):
    """F = -(c a g T^alpha / 3 rho^lambda) dT_r^4/dm [TW/cm^2], on the mid-points of y."""
    m = y * ms
    T, R, rho = prof["T"], prof.get("Trad", prof["T"]), prof["rho"]
    lT = 0.5 * (np.log(T[1:]) + np.log(T[:-1]))
    lr = 0.5 * (np.log(rho[1:]) + np.log(rho[:-1]))
    F = -C_LIGHT * A_RAD * case.g_Kelvin * np.exp(case.alpha * lT - case.lambda_ * lr) / 3.0 * np.diff(R**4) / np.diff(m)
    return 0.5 * (y[1:] + y[:-1]), F * 1e-19


def axes_style(ax, x0):
    ax.set_xscale("log")
    ax.set_xlim(x0, 1.0)
    ax.set_xlabel(r"$y = m / m_s(t)$")
    ax.grid(which="major", alpha=0.25, lw=0.6)
    ax.grid(which="minor", alpha=0.08, lw=0.5)


def legend(fig, cols, ncol=None):
    h = [Line2D([], [], color=cols[t], lw=SIM_LW, label=f"{SIM_LABEL}, {t * 1e9:g} ns") for t in TIMES]
    h += [Line2D([], [], **{k: v for k, v in SOL.items() if k != "zorder"},
                 label="semi-analytic solution" + (" (each time)" if len(TIMES) > 1 else f", {TIMES[0] * 1e9:g} ns"))]
    if ncol:    # two rows: the times, then the two sources
        h = h[:len(TIMES)] + h[len(TIMES):]
        fig.legend(handles=h, loc="lower center", ncol=ncol, frameon=False, fontsize=9.5)
        return
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=10.5)


DEFAULT_TIMES = TIMES


def zoom(times=None):
    """2x2 shocked-region profiles and the flux F over y; times=(2e-9,) writes the *_2ns versions."""
    global TIMES
    TIMES = tuple(times) if times else DEFAULT_TIMES
    suffix = "" if TIMES == DEFAULT_TIMES else "_" + "_".join(f"{t * 1e9:g}ns" for t in TIMES)
    runs = G.load()
    d = runs[RUN]
    case = FF.case_of(TEST)
    cols = colours()
    s = FF.solver(TEST)
    ratio = float(s.heat_solver.ablated_mass(time=1e-9)) / float(np.ravel(s.shock_solver.shocked_mass(time=1e-9))[0])
    x0 = 0.8 * ratio                       # m_f/m_s ~ t^(-1/576): the same at every time shown
    Y = np.unique(np.concatenate((np.geomspace(0.5 * x0, 1.0, 3000), np.linspace(0.95 * ratio, 1.05 * ratio, 800))))
    Y = Y[Y < 0.9995]

    # ---- profiles
    qty = (("rho", r"density $\rho$ [g cm$^{-3}$]", 1.0), ("T", r"temperature $T$ [eV]", 1 / K_EV),
           ("u", r"velocity $u$ [km s$^{-1}$]", 1e-5), ("p", r"pressure $P$ [Mbar]", 1e-12))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    for ax, (key, lab, sc) in zip(axes.ravel(), qty):
        for t in TIMES:
            sol, mf, ms = solver_profile(t, Y)
            ax.plot(Y, sol[key] * sc, **SOL)
            y, f, _ = sim_profile(d, t, ms)
            ok = (y >= 0.6 * x0) & (y <= 1.0)
            ax.plot(y[ok], f[key][ok] * sc, color=cols[t], lw=SIM_LW, zorder=2)
        axes_style(ax, x0)
        ax.set_ylabel(lab)
    # linear ranges set by the shocked region (the ablated plasma at y < m_f/m_s is far off-scale for rho and u)
    sh = lambda arr, yy: arr[(yy > 1.3 * ratio) & (yy < 0.97)]
    for ax, (key, _, sc) in zip(axes.ravel(), qty):
        vals = []
        for t in TIMES:
            sol, mf, ms = solver_profile(t, Y)
            vals.append(sh(sol[key] * sc, Y))
            y, f, _ = sim_profile(d, t, ms)
            vals.append(sh(f[key] * sc, y))
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        lo, hi = (0.0, 1.08 * v.max()) if key != "u" else (min(0.0, v.min()) * 1.1, 1.15 * v.max())
        if key == "T":
            hi = 1.25 * v.max()
        ax.set_ylim(lo, hi)
    fig.suptitle(r"Test 3 (Au, $\omega = +1/2$): the shocked region, semi-analytic solution vs 2T diffusion "
                 r"($\chi = 1$, cold start)" + (f", t = {TIMES[0] * 1e9:g} ns" if len(TIMES) == 1 else ""), fontsize=13)
    legend(fig, cols)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(G.FIG / f"test3_shocked_zoom_profiles{suffix}.{ext}", dpi=170)
    plt.close(fig)

    # ---- flux: linear y = m/m_s from 0 to 1.1 m_f/m_s (F = 0 beyond)
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    Yf = np.linspace(1e-4 * ratio, 1.1 * ratio, 2500)
    fmax = 0.0
    for t in TIMES:
        sol, mf, ms = solver_profile(t, Yf)
        ys, Fs = flux(Yf, ms, sol, case)
        ax.plot(ys, Fs, **SOL)
        y, f, _ = sim_profile(d, t, ms)
        ok = y <= 1.2 * ratio
        yf, F = flux(y[ok], ms, {k: v[ok] for k, v in f.items()}, case)
        ax.plot(yf, F, color=cols[t], lw=SIM_LW, zorder=2)
        fmax = max(fmax, np.nanmax(Fs), np.nanmax(F))
    ax.set_xlim(0, 1.1 * ratio)
    ax.set_xlabel(r"$y = m / m_s(t)$")
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_ylim(-0.02 * fmax, 1.05 * fmax)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.axvline(ratio, color="0.55", lw=0.7)
    ax.text(ratio * 0.985, 0.95 * fmax, r"$m_f/m_s$", color="0.3", fontsize=10.5, ha="right")
    ax.set_ylabel(r"radiative heat flux $F$ [TW cm$^{-2}$]")
    ax.set_title(r"Test 3: radiative heat flux $F = -\frac{c}{3\sigma_R}\,\partial_x (a T_r^4)$ in the ablated layer "
                 r"($F = 0$ beyond $m_f$)", fontsize=11.5)
    legend(fig, cols, ncol=3)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(G.FIG / f"test3_shocked_zoom_flux{suffix}.{ext}", dpi=170)
    plt.close(fig)
    print("  wrote", G.FIG / f"test3_shocked_zoom_profiles{suffix}.png", G.FIG / f"test3_shocked_zoom_flux{suffix}.png")


# ------------------------------------------------------------------ whole domain at one time
M_LO, M_HI = 1e-2, 2000.0                 # mg/cm^2
SIM_COLOR, SOL_COLOR = "#1f5fa8", "#111111"

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11.5, "axes.linewidth": 0.9,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.major.size": 5, "xtick.minor.size": 2.5, "ytick.major.size": 5, "ytick.minor.size": 2.5,
                     "legend.frameon": False})


def mass_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(M_LO, M_HI)
    ticks = [1e-2, 1e-1, 1, 10, 100, 1000, 2000]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "" if abs(v - 1000) < 1 else
                                               {1e-2: "0.01", 1e-1: "0.1"}.get(v, f"{v:g}")))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Lagrangian mass $m$ [mg cm$^{-2}$]")
    ax.grid(which="major", alpha=0.22, lw=0.6)


def profiles(t=5e-8, run="cold_2T"):
    """The whole domain at time t: density log-log, T, u, P semi-log x."""
    d = G.load()[run]
    k = int(np.argmin(np.abs(np.log(d["t"] / t))))
    n = int(d["ncell"][k])
    m = d["m"][k][:n].astype(float)
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    sim = {q: np.asarray(d[s][k][:n], float) for q, s in (("rho", "rho"), ("p", "p"), ("u", "u"), ("T", "T_material"))}
    s = FF.solver(TEST)
    mf = float(s.heat_solver.ablated_mass(time=t))
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    grid = np.unique(np.concatenate((np.geomspace(M_LO * 1e-3, M_HI * 1e-3, 4000),
                                     np.linspace(0.97 * mf, 1.03 * mf, 400), np.linspace(0.995 * ms, 1.005 * ms, 200))))
    sol, _, _ = FF.solver_on_grid(TEST, t, grid)

    qty = (("rho", r"density $\rho$ [g cm$^{-3}$]", 1.0, True),
           ("T", r"temperature $T$ [eV]", 1 / K_EV, False),
           ("u", r"velocity $u$ [km s$^{-1}$]", 1e-5, False),
           ("p", r"pressure $P$ [Mbar]", 1e-12, False))
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    for ax, (key, lab, sc, loglog) in zip(axes.ravel(), qty):
        ax.plot(grid * 1e3, sol[key] * sc, color=SOL_COLOR, lw=1.6, label="semi-analytic solution", zorder=3)
        ax.plot(mc * 1e3, sim[key] * sc, color=SIM_COLOR, lw=2.6, alpha=0.85,
                label=r"2T diffusion, $\chi = 1$, cold start", zorder=2)
        mass_axis(ax)
        if loglog:
            ax.set_yscale("log")
            ax.set_ylim(bottom=1e-4)
        ax.set_ylabel(lab)
        for mm, name in ((mf, r"$m_f$"), (ms, r"$m_s$")):
            ax.axvline(mm * 1e3, color="0.6", lw=0.7, zorder=1)
        for mm, name in ((mf, r"$m_f$"), (ms, r"$m_s$")):
            ax.text(mm * 1e3, 1.012, name, transform=ax.get_xaxis_transform(), color="0.3", fontsize=10.5,
                    va="bottom", ha="center")
    axes[0, 0].legend(loc="lower right", fontsize=10.5)
    lab = "cold start" if run.startswith("cold") else "relay start"
    fig.suptitle(rf"Test 3 (Au, $\omega = +1/2$) at $t = {t * 1e9:g}$ ns: semi-analytic solution vs 2T diffusion "
                 rf"($\chi = 1$, {lab})", fontsize=13.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.2)
    tag = f"{t * 1e9:g}ns" + ("" if run == "cold_2T" else f"_{run}")
    for ext in ("png", "pdf"):
        fig.savefig(G.FIG / f"test3_profiles_{tag}.{ext}", dpi=180)
    plt.close(fig)
    print("  wrote", G.FIG / f"test3_profiles_{tag}.png")
