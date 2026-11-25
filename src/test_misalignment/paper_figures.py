"""Figures of the paper (results/final/paper/*.pdf), drawn from the cached final runs.

    uv run python -m test_misalignment.paper_figures [coupling patch memory tests convergence]
"""
from __future__ import annotations

import argparse
import os
import logging
import pickle
from dataclasses import replace

import numpy as np

logging.disable(logging.INFO)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rad_hydro_sim.verification import imc_vs_diffusion as ivd
from test_misalignment import final_figures as FF
from test_misalignment import final_results as F

OUT = F.REPO / "results" / "final" / "paper"
K = ivd.K_PER_HEV
TESTS = ("test1", "test2", "test3", "test4", "test5", "test6")
NAME = {"test1": "Test 1", "test2": "Test 2", "test3": "Test 3", "test4": "Test 4", "test5": "Test 5", "test6": "Test 6"}
COL = {"test1": "#2a78d6", "test2": "#1baf7a", "test3": "#eda100", "test4": "#e34948", "test5": "#6250d6",
       "test6": "#eb6834"}
MK = {"test1": "o", "test2": "s", "test3": "^", "test4": "v", "test5": "D", "test6": "P"}
W1, W2 = 3.37, 7.0          # Physics of Fluids column and page widths [in]


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                         "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                         "lines.linewidth": 1.2, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  wrote   {OUT.relative_to(F.REPO)}/{name}.pdf")


def solver(test):
    return FF.solver(test)


def case(test):
    return FF.case_of(test)


# --------------------------------------------------------------------------- coupling on the solution
def coupling(test, t, n=300):
    """Median and surface t/t_eq over the hot plasma (T > T_s/2) of the solution, and the optical depth
    of that plasma: t_eq = rho c_v / (4 a T^3 c sigma_abs), the matter's relaxation time to T_rad."""
    from rad_hydro_sim.simulation.radiation_step import a_Kelvin, c as c_light
    s, cs = solver(test), case(test)
    mf = float(s.heat_solver.ablated_mass(time=t))
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    m = np.concatenate((np.geomspace(2e-3 * mf, 0.9999 * mf, n), np.geomspace(1.01 * mf, 0.9 * ms, 5)))
    sol = s.solve(mass=m, time=t)
    rho, T = np.asarray(sol["density"])[:n], np.asarray(sol["temperature"])[:n]
    hot = T > 0.5 * T[0]
    cv = cs.beta_Rosen * cs.f_Kelvin * T**(cs.beta_Rosen - 1) * rho**(-cs.mu)
    sig = cs.chi * rho**(1 + cs.lambda_) / (cs.g_Kelvin * T**cs.alpha)
    teq = rho * cv / (4 * a_Kelvin * T**3 * c_light * sig)
    kap = sig / rho
    mm = m[:n]
    tau = float(np.trapz(kap[hot], mm[hot]))
    return float(np.median(t / teq[hot])), float(t / teq[0]), tau, mf / ms


def patch_indicator(test, t):
    """Pi = p_shock(m_f) / p_f: the shock solution's own pressure at the cut, over the piston's."""
    s = solver(test)
    hs, ps = s.heat_solver, s.shock_solver
    mf = float(hs.ablated_mass(time=t))
    ms = float(np.ravel(ps.shocked_mass(time=t))[0])
    m = np.array([mf, mf + 0.25 * (ms - mf), mf + 0.5 * (ms - mf), mf + 0.75 * (ms - mf)])
    sol = ps.solve(mass=m, time=t)
    p0 = hs.Pf * hs.A**hs.a3 * hs.B**hs.b3
    return float(np.asarray(sol["pressure"])[0] / (p0 * t**hs.c3)), mf / ms


def fig_coupling():
    """t/t_eq and the optical depth on the solution; the gold tests share their heat wave (omega does not
    enter it in mass coordinates), so Tests 1, 3 and 4 are one curve."""
    times = np.geomspace(1e-12, 1e-6, 48)
    groups = (("test1", "Au, $\\tau=0$ (Tests 1, 3, 4)"), ("test2", "Au, $\\tau=158/1285$ (Test 2)"),
              ("test5", "Cu (Test 5)"), ("test6", "Al (Test 6)"))
    seeds = {"test1": (1e-10, 3e-10), "test2": (2e-10,), "test5": (1.5e-9,), "test6": (2e-9,)}
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.45))
    for test, lab in groups:
        rows = []
        for t in times:
            try:
                rows.append((t, *coupling(test, t)))
            except Exception:
                pass
        r = np.array(rows)
        ax[0].plot(r[:, 0] * 1e9, r[:, 1], color=COL[test], label=lab)
        ax[0].plot(r[:, 0] * 1e9, r[:, 2], color=COL[test], ls=":", lw=0.9)
        ax[1].plot(r[:, 0] * 1e9, r[:, 3], color=COL[test], label=lab)
        for t0 in seeds[test]:
            ax[0].plot(t0 * 1e9, np.exp(np.interp(np.log(t0), np.log(r[:, 0]), np.log(r[:, 1]))), "o",
                       color=COL[test], ms=3.5, mec="k", mew=0.4, zorder=5)
    for a in ax:
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel(r"$t$ [ns]")
        a.set_xlim(1e-3, 1e3)
        a.axvline(2.0, color="#999", lw=0.6, ls="--")
        a.axhline(1.0, color="#555", lw=0.6)
    ax[0].axhspan(1e-3, 7, color="#000", alpha=0.05, lw=0)
    ax[0].set_ylim(1e-2, 1e4)
    ax[0].set_ylabel(r"$t/t_{\rm eq}$ on the self-similar solution")
    ax[1].set_ylim(1e-1, 3e2)
    ax[1].set_ylabel(r"optical depth of the hot plasma")
    ax[0].legend(frameon=False, loc="upper left", fontsize=6.5)
    for i, a in enumerate(ax):
        a.text(0.90, 0.08, f"({'ab'[i]})", transform=a.transAxes)
    fig.tight_layout()
    save(fig, "coupling")


# --------------------------------------------------------------------------- the patch
EQ_RUNS = {"test1": "cold_chi1000", "test2": "cold_chi1000", "test3": "cold_chi1000", "test4": "cold_chi1000",
           "test5": "cold_chi1000", "test6": "cold_chi1000"}


def run_series(test, name):
    d = FF._load_npz(F.run_path(test, name))
    return d


def front_ratio(test, d, t):
    s = solver(test)
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    v = np.interp(np.log(t), np.log(np.maximum(d["series_t"][1:], 1e-30)), d["m_shock"][1:])
    return v / ms


def entropy_median(test, d, t, g):
    s = solver(test)
    ps, hs = s.shock_solver, s.heat_solver
    t0, m, rho, p, u, T, _ = FF.frame(d, t)
    if abs(np.log(t0 / t)) > 0.03:
        return np.nan
    mf = float(hs.ablated_mass(time=t0))
    ms = float(np.ravel(ps.shocked_mass(time=t0))[0])
    ms_run = np.interp(np.log(t0), np.log(np.maximum(d["series_t"][1:], 1e-30)), d["m_shock"][1:])
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    sh = (mc > 1.5 * mf) & (mc < 0.97 * min(ms, ms_run))
    # only the matter shocked after 1 ns: the start-up imprint is excluded
    ref = ps.solve(mass=np.asarray(mc[sh], float), time=t0)
    a = (p[sh] / rho[sh]**g) / (ref["pressure"] / ref["density"]**g)
    return float(np.median(a))


def fig_patch():
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4))
    for test in TESTS:
        # The long runs (cold_chi1000_L*) use coarser shocked-region cells and are not yet mesh-converged:
        # at the same Pi they give a larger entropy deficit than the standard runs (Test 4), so the paper
        # figure uses the standard runs only. Set PATCH_LONG=1 to include them.
        longs = [n for n in (F.SPECS.get(test).runs if test in F.SPECS else ()) if n.startswith("cold_chi1000_L")]
        names = [EQ_RUNS[test]] + (longs if os.environ.get("PATCH_LONG") else [])
        g = FF.gamma(test)
        P, err_s, err_a, mfms = [], [], [], []
        for name in names:
            d = run_series(test, name)
            if d is None:
                continue
            tt = d["series_t"]
            for t in np.geomspace(max(0.5e-9, tt[1]), tt[-1], 14):
                Pi, q = patch_indicator(test, t)
                P.append(Pi)
                mfms.append(q)
                err_s.append(front_ratio(test, d, t))
                err_a.append(entropy_median(test, d, t, g))
        if not P:
            continue
        o = np.argsort(mfms)
        P, err_s, err_a, mfms = (np.asarray(x)[o] for x in (P, err_s, err_a, mfms))
        z = 6 if test == "test1" else 3
        ax[0].plot(mfms, P - 1, MK[test], color=COL[test], ms=3, label=NAME[test], zorder=z)
        ax[1].plot(P - 1, 1 - err_s, MK[test], color=COL[test], ms=3, zorder=z)
        ax[2].plot(P - 1, 1 - err_a, MK[test], color=COL[test], ms=3, zorder=z)
    x = np.geomspace(1e-3, 0.5, 50)
    ax[2].plot(x, 1 - 1 / (1 + x), color="#555", lw=0.8, ls="--", label=r"$1 - 1/\Pi$")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"$m_f/m_s$")
    ax[0].set_ylabel(r"$\Pi - 1$, $\Pi = p_{\rm sh}(m_f)/p_f$")
    ax[0].set_ylim(1e-5, 1)
    ax[0].set_xlim(2e-3, 1)
    for a, lab in zip(ax[1:], (r"shock lag $1 - m_s^{\rm sim}/m_s$", r"entropy deficit, shocked matter")):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel(r"$\Pi - 1$")
        a.set_ylabel(lab)
        a.set_xlim(1e-3, 0.5)
        a.set_ylim(1e-3, 0.5)
        a.plot([1e-3, 0.5], [1e-3, 0.5], color="#bbb", lw=0.6)
    ax[0].legend(frameon=False, fontsize=6.5, numpoints=1, loc="lower right")
    ax[2].legend(frameon=False, fontsize=6.5, loc="lower right")
    for i, a in enumerate(ax):
        a.text(0.04, 0.92, f"({'abc'[i]})", transform=a.transAxes)
    fig.tight_layout()
    save(fig, "patch")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("figs", nargs="*", default=["coupling", "patch"])
    a = ap.parse_args(argv)
    style()
    for f in a.figs:
        if f.startswith("test"):
            fig_test(f)
        elif f.startswith("profiles_"):
            fig_profiles(f.split("_")[1])
        elif f.startswith("tracers_"):
            fig_tracers(f.split("_")[1])
        else:
            globals()[f"fig_{f}"]()



# --------------------------------------------------------------------------- entropy memory (Test 3)
def shock_time_of_mass(test, m):
    """t_s(m): the time the solution's shock passed the mass m (m_s is a power law of t)."""
    s = solver(test)
    t1, t2 = 1e-9, 2e-9
    m1 = float(np.ravel(s.shock_solver.shocked_mass(time=t1))[0])
    m2 = float(np.ravel(s.shock_solver.shocked_mass(time=t2))[0])
    k = np.log(m2 / m1) / np.log(t2 / t1)
    return t1 * (np.asarray(m) / m1) ** (1.0 / k)


def fig_memory():
    test = "test3"
    s = solver(test)
    hs, ps = s.heat_solver, s.shock_solver
    p0 = hs.Pf * hs.A**hs.a3 * hs.B**hs.b3
    g = FF.gamma(test)
    runs = (("cold_2T", r"2T diffusion, $\chi=1$", "#2a78d6", "-"),
            ("cold_imc", "IMC (3 seeds)", "#eb6834", "-"),
            ("cold_chi1000", r"2T diffusion, $\chi=1000$", "#6250d6", "--"),
            ("relay_imc", "IMC, relay at 0.1 ns", "#1baf7a", "-"),
            ("seeded_imc", "IMC, analytic start at 0.1 ns", "#888888", ":"))
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.6))
    for key, lab, col, ls in runs:
        names = [key] if not key.endswith("imc") else [f"{key}{k}" for k in range(1, 6)]
        ds = [FF._load_npz(F.run_path(test, n)) for n in names]
        ds = [d for d in ds if d is not None]
        if not ds:
            continue
        # (a) front pressure on the dense side over the solution's
        t = ds[0]["series_t"][1:]
        ok = t > 1e-14
        pd = np.nanmean([np.interp(t[ok], d["series_t"][1:], d["p_dense"][1:]) for d in ds], axis=0)
        w = max(1, ok.sum() // 300)
        tt = t[ok][::w]
        ax[0].plot(tt * 1e9, (pd[::w]) / (p0 * tt**hs.c3), color=col, ls=ls, lw=1.0, label=lab)
        # (b) entropy at 2 ns over the solution's, against the shocking time
        f = FF.mean_frame(ds, 2e-9, np.geomspace(1.6e-3, 0.28, 500))
        if f is None:
            continue
        mgrid = np.geomspace(1.6e-3, 0.28, 500)
        ref = ps.solve(mass=mgrid, time=f["t"])
        A = (f["p"] / f["rho"]**g) / (np.asarray(ref["pressure"]) / np.asarray(ref["density"])**g)
        ts = shock_time_of_mass(test, mgrid)
        ax[1].plot(ts * 1e9, A, color=col, ls=ls, lw=1.0)
        ax[2].plot(mgrid * 1e3, f["rho"] / np.asarray(ref["density"]), color=col, ls=ls, lw=1.0)
    ax[0].set_xscale("log")
    ax[0].set_xlim(1e-4, 2)
    ax[0].set_ylim(0.7, 1.3)
    ax[0].set_xlabel(r"$t$ [ns]")
    ax[0].set_ylabel(r"$p_{\rm abl}/p_f$")
    ax[1].set_xscale("log")
    ax[1].set_xlim(1e-4, 2)
    ax[1].set_ylim(0.7, 1.3)
    ax[1].set_xlabel(r"shocking time $t_s(m)$ [ns]")
    ax[1].set_ylabel(r"$(p/\rho^\gamma)/(p/\rho^\gamma)_{\rm sol}$ at 2 ns")
    ax[2].set_xscale("log")
    ax[2].set_xlim(1.6, 280)
    ax[2].set_ylim(0.7, 1.3)
    ax[2].set_xlabel(r"$m$ [mg cm$^{-2}$]")
    ax[2].set_ylabel(r"$\rho/\rho_{\rm sol}$ at 2 ns")
    for i, a in enumerate(ax):
        a.axhline(1.0, color="#555", lw=0.6)
        a.text(0.05, 0.9, f"({'abc'[i]})", transform=a.transAxes)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "memory")



# --------------------------------------------------------------------------- structure of the solution
def fig_structure():
    """The solution of Test 1 at 1 ns against the Lagrangian mass: density, pressure, temperature, velocity."""
    test, t = "test1", 1e-9
    s = solver(test)
    hs, ps = s.heat_solver, s.shock_solver
    mf = float(hs.ablated_mass(time=t))
    msh = float(np.ravel(ps.shocked_mass(time=t))[0])
    m = np.concatenate((np.geomspace(0.02 * mf, 0.9999 * mf, 300), np.geomspace(1.0001 * mf, 0.9999 * msh, 300)))
    sol = s.solve(mass=m, time=t)
    rho, p, T, u = (np.asarray(sol[k]) for k in ("density", "pressure", "temperature", "velocity"))
    c = case(test)
    ma = np.geomspace(msh * 1.0001, 3 * msh, 30)
    M = np.r_[m, ma] * 1e3
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    ax.plot(M, np.r_[rho, np.full(ma.size, c.rho0)], color="#1a1a1a", label=r"$\rho$ [g cm$^{-3}$]")
    ax.plot(M, np.r_[p / 1e12, np.full(ma.size, np.nan)], color="#2a78d6", label=r"$p$ [Mbar]")
    ax.plot(M, np.r_[T / K * 10, np.full(ma.size, np.nan)], color="#eb6834", label=r"$10\,T$ [HeV]")
    ax.plot(M, np.r_[np.abs(u) / 1e5, np.full(ma.size, np.nan)], color="#1baf7a", ls="--", label=r"$|u|$ [km s$^{-1}$]")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 2e3)
    ax.set_xlim(M[0], M[-1])
    for mv in (mf, msh):
        ax.axvline(mv * 1e3, color="#888", lw=0.6, ls=":")
    ax.text(np.sqrt(M[0] * mf * 1e3), 900, "ablated", ha="center", fontsize=7)
    ax.text(np.sqrt(mf * msh) * 1e3, 900, "shocked", ha="center", fontsize=7)
    ax.text(np.sqrt(msh * 3 * msh) * 1e3, 900, "cold", ha="center", fontsize=7)
    ax.text(mf * 1e3 * 1.08, 1.5e-2, r"$m_f$", fontsize=7)
    ax.text(msh * 1e3 * 1.08, 1.5e-2, r"$m_s$", fontsize=7)
    ax.set_xlabel(r"$m$ [mg cm$^{-2}$]")
    ax.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4,
              handlelength=1.5, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "structure")



# --------------------------------------------------------------------------- per-test ratio figures
PAPER_CURVES = {"pc_2T", "pc_imc", "fcal_2T", "fcal_imc", "chi1000", "relay_2T", "relay_imc"}
SHORT = {"pc_2T": "2T, before", "pc_imc": "IMC, before", "fcal_2T": "2T, flux bath", "fcal_imc": "IMC, flux bath",
         "chi1000": r"2T, $\chi=1000$", "relay_2T": "2T, relay", "relay_imc": "IMC, relay"}


def _ratio_rows(test, when, t, grid, ref, mf, ms):
    out = []
    for c in FF.curves(test, when):
        if c.key not in PAPER_CURVES:
            continue
        runs = FF.runs_of(test, c, t)
        if not runs:
            continue
        f = FF.mean_frame(runs, t, grid)
        if f is None:
            continue
        out.append((c, f))
    return out


def _smooth(y, n):
    """Running mean over n cells that ignores NaN (IMC noise only; the shock is not smeared by more than n cells)."""
    ok = np.isfinite(y)
    k = np.ones(n)
    num = np.convolve(np.where(ok, y, 0.0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(ok, out, np.nan)


def fig_test(test):
    whens = ["paper"] + (["late"] if FF.T_END[test] > 2.1e-9 else [])
    times = {"paper": 2e-9, "late": FF.T_END[test]}
    qty = (("rho", r"$\rho/\rho_{\rm sol}$"), ("p", r"$p/p_{\rm sol}$"), ("u", r"$1+\delta u/\max(|u_{\rm sol}|,u_p)$"),
           ("T", r"$T/T_{\rm sol}$"))
    fig, axes = plt.subplots(len(whens), 4, figsize=(W2, 1.55 * len(whens) + 0.75), squeeze=False, sharex="row")
    handles = {}
    for i, when in enumerate(whens):
        lims = [[] for _ in qty]
        t = times[when]
        grid = FF.grid_of(test, t)
        ref, mf, ms = FF.solver_on_grid(test, t, grid)
        for c, f in _ratio_rows(test, when, t, grid, ref, mf, ms):
            for j, (k, lab) in enumerate(qty):
                with np.errstate(divide="ignore", invalid="ignore"):
                    y = f[k] / ref[k]
                if k == "u":  # velocity error relative to the peak speed (u_sol passes through zero)
                    up = abs(np.interp(np.log(mf), np.log(grid), ref["u"]))
                    y = 1 + (f["u"] - ref["u"]) / np.maximum(np.abs(ref["u"]), up)
                y = np.where(grid < 0.97 * ms, y, np.nan)
                if "imc" in c.key:
                    y = _smooth(y, 5)
                lims[j].append(y)
                h, = axes[i, j].plot(grid * 1e3, y, color=c.color, ls=c.ls, lw=0.8 if "imc" in c.key else 0.9)
                handles[c.key] = h
        for j, (k, lab) in enumerate(qty):
            a = axes[i, j]
            a.set_xscale("log")
            a.set_xlim(max(grid[0] * 3e3, 0.05 * mf * 1e3), grid[-1] * 1e3 * 0.98)
            a.ticklabel_format(axis="y", useOffset=False, style="plain")
            v = np.concatenate([np.ravel(y) for y in lims[j]]) if lims[j] else np.array([1.0])
            v = v[np.isfinite(v) & np.tile(grid > 0.05 * mf, max(1, len(lims[j])))[: v.size]]
            d = np.nanpercentile(np.abs(v - 1), 97) if v.size else 0.1
            d = float(np.clip(1.25 * d, 0.05, 0.45))
            a.set_ylim(1 - d, 1 + d)
            a.axhline(1, color="k", lw=0.6)
            a.axvline(mf * 1e3, color="#999", lw=0.5, ls=":")
            if i == len(whens) - 1:
                a.set_xlabel(r"$m$ [mg cm$^{-2}$]")
            a.set_ylabel(lab)
        axes[i, 0].text(0.04, 0.85, f"$t$ = {t * 1e9:g} ns", transform=axes[i, 0].transAxes, fontsize=7.5)
    keys = [k for k in ("pc_2T", "pc_imc", "fcal_2T", "fcal_imc", "chi1000", "relay_2T", "relay_imc") if k in handles]
    fig.legend([handles[k] for k in keys], [SHORT[k] for k in keys], loc="lower center", ncol=len(keys),
               frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.05 if len(whens) > 1 else 0.09, 1, 1), w_pad=0.6, h_pad=0.4)
    save(fig, f"final_{test}")


def fig_overview():
    """Density and temperature of all six tests: the solution and the final IMC run, at 2 ns."""
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.0))
    for a, test in zip(axes.flat, TESTS):
        t = 2e-9 if test not in ("test6",) else 2e-9
        grid = FF.grid_of(test, t)
        ref, mf, ms = FF.solver_on_grid(test, t, grid)
        a.plot(grid * 1e3, ref["rho"], color="k", lw=1.4, label=r"$\rho$ solution")
        a.plot(grid * 1e3, ref["T"] / K, color="k", lw=1.0, ls="--", label=r"$T$ solution")
        key = "relay_imc" if test != "test6" else "fcal_imc"
        cs = [c for c in FF.curves(test, "paper") if c.key == key] or [c for c in FF.curves(test, "paper") if c.key == "relay_imc"]
        if test == "test3":
            cs = [FF.Curve("seeded_imc", "IMC", FF.ORANGE, tuple(f"seeded_imc{k}" for k in (1, 2, 3)))]
        for c in cs:
            runs = FF.runs_of(test, c)
            f = FF.mean_frame(runs, t, grid) if runs else None
            if f is not None:
                a.plot(grid * 1e3, f["rho"], color="#eb6834", lw=0.9, label=r"$\rho$ IMC")
                a.plot(grid * 1e3, f["T"] / K, color="#eb6834", lw=0.8, ls="--", label=r"$T$ IMC")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(grid[0] * 3e3, grid[-1] * 1e3)
        a.set_ylim(1e-4 if test != "test4" else 1e-4, 3e3)
        a.set_title(NAME[test] + {"test1": r" (Au, $\omega=0$)", "test2": r" (Au, $\tau>0$)", "test3": r" (Au, $\omega=\frac12$)",
                                  "test4": r" (Au, $\omega=-\frac12$)", "test5": " (Cu)", "test6": " (Al)"}[test], fontsize=8)
        a.set_xlabel(r"$m$ [mg cm$^{-2}$]")
    axes[0, 0].set_ylabel(r"$\rho$ [g cm$^{-3}$], $T$ [HeV]")
    axes[1, 0].set_ylabel(r"$\rho$ [g cm$^{-3}$], $T$ [HeV]")
    axes[0, 0].legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout()
    save(fig, "overview")



# --------------------------------------------------------------------------- manuscript-style figures
def _curve(test, key, t, grid):
    for c in FF.curves(test, "paper"):
        if c.key == key:
            runs = FF.runs_of(test, c, t)
            return FF.mean_frame(runs, t, grid) if runs else None
    return None


def fig_profiles(test, times=(1e-9, 1.5e-9, 2e-9)):
    """rho, p, u, T against the Lagrangian mass at 1, 1.5 and 2 ns: solution, relayed diffusion, relayed IMC."""
    fig, ax = plt.subplots(2, 2, figsize=(W2, 4.2))
    grid = FF.grid_of(test, max(times))
    shades = ("#9ec1ea", "#4a8bd8", "#123f86")
    for t, sh in zip(times, ("0.45", "0.25", "0")):
        ref, mf, ms = FF.solver_on_grid(test, t, grid)
        d = _curve(test, "relay_2T", t, grid)
        m = _curve(test, "relay_imc", t, grid)
        for a, k, sc in ((ax[0, 0], "rho", 1), (ax[0, 1], "p", 1e-12), (ax[1, 0], "u", 1e-5), (ax[1, 1], "T", 1 / K)):
            a.plot(grid * 1e3, ref[k] * sc, color=sh, lw=1.3, label=f"solution, {t * 1e9:g} ns")
            if d is not None:
                a.plot(grid * 1e3, d[k] * sc, color="#2a78d6", lw=0.9, ls="--", label="diffusion" if t == times[-1] else None)
            if m is not None:
                y = m[k] * sc
                a.plot(grid * 1e3, _smooth(y, 3), color="#eb6834", lw=0.8, ls=":", label="IMC" if t == times[-1] else None)
    for a, lab in zip(ax.flat, (r"$\rho$ [g cm$^{-3}$]", r"$p$ [Mbar]", r"$u$ [km s$^{-1}$]", r"$T$ [HeV]")):
        a.set_xscale("log")
        a.set_xlim(grid[0] * 3e3, grid[-1] * 1e3)
        a.set_xlabel(r"$m$ [mg cm$^{-2}$]")
        a.set_ylabel(lab)
    for a in (ax[0, 0], ax[0, 1], ax[1, 1]):
        a.set_yscale("log")
    ax[0, 0].set_ylim(bottom=1e-3)
    ax[1, 1].set_ylim(1e-3, 2)
    ax[0, 1].set_ylim(bottom=1e-4)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, f"profiles_{test}")


def fig_tracers(test, n=40, t_max=2e-9):
    """Eulerian paths x(t) of Lagrangian cells (relayed diffusion run) with the fronts of the solution:
    (a) the whole flow, (b) the shocked region."""
    import numpy as np
    d = FF._load_npz(FF.run_file(test, "cold_chi1000"))   # one-temperature limit, from t = 0
    if d is None or d["m"].ndim != 1 or d["t"].size < 20:   # Test 3: chi = 1000 kept as snapshots only
        d = FF._load_npz(FF.run_file(test, "relay_2T"))
    tt = d["t"]
    ok = (tt > 0) & (tt <= t_max * 1.001)
    x = d["x"][ok] * 1e4
    mnode = np.concatenate([[0.0], np.cumsum(np.diff(np.concatenate([[0.0], d["m"]])))]) if d["m"].ndim == 1 else None
    s = FF.solver(test)
    ms_end = float(np.ravel(s.shock_solver.shocked_mass(time=t_max))[0])
    mf_end = float(s.heat_solver.ablated_mass(time=t_max))
    m = d["m"]
    nodes = x.shape[1]
    mm = np.interp(np.arange(nodes), np.arange(m.size), m) if m.size != nodes else m
    targets = np.concatenate([np.linspace(0.04, 1, n // 3) * mf_end, np.linspace(mf_end, 1.25 * ms_end, n - n // 3)[1:]])
    sel = np.unique(np.searchsorted(mm, targets).clip(0, nodes - 1))
    ts = np.geomspace(1e-11, t_max, 90)
    xf, xs, xb = [], [], []
    for t in ts:
        mf = float(s.heat_solver.ablated_mass(time=t))
        ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
        if ms < 1.05 * mf:     # Test 4 before ~0.1 ns: the ablated mass exceeds the shocked mass
            xf.append(np.nan); xs.append(np.nan); xb.append(np.nan)
            continue
        r = s.solve(mass=np.array([0.05 * mf, mf * 1.0001, 0.5 * (mf + ms), 0.999 * ms]), time=t)
        xf.append(r["heat_position"])
        xs.append(r["shock_position"])
        xb.append(r["position"][0])
    xf, xs, xb = (np.ravel(v) * 1e4 for v in (xf, xs, xb))
    fig, ax = plt.subplots(2, 1, figsize=(W1, 4.4), sharex=True)
    for k, a in enumerate(ax):
        for j in sel:
            a.plot(tt[ok] * 1e9, x[:, j], color="#9aa4b1", lw=0.45)
        a.plot(ts * 1e9, xf, color="#e34948", lw=1.2, label=r"ablation front $x_f$")
        a.plot(ts * 1e9, xs, color="#2a78d6", lw=1.2, label=r"shock $x_s$")
        if k == 0:
            a.plot(ts * 1e9, xb, color="#1baf7a", lw=1.2, label=r"$x$ at $m=0.05\,m_f$")
        a.set_ylabel(r"$x$ [$\mu$m]")
        a.set_xlim(0, t_max * 1e9)
    ax[0].set_ylim(min(np.nanmin(x[-1, sel]), xb[-1]) * 1.05, xs[-1] * 1.3)
    ax[0].set_ylim(top=xs[-1] * 1.3)
    ax[1].set_ylim(-0.1 * xs[-1], xs[-1] * 1.3)
    ax[1].set_xlabel(r"$t$ [ns]")
    ax[0].legend(frameon=False, fontsize=6.5, loc="lower left")
    for i, a in enumerate(ax):
        a.text(0.97, 0.9, f"({'ab'[i]})", transform=a.transAxes, ha="right")
    fig.tight_layout()
    save(fig, f"tracers_{test}")

if __name__ == "__main__":
    main()
