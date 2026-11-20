"""Figures, tables and slider data of the final results (final_results.py), one test at a time.

    uv run python -m test_misalignment.final_figures test1 [test2 ...]       # all outputs
    uv run python -m test_misalignment.final_figures test5 --only slider

Outputs in results/final/<test>/figures/: final_<test>.png/.pdf (profiles and ratios to the solver
at the paper's time and, if the runs go on, at the late time), fronts.png, table.md, and
slider/{index.html, slider_data.json} (the interactive page, also published as an artifact).
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import pickle
from dataclasses import dataclass, replace

import numpy as np

logging.disable(logging.INFO)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rad_hydro_sim.verification import imc_vs_diffusion as ivd
from test_misalignment import final_results as F

K = ivd.K_PER_HEV
REPO = F.REPO
INK = "#1a1a1a"
GAMMA = {}

# --------------------------------------------------------------------------- test metadata
TEST_LABEL = {"test1": "test1_full", "test2": "test2_full", "test3": "test3_smooth", "test4": "test4_full",
              "test5": "test5_full", "test6": "test6_full"}
SOLVER_PKL = {"test1": "test1_full", "test2": "test2_full", "test3": "test3_smooth", "test4": "test4_full",
              "test5": "test5_full", "test6": "test6_full"}
T_SEED = {"test1": 1e-10, "test2": 2e-10, "test3": 1e-10, "test4": 3e-10, "test5": 1.5e-9, "test6": 2e-9}
T_END = {"test1": 20e-9, "test2": 20e-9, "test3": 2e-9, "test4": 50e-9, "test5": 50e-9, "test6": 50e-9}
TITLE = {"test1": r"Test 1: Au, $\omega = 0$, $T_s = 1$ HeV",
         "test2": r"Test 2: Au, $\omega = 0$, $T_s \propto t^{\tau}$, $\tau = 158/1285$",
         "test3": r"Test 3: Au, $\omega = +0.5$", "test4": r"Test 4: Au, $\omega = -0.5$",
         "test5": r"Test 5: Cu, $\omega = 0$", "test6": r"Test 6: Al, $\omega = 0$"}
PLAIN = {k: v.replace("$", "").replace(r"\omega", "ω").replace(r"\propto", "∝").replace(r"\tau", "τ")
         .replace("t^{τ}", "t^τ") for k, v in TITLE.items()}


@dataclass(frozen=True)
class Curve:
    key: str          # slider / legend key
    label: str
    color: str
    runs: tuple       # run names (several = IMC seeds, averaged)
    ls: str = "-"
    lw: float = 1.5
    source: str = "final"     # final | phasec:<bath>


# dataviz palette slots (categorical, fixed order); the solver is ink
BLUE, ORANGE, GREEN, PURPLE, GREY, RED, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8f98", "#e34948", "#eda100"


def curves(test: str, when: str, everything: bool = False):
    """The curves of the final figure at the paper's time ('paper') or the late time ('late').
    everything=True adds the analytic (seeded) starts, for the tables and the slider."""
    seed_ns = T_SEED[test] * 1e9
    imc = lambda start: tuple(f"{start}_imc{k}" for k in range(1, 6))
    out = []
    if when == "paper":
        out += [Curve("pc_2T", "before: 2T diffusion, cold, 300 K, paper bath", GREY, ("diffusion",), "--", 1.0,
                      "phasec:paper"),
                Curve("pc_imc", "before: IMC, cold, 300 K, paper bath", GOLD, ("imc1", "imc2", "imc3"), "--", 1.0,
                      "phasec:paper")]
        if test in ("test5", "test6"):
            out += [Curve("fcal_2T", "2T, cold, flux-calibrated bath", RED, ("cold_2T_fcal",), "-.", 1.2),
                    Curve("fcal_imc", "IMC, cold, flux-calibrated bath", "#c2185b", imc("cold")[:0] + tuple(
                        f"cold_imc{k}_fcal" for k in range(1, 4)), "-.", 1.2)]
    out += [Curve("chi1000", r"2T, $\chi = 1000$ (one-temperature limit), cold", PURPLE, ("cold_chi1000",), ":", 1.6)]
    if not (test == "test6" and when == "paper"):
        out += [Curve("relay_2T", f"2T diffusion, relay at {seed_ns:g} ns", BLUE, ("relay_2T",), "-", 1.3),
                Curve("relay_imc", f"IMC, relay at {seed_ns:g} ns", ORANGE, imc("relay"), "-", 1.7)]
    if everything and not (test == "test6" and when == "paper"):
        out += [Curve("seeded_2T", f"2T diffusion, analytic start at {seed_ns:g} ns", GREEN, ("seeded_2T",), "-", 1.0),
                Curve("seeded_imc", f"IMC, analytic start at {seed_ns:g} ns", "#7d7d00", imc("seeded"), "-", 1.0)]
    if everything and when == "paper" and test in ("test5", "test6"):
        out += [Curve("tcal_2T", "2T, cold, T-calibrated bath", "#999900", ("cold_2T_tcal",), "-.", 1.0)]
    return out


# --------------------------------------------------------------------------- loading (three run formats)
_cache = {}


def _load_npz(path):
    if path not in _cache:
        _cache[path] = dict(np.load(path)) if path.exists() else None
    return _cache[path]


def run_file(test, name, source="final"):
    if source.startswith("phasec"):
        bath = source.split(":")[1]
        return REPO / "results" / F.PHASE_C_DIRS[bath] / f"{F.PHASE_C[test]}_{name}.npz"
    return F.run_path(test, name)


def runs_of(test, curve, t=None):
    """Loaded runs of a curve. A relay run before its seed time is the cold chi=1000 run (same state)."""
    out = []
    names = curve.runs
    if t is not None and curve.key.startswith("relay") and t <= 1.01 * T_SEED[test]:
        names = ("cold_chi1000",)
    for n in names:
        d = _load_npz(run_file(test, n, curve.source))
        if d is not None:
            out.append(d)
    return out


def frame(d, t):
    """(t, cell-centre mass, rho, p, u, T, Trad or None) of one run at the stored time nearest t."""
    if "frames_t" in d:                      # test3_on_the_solver: snapshots + frames
        k = int(np.argmin(np.abs(np.log(d["frames_t"] / t))))
        ks = int(np.argmin(np.abs(np.log(d["t"] / t))))
        if abs(np.log(d["t"][ks] / t)) <= abs(np.log(d["frames_t"][k] / t)) + 1e-12:
            m = d["m"][ks]
            g = lambda q: d[q][ks]
            tt, Tr = d["t"][ks], d["T_rad"][ks] if "T_rad" in d else None
            return tt, m, g("rho"), g("p"), g("u"), g("T_material"), Tr
        m = d["m"][0]
        return d["frames_t"][k], m, d["frames_rho"][k], d["frames_p"][k], d["frames_u"][k], d["frames_T"][k], None
    k = int(np.argmin(np.abs(np.log(np.maximum(d["t"], 1e-30) / t))))
    m = d["m"] if d["m"].ndim == 1 else d["m"][k]
    Tr = d["T_rad"][k] if "T_rad" in d else None
    return d["t"][k], m, d["rho"][k], d["p"][k], d["u"][k], d["T_material"][k], Tr


def mean_frame(runs, t, grid):
    """IMC seeds averaged on the grid; returns dict of arrays on the grid and the frame time."""
    acc, tt = None, []
    for d in runs:
        t0, m, rho, p, u, T, Tr = frame(d, t)
        if abs(np.log(t0 / t)) > 0.03:
            continue
        mc = m - 0.5 * np.diff(m, prepend=0.0)
        f = on_grid(mc, rho, p, u, T, Tr, grid)
        tt.append(t0)
        acc = f if acc is None else {k: acc[k] + f[k] for k in acc}
    if acc is None:
        return None
    return {k: v / len(tt) for k, v in acc.items()} | {"t": float(np.mean(tt)), "n": len(tt)}


def on_grid(mc, rho, p, u, T, Tr, grid):
    lg = np.log(grid)
    lm = np.log(np.maximum(mc, 1e-30))
    res = {}
    for key, a in (("rho", rho), ("p", p), ("T", T), ("Trad", Tr if Tr is not None else T)):
        a = np.maximum(np.asarray(a, float), 1e-300 if key in ("rho", "p") else 1.0)
        res[key] = np.exp(np.interp(lg, lm, np.log(a), left=np.nan, right=np.nan))
    res["u"] = np.interp(lg, lm, np.asarray(u, float), left=np.nan, right=np.nan)
    if Tr is None:
        res["Trad"] = np.full(grid.size, np.nan)
    return res


# --------------------------------------------------------------------------- the solver
def solver(test):
    p = F.SOLVERS / f"solver_{SOLVER_PKL[test]}.pkl"
    with open(p, "rb") as f:
        return pickle.load(f)


def case_of(test):
    return replace(ivd._hydro_case(ivd.HYDRO_CASES[TEST_LABEL[test]]), T_initial_Kelvin=F.T_TARGET)


def gamma(test):
    return case_of(test).r + 1.0


def solver_on_grid(test, t, grid):
    s, case = solver(test), case_of(test)
    hs, ps = s.heat_solver, s.shock_solver
    mf = float(hs.ablated_mass(time=t))
    ms = float(np.ravel(ps.shocked_mass(time=t))[0])
    res = {k: np.full(grid.size, np.nan) for k in ("rho", "p", "u", "T")}
    ok = (grid > 2e-3 * mf) & (grid < 0.999 * ms)
    if ok.sum() > 3 and (grid[ok] > mf).sum() > 2:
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
    res["Trad"] = res["T"].copy()
    return res, mf, ms


def grid_of(test, t_max):
    s = solver(test)
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t_max))[0])
    mf0 = float(s.heat_solver.ablated_mass(time=1e-12))
    return np.geomspace(max(mf0, 1e-7), 1.12 * ms, 360)


# --------------------------------------------------------------------------- the final figure
QTY = (("rho", r"$\rho$ [g cm$^{-3}$]", True, 1.0), ("p", r"$P$ [Mbar]", True, 1e-12),
       ("u", r"$u$ [km s$^{-1}$]", False, 1e-5), ("T", r"$T$ [HeV]", True, 1 / K))


def available(test, c):
    return len(runs_of(test, c)) > 0


def fig_final(test):
    s = solver(test)
    whens = ["paper"] + (["late"] if T_END[test] > 2e-9 * 1.01 else [])
    times = {"paper": 2e-9, "late": T_END[test]}
    nrow = 2 * len(whens)
    fig, axes = plt.subplots(nrow, 4, figsize=(17, 3.3 * nrow), squeeze=False)
    g = gamma(test)
    for iw, when in enumerate(whens):
        t = times[when]
        grid = grid_of(test, t)
        ref, mf, ms = solver_on_grid(test, t, grid)
        prof, rat = axes[2 * iw], axes[2 * iw + 1]
        for j, (key, lab, log, unit) in enumerate(QTY):
            prof[j].plot(grid * 1e3, ref[key] * unit, color=INK, lw=2.0, label="semi-analytic solution", zorder=5)
        for c in curves(test, when):
            runs = runs_of(test, c)
            if not runs:
                continue
            f = mean_frame(runs, t, grid)
            if f is None:
                continue
            n = f"{c.label}" + (f" ({f['n']} seeds)" if f["n"] > 1 else "")
            for j, (key, lab, log, unit) in enumerate(QTY):
                prof[j].plot(grid * 1e3, f[key] * unit, color=c.color, ls=c.ls, lw=c.lw, label=n)
                if key == "u":
                    with np.errstate(divide="ignore", invalid="ignore"):
                        y = np.where(np.abs(ref["u"]) > 5e4, f["u"] / ref["u"], np.nan)   # |u| > 0.5 km/s
                    y = np.where((grid < 0.8 * mf) | (grid > 1.3 * mf), y, np.nan)   # u changes sign at the front
                elif key == "T":
                    y = np.where(grid < 0.97 * ms, f[key] / ref[key], np.nan)
                else:
                    y = np.where(grid < 0.97 * ms, f[key] / ref[key], np.nan)
                rat[j].plot(grid * 1e3, y, color=c.color, ls=c.ls, lw=c.lw)
        for j, (key, lab, log, unit) in enumerate(QTY):
            for ax in (prof[j], rat[j]):
                ax.set_xscale("log")
                ax.set_xlim(grid[0] * 1e3 * 3, grid[-1] * 1e3)
                ax.axvline(mf * 1e3, color="#bbb", lw=0.7, ls=":")
                ax.axvline(ms * 1e3, color="#bbb", lw=0.7, ls=":")
                ivd.style_axes(ax, labelsize=9.5)
            if log:
                prof[j].set_yscale("log")
            prof[j].set_ylabel(lab)
            rat[j].set_ylabel(lab.split(" [")[0] + " / solution")
            rat[j].axhline(1.0, color=INK, lw=0.9)
            rat[j].set_ylim(0.8, 1.2)
            rat[j].set_xlabel(r"$m$ [mg cm$^{-2}$]")
        if test == "test3" or True:
            prof[3].set_ylim(1e-4 if test != "test3" else 1e-5, 2.0)
        prof[0].set_title(f"t = {t * 1e9:g} ns  (m$_f$/m$_s$ = {mf / ms:.3f}; dotted: heat front, shock)",
                          loc="left", fontsize=10)
    h, l = axes[0, 0].get_legend_handles_labels()
    if len(whens) > 1:
        h2, l2 = axes[2, 0].get_legend_handles_labels()
        for hh, ll in zip(h2, l2):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(TITLE[test] + ": every correction", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06 + 0.02 * (len(whens) == 1), 1, 1))
    out = REPO / "results" / "final" / test / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"final_{test}.png", dpi=150)
    fig.savefig(out / f"final_{test}.pdf")
    plt.close(fig)
    print(f"  wrote   final_{test}.png")


# --------------------------------------------------------------------------- fronts against time
def fig_fronts(test):
    s = solver(test)
    hs, ps = s.heat_solver, s.shock_solver
    p0 = hs.Pf * hs.A**hs.a3 * hs.B**hs.b3
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    seen = set()
    for when in ("paper", "late"):
        for c in curves(test, when):
            if c.key in seen or c.source != "final":
                continue
            seen.add(c.key)
            for i, d in enumerate(runs_of(test, c)):
                t = d["series_t"][1:]
                ok = (t > 1e-12) & np.isfinite(d["m_heat"][1:])
                t = t[ok]
                if t.size < 3:
                    continue
                idx = np.unique(np.geomspace(1, t.size, 400).astype(int) - 1)
                t = t[idx]
                mf = np.array([float(hs.ablated_mass(time=x)) for x in t])
                ms = np.array([float(np.ravel(ps.shocked_mass(time=x))[0]) for x in t])
                kw = dict(color=c.color, ls=c.ls, lw=1.2, alpha=1.0 if i == 0 else 0.45, label=c.label if i == 0 else None)
                axes[0].plot(t * 1e9, d["m_heat"][1:][ok][idx] / mf, **kw)
                axes[1].plot(t * 1e9, d["m_shock"][1:][ok][idx] / ms, **kw)
                pd = d["p_dense"] if "p_dense" in d else d["p_abl"]
                axes[2].plot(t * 1e9, pd[1:][ok][idx] / (p0 * t**hs.c3), **kw)
                if "Trad_surface" in d:
                    axes[3].plot(t * 1e9, d["T_surface"][1:][ok][idx] / d["Trad_surface"][1:][ok][idx], **kw)
    for ax, lab in zip(axes, ("heat front mass / solution", "shock mass / solution",
                              "front pressure (dense side) / solution", r"$T_m / T_{rad}$ at the surface")):
        ax.set_xscale("log")
        ax.axhline(1.0, color="#888", lw=0.8)
        ax.axvline(2.0, color="#bbb", lw=0.8, ls=":")
        ax.set_xlabel("t [ns]")
        ax.set_ylabel(lab)
        ivd.style_axes(ax, labelsize=9.5)
    axes[0].set_ylim(0.7, 1.4)
    axes[1].set_ylim(0.8, 1.1)
    axes[2].set_ylim(0.7, 1.3)
    axes[3].set_ylim(0.3, 1.2)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.suptitle(TITLE[test] + ": fronts against time", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    out = REPO / "results" / "final" / test / "figures"
    fig.savefig(out / "fronts.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- table
def table(test, times_ns=None):
    s = solver(test)
    hs, ps = s.heat_solver, s.shock_solver
    p0 = hs.Pf * hs.A**hs.a3 * hs.B**hs.b3
    g = gamma(test)
    times_ns = times_ns or sorted({2.0, *([5.0, 10.0, 20.0, 50.0] if T_END[test] > 2.1e-9 else [1.0])})
    lines = [f"# {PLAIN[test]}: final runs against the semi-analytic solution", "",
             "Fronts and pressure: run over the solution's. Shocked region (1.5 m_f to 0.97 of the nearer shock): median (range) over "
             "cells. IMC: mean of the seeds' profiles. Pressure: the largest in 15 cells beyond the heat front.", "",
             "| run | t [ns] | heat front | shock | front pressure | ρ shocked | entropy shocked | u shocked |",
             "|---|---|---|---|---|---|---|---|"]
    seen = set()
    for when in ("paper", "late"):
        for c in curves(test, when, everything=True):
            if c.key in seen:
                continue
            seen.add(c.key)
            runs = runs_of(test, c)
            if not runs:
                continue
            for t_ns in times_ns:
                t = t_ns * 1e-9
                ts = [frame(d, t)[0] for d in runs]
                if min(abs(np.log(x / t)) for x in ts) > 0.03:
                    continue
                mf = float(hs.ablated_mass(time=t))
                ms = float(np.ravel(ps.shocked_mass(time=t))[0])
                pdk = "p_dense" if "p_dense" in runs[0] else "p_abl"
                v = [np.interp(np.log(t), np.log(np.maximum(d["series_t"][1:], 1e-30)), d[k][1:])
                     for d in runs for k in ("m_heat", "m_shock", pdk)]
                mh, msh, pd = np.nanmean(v[0::3]), np.nanmean(v[1::3]), np.nanmean(v[2::3])
                rr, aa, uu = [], [], []
                for d in runs:
                    t0, m, rho, p, u, T, _ = frame(d, t)
                    mc = m - 0.5 * np.diff(m, prepend=0.0)
                    ms_run = np.interp(np.log(t0), np.log(np.maximum(d["series_t"][1:], 1e-30)), d["m_shock"][1:])
                    sh = (mc > 1.5 * mf) & (mc < 0.97 * min(ms, ms_run if np.isfinite(ms_run) else ms))
                    if sh.sum() < 3:
                        continue
                    ref = ps.solve(mass=np.asarray(mc[sh], float), time=t0)
                    rr.append(rho[sh] / ref["density"])
                    aa.append((p[sh] / rho[sh]**g) / (ref["pressure"] / ref["density"]**g))
                    uu.append(u[sh] / ref["velocity"])
                if not rr:
                    continue
                q = lambda a: f"{np.median(a):.3f} ({np.min(a):.3f}–{np.max(a):.3f})"
                r_, a_, u_ = (np.mean(np.stack(x), axis=0) if len({len(y) for y in x}) == 1 else np.concatenate(x)
                              for x in (rr, aa, uu))
                lab = c.label + (f" ({len(runs)} seeds)" if len(runs) > 1 else "")
                lines.append(f"| {lab} | {t_ns:g} | {mh / mf:.3f} | {msh / ms:.3f} | {pd / (p0 * t**hs.c3):.3f} | "
                             f"{q(r_)} | {q(a_)} | {np.median(u_):.4f} |")
    text = "\n".join(lines) + "\n"
    out = REPO / "results" / "final" / test / "figures"
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.md").write_text(text, encoding="utf-8")
    print(text)


# --------------------------------------------------------------------------- slider
SLIDER_QTY = ("rho", "p", "u", "T", "Trad", "A")


def slider_data(test, n_cold=110, n_seeded=90):
    """Records for the slider page (results/misalignment/al_long/figures/slider/index.html format,
    generalized): grid, meta, per start the times, solver fronts, and per run and quantity the frames as
    base64 float32 [n_times x n_grid] (log10 for rho, p, T, Trad, A; u in km/s)."""
    g = gamma(test)
    t_end = T_END[test]
    grid = grid_of(test, t_end)
    seed = T_SEED[test]
    starts = {"cold": np.geomspace(1e-11, t_end, n_cold), "relay": np.geomspace(seed * 1.003, t_end, n_seeded),
              "seeded": np.geomspace(seed * 1.003, t_end, n_seeded)}
    imc = lambda st: tuple(f"{st}_imc{k}" for k in range(1, 6))
    run_sets = {"cold": [("2T", "2T diffusion, χ = 1", BLUE, ("cold_2T",)),
                         ("chi1000", "2T diffusion, χ = 1000 (one-temperature limit)", PURPLE, ("cold_chi1000",)),
                         ("imc", "IMC, mean of seeds", ORANGE, imc("cold"))],
                "relay": [("2T", "2T diffusion, χ = 1", BLUE, ("relay_2T",)),
                          ("chi1000", "2T diffusion, χ = 1000 (one-temperature limit)", PURPLE, ("cold_chi1000",)),
                          ("imc", "IMC, mean of seeds", ORANGE, imc("relay"))],
                "seeded": [("2T", "2T diffusion, χ = 1", BLUE, ("seeded_2T",)),
                           ("chi1000", "2T diffusion, χ = 1000 (one-temperature limit)", PURPLE, ("seeded_chi1000",)),
                           ("imc", "IMC, mean of seeds", ORANGE, imc("seeded"))]}
    if test in ("test5", "test6"):
        run_sets["cold"] += [("fcal", "2T, flux-calibrated bath", RED, ("cold_2T_fcal",)),
                             ("fcal_imc", "IMC, flux-calibrated bath", "#c2185b", tuple(f"cold_imc{k}_fcal" for k in (1, 2, 3))),
                             ("tcal", "2T, T-calibrated bath", GOLD, ("cold_2T_tcal",))]
    seed_ns = f"{seed * 1e9:g}"
    start_labels = {"cold": "Cold start (t = 0)", "relay": f"Relay start at {seed_ns} ns",
                    "seeded": f"Analytic start at {seed_ns} ns"}
    records = [dict(kind="grid", m_mg=(grid * 1e3).round(7).tolist(), gamma=g),
               dict(kind="meta", title=f"{PLAIN[test]}: solver, 2T diffusion and IMC with every correction",
                    seed_ns=seed * 1e9, t_end_ns=t_end * 1e9, test=test, start_labels=start_labels,
                    explain=EXPLAIN[test]["why"], uses=EXPLAIN[test]["uses"], not_used=EXPLAIN[test]["not_used"],
                    runs=[dict(key=k, name=n, color=c) for k, n, c, _ in
                          {x[0]: x for st in run_sets.values() for x in st}.values()])]

    def pack(arr, key):
        a = np.asarray(arr, dtype=float)
        a = a * 1e-5 if key == "u" else np.log10(np.maximum(a, 1e-300))
        a = np.where(np.isfinite(a), a, np.nan).astype(np.float32)
        return base64.b64encode(a.tobytes()).decode()

    for start, tt in starts.items():
        sol = [solver_on_grid(test, t, grid) for t in tt]
        for x in sol:
            x[0]["A"] = x[0]["p"] / x[0]["rho"]**g
        records.append(dict(kind="times", start=start, t_ns=(tt * 1e9).round(7).tolist(),
                            mf_mg=[round(x[1] * 1e3, 7) for x in sol], ms_mg=[round(x[2] * 1e3, 7) for x in sol]))
        for key in SLIDER_QTY:
            records.append(dict(kind="data", start=start, run="solver", qty=key,
                                b64=pack(np.stack([x[0][key] for x in sol]), key)))
        for key_, name, color, names in run_sets[start]:
            runs = [d for d in (_load_npz(F.run_path(test, n)) for n in names) if d is not None]
            if not runs:
                continue
            frs = []
            for t in tt:
                f = mean_frame(runs, t, grid)
                if f is None:
                    f = {k: np.full(grid.size, np.nan) for k in ("rho", "p", "u", "T", "Trad")}
                f["A"] = f["p"] / f["rho"]**g
                frs.append(f)
            for key in SLIDER_QTY:
                records.append(dict(kind="data", start=start, run=key_, qty=key,
                                    b64=pack(np.stack([x[key] for x in frs]), key)))
            rows = []
            pdk = "p_dense" if "p_dense" in runs[0] else "p_abl"
            for t, (_, mf, ms) in zip(tt, sol):
                vals = [np.interp(np.log(t), np.log(np.maximum(d["series_t"][1:], 1e-30)), d[k][1:], left=np.nan)
                        for d in runs for k in ("m_heat", "m_shock")]
                rows.append([round(float(np.nanmean(vals[0::2]) / mf), 4) if np.isfinite(np.nanmean(vals[0::2])) else None,
                             round(float(np.nanmean(vals[1::2]) / ms), 4) if np.isfinite(np.nanmean(vals[1::2])) else None])
            records.append(dict(kind="fronts", start=start, run=key_, rows=rows))
    out = REPO / "results" / "final" / test / "figures" / "slider"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "slider_data.json"
    with open(path, "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(r, allow_nan=False) for r in records) + "\n]\n")
    html = (REPO / "src" / "test_misalignment" / "slider_template.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(html.replace("__TITLE__", PLAIN[test]), encoding="utf-8")
    print(f"  wrote   {path.relative_to(REPO)} ({path.stat().st_size / 1e6:.1f} MB)")


# --------------------------------------------------------------------------- convergence
def metrics(test, runs, t):
    """(heat front, shock, median rho, median entropy) of the runs' mean profile, over the solution's; None if absent."""
    s = solver(test)
    hs, ps = s.heat_solver, s.shock_solver
    g = gamma(test)
    if not runs or min(abs(np.log(frame(d, t)[0] / t)) for d in runs) > 0.03:
        return None
    mf = float(hs.ablated_mass(time=t))
    ms = float(np.ravel(ps.shocked_mass(time=t))[0])
    st = lambda d, k: np.interp(np.log(t), np.log(np.maximum(d["series_t"][1:], 1e-30)), d[k][1:])
    mh = np.nanmean([st(d, "m_heat") for d in runs])
    msh = np.nanmean([st(d, "m_shock") for d in runs])
    rr, aa = [], []
    for d in runs:
        t0, m, rho, p, u, T, _ = frame(d, t)
        mc = m - 0.5 * np.diff(m, prepend=0.0)
        sh = (mc > 1.5 * mf) & (mc < 0.97 * min(ms, msh))
        if sh.sum() < 3:
            continue
        ref = ps.solve(mass=np.asarray(mc[sh], float), time=t0)
        rr.append(np.median(rho[sh] / ref["density"]))
        aa.append(np.median((p[sh] / rho[sh]**g) / (ref["pressure"] / ref["density"]**g)))
    return mh / mf, msh / ms, float(np.mean(rr)), float(np.mean(aa))


CONV_PAIRS = (("cold_chi1000", "cold_chi1000_h2"), ("seeded_2T", "seeded_2T_h2"), ("seeded_imc1", "seeded_imc1_h2"))


def convergence(tests=("test1", "test2", "test4", "test5", "test6")):
    """Halved-mesh differences and IMC seed spread, written to results/final/convergence.md."""
    lines = ["# Convergence", "", "Halved cell masses (h/2) against the base mesh: difference of the ratios to the solution "
             "(h/2 minus h). Seeds: standard deviation of single-seed ratios (relay_imc1..3).", "",
             "| test | t [ns] | runs | Δ heat front | Δ shock | Δ ρ shocked | Δ entropy shocked |", "|---|---|---|---|---|---|---|"]
    for test in tests:
        for t_ns in sorted({2.0, T_END[test] * 1e9}):
            t = t_ns * 1e-9
            for a, b in CONV_PAIRS:
                da, db = _load_npz(run_file(test, a)), _load_npz(run_file(test, b))
                if da is None or db is None:
                    continue
                ma, mb = metrics(test, [da], t), metrics(test, [db], t)
                if ma is None or mb is None:
                    continue
                lines.append(f"| {test} | {t_ns:g} | {a} vs h/2 | " + " | ".join(f"{y - x:+.4f}" for x, y in zip(ma, mb)) + " |")
            seeds = [d for d in (_load_npz(run_file(test, f"relay_imc{k}")) for k in (1, 2, 3)) if d is not None]
            if len(seeds) > 1:
                ms_ = [metrics(test, [d], t) for d in seeds]
                ms_ = [m for m in ms_ if m is not None]
                if len(ms_) > 1:
                    sd = np.std(np.array(ms_), axis=0, ddof=1)
                    lines.append(f"| {test} | {t_ns:g} | relay IMC, {len(ms_)} seeds (σ) | " + " | ".join(f"{x:.4f}" for x in sd) + " |")
    text = "\n".join(lines) + "\n"
    (REPO / "results" / "final" / "convergence.md").write_text(text, encoding="utf-8")
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="+")
    ap.add_argument("--only", choices=("final", "fronts", "table", "slider", "readme", "convergence"))
    a = ap.parse_args(argv)
    if a.only == "convergence":
        convergence(tuple(a.tests))
        return
    for test in a.tests:
        for what, fn in (("table", table), ("final", fig_final), ("fronts", fig_fronts), ("slider", slider_data),
                         ("readme", readme)):
            if a.only in (None, what):
                fn(test)



# --------------------------------------------------------------------------- per-test explanation
EXPLAIN = {
    "test1": dict(
        uses=["30 K target (cold-target limit of the solution)", "graded surface mesh (first cell 1e-4 mg/cm^2)",
              "relay start at 0.1 ns (t/t_eq = 6.7 on the solution): chi = 1000 to 0.1 ns, then chi = 1 / IMC",
              "late time (20 ns) where the patch indicator Pi - 1 falls from 0.027 to 0.015"],
        not_used=["calibrated baths: the gold surface is in equilibrium after ~0.1 ns (T_rad/T_m = 1.003 at 2 ns), "
                  "so the paper bath already delivers the solution's flux; calibration changes the fronts by < 2%",
                  "analytic start: it imposes the patched profile with its pressure step at m_f; the 2T code relaxes "
                  "from it and leaves entropy marks down to 0.82 of the solution's"],
        why="Gold is opaque and strongly coupled: equilibrium is reached by ~10 ps. The remaining 3.5-5% entropy "
            "deficit of the shocked matter at 2 ns is the patching error (Pi - 1 = 0.027), present identically in the "
            "one-temperature limit (~1% more is the matter shocked before t/t_eq ~ 7), and it shrinks toward 20 ns as Pi -> 1."),
    "test2": dict(
        uses=["30 K target", "graded surface mesh", "relay start at 0.2 ns (t/t_eq = 9.8)", "late time (20 ns)"],
        not_used=["calibrated baths (gold, equilibrium)", "analytic start (patched-profile marks)"],
        why="The rising surface temperature keeps the shocked pressure profile nearly flat (tau_s = -0.12), so Pi - 1 "
            "= 0.006 although m_f/m_s = 8%: the patch is nearly exact and the test is the cleanest benchmark of the set."),
    "test3": dict(
        uses=["30 K target", "graded surface mesh (first cell 1e-4 mg/cm^2, 3% growth)", "0.3% growth in the shocked region",
              "relay start at 0.1 ns (chi = 1000 to 0.1 ns, then chi = 1 / IMC)"],
        not_used=["calibrated baths (gold, equilibrium)", "late time: Pi - 1 < 1e-3, the patch is exact"],
        why="omega = +1/2: the shock sweeps ~200 times the ablated mass, so the matter shocked during the "
            "non-equilibrium first ~0.1 ns is 21% of the shocked mass and fills half of a log-mass plot. Its entropy "
            "deficit (0.83 diffusion, 0.79 IMC) is frozen in the adiabatic shocked region. Equilibrium from the start "
            "removes it completely; the patch is exact here."),
    "test4": dict(
        uses=["30 K target", "graded surface mesh", "relay start at 0.3 ns (m_f ~ m_s before 0.1 ns)",
              "late time (50 ns): Pi - 1 falls from 0.20 to 0.047"],
        not_used=["calibrated baths: the flux-calibrated bath halves the shock gap but moves the heat front and the "
                  "front pressure further off; no drive reconciles a structural error",
                  "analytic start: the patched profile carries a 20% pressure step at m_f; its relaxation leaves "
                  "entropy 0.70 of the solution's"],
        why="omega = -1/2: the medium is light near the surface and the piston sweeps little mass, so m_f/m_s = 28% and "
            "the patched solution's pressure at the cut is 1.20 p_f. The simulations (diffusion, IMC and the "
            "one-temperature limit alike) have their shock 12% behind and the shocked entropy 20% below the patched "
            "solution: this is the patch, not the codes. It converges slowly, as m_f/m_s ~ t^-0.42."),
    "test5": dict(
        uses=["30 K target", "graded surface mesh", "relay start at 1.5 ns (t/t_eq = 7.9; surface 4.1)",
              "flux-calibrated bath for the cold start at 2 ns", "late time (50 ns)"],
        not_used=["T-calibrated bath: forcing the matter at the surface to T_s puts the radiation at 1.06 T_s and "
                  "overdrives the ablation (+24% energy)",
                  "analytic start before ~1.3 ns: the seeded equilibrium decays to the cold start's non-equilibrium"],
        why="Copper's ablated plasma is marginally thin (optical depth ~3 at 2 ns) and its coupling slow: t/t_eq "
            "reaches 7 only at 1.3 ns. At 2 ns the paper bath leaves the matter 6% colder than the radiation at the "
            "surface and the energy 10% short; the flux-calibrated bath delivers the solution's energy. From the relay "
            "at 1.5 ns the runs stay in equilibrium. What remains at 2 ns (shock 1.6% behind, shocked entropy 3.5% low) is "
            "mostly the patch (1 - 1/Pi = 3%); at 50 ns the relayed runs keep a ~1% larger entropy deficit than the "
            "one-temperature limit, the imprint of the finite coupling just after the relay. IMC's heat front is ~1% "
            "behind diffusion's at late times: the ablated copper is only a few optical depths thick."),
    "test6": dict(
        uses=["30 K target", "graded surface mesh", "relay / analytic start at 2 ns (t/t_eq = 7.5)",
              "flux-calibrated bath for the cold start at 2 ns", "late time (50 ns)"],
        not_used=["T-calibrated bath (overdrives: heat front +14%, front pressure +30%)",
                  "start at 0.1 ns (t/t_eq = 0.6): relaxes to non-equilibrium within ~1 ns"],
        why="Aluminum is the least coupled material: its solution is self-consistent only after ~2 ns, i.e. at the "
            "paper's time itself. The paper-time comparison therefore needs the flux-calibrated bath; the late-time "
            "comparison uses the relay at 2 ns. At 2 ns the shock is 3% behind and the shocked entropy 7% low at any "
            "coupling, consistent with the patch (1 - 1/Pi = 5.6%); at 50 ns the one-temperature limit is within 2% "
            "(shock) and 4.6% (entropy), the relayed runs keep ~2% more entropy deficit (finite coupling after the "
            "relay), and IMC's heat front is ~1% behind diffusion's (marginally thin ablated layer)."),
}


def readme(test):
    e = EXPLAIN[test]
    tab = (REPO / "results" / "final" / test / "figures" / "table.md")
    lines = [f"# {PLAIN[test]}: final comparison with the semi-analytic solution", "",
             f"![final](final_{test}.png)", "", "## Why this test needs what it needs", "", e["why"], "",
             "**Corrections used**", ""] + [f"- {x}" for x in e["uses"]] + ["", "**Not used, and why**", ""] + \
            [f"- {x}" for x in e["not_used"]] + ["", "## Fronts against time", "", "![fronts](fronts.png)", "",
             "## Numbers", "", tab.read_text(encoding="utf-8").split("\n", 2)[2] if tab.exists() else "", "",
             "## Reproduce", "", "```", f"uv run python -m test_misalignment.final_results --queue {test} --jobs 2",
             f"uv run python -m test_misalignment.final_figures {test}", "```",
             "Every run is cached as `results/final/" + test + "/runs/<run>.npz` with `<run>.json` (configuration, "
             "command); cached runs are never recomputed. Interactive slider: `slider/index.html`."]
    out = REPO / "results" / "final" / test / "figures" / "README.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
