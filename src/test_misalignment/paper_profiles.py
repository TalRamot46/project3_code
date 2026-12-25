"""Paper figures: the profiles of each test against the simulations, over the mass (left) and the position (right).

    uv run python -m test_misalignment.paper_profiles [test1 test2 ...]

One figure per test, 7 in wide: rows rho, T, u, p; left column versus the Lagrangian mass m (log), right column versus
the Eulerian position x.  The right column has two scales, joined at the initial surface x = 0: the blow-off (x < 0) and
the heat front and shock (x > 0).  Both are in um, with one label; the change of scale is marked by a break of the axis
and not by a line, which was mistaken for the heat front.  Insets enlarge T and u of the shocked region.  Line rule: IMC solid, all else dashed.

The analytic velocity of the ablated region includes the velocity of the heat front, u = u_heat + dx_f/dt (paper,
Sec. III D): the solver returns u_heat, the velocity in the frame of the front, but adds x_f(t) to the positions.
Output: PAPER_FIGS (default ../subsonic_self_similar_paper/figs)/Test<N>_profiles_sim.pdf.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter, AutoMinorLocator

from test_misalignment import final_figures as FF
from test_misalignment import final_results as F
from test_misalignment import final_tests_figures as G

OUT = os.environ.get("PAPER_FIGS", str(F.REPO.parent / "subsonic_self_similar_paper" / "figs"))
KEYS = (("rho", "rho", 1.0), ("T", "T_material", 1 / G.K_EV), ("u", "u", 1e-5), ("p", "p", 1e-12))
IMC_LW, DASH_LW, DASH_ON, DASH_OFF = 1.9, 1.25, 5.6, 7.6


def front_velocity(s, t, h=1e-4):
    """dx_f/dt [cm/s] of the patched solution."""
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0]); mf = float(s.heat_solver.ablated_mass(time=t))
    grid = np.array([0.5 * mf, 0.9 * mf, mf + 0.3 * (ms - mf), mf + 0.6 * (ms - mf), mf + 0.8 * (ms - mf), 2 * ms])
    x = [float(np.ravel(s.solve(mass=grid, time=t * (1 + k * h))["heat_position"])[0]) for k in (-1, 1)]
    return (x[1] - x[0]) / (2 * h * t)


def analytic(test, t, m_hi):
    """dict(m, x, rho, T, u, p) of the patched solution, cgs, u in the laboratory frame; cold material beyond the shock."""
    s, case = G.analytic_solver(test), FF.case_of(test)
    mf = float(s.heat_solver.ablated_mass(time=t)); ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    heat = np.unique(np.r_[np.geomspace(0.3e-5, 0.9 * mf, 1500), mf * (1 - np.geomspace(1e-1, 1e-7, 400))])
    shock = np.unique(np.r_[mf * (1 + np.geomspace(1e-7, 1e-1, 200)), np.geomspace(1.1 * mf, ms, 1200, endpoint=False)])
    m = np.r_[heat, shock]; r = s.solve(mass=m, time=t)
    u = np.array(r["velocity"], float); u[: heat.size] += front_velocity(s, t)
    w = case.omega; ma = np.geomspace(ms, 2 * m_hi, 300)
    xa = ((1 - w) * ma / case.rho0) ** (1 / (1 - w)); ra = case.rho0 * xa ** (-w); T0 = case.T_initial_Kelvin
    pa = case.r * ra * case.f_Kelvin * T0**case.beta_Rosen * ra ** (-case.mu)
    join = lambda a, b: np.r_[np.asarray(a, float), b]
    out = dict(m=join(m, ma), x=join(r["position"], xa), rho=join(r["density"], ra), T=join(r["temperature"], 0 * ma + T0),
               u=join(u, 0 * ma), p=join(r["pressure"], pa))
    return out, mf, ms, float(np.ravel(r["heat_position"])[0]), float(np.ravel(r["shock_position"])[0])


def positions(test, t, physics):
    """Cell-centre positions of the frame that G.run_frame picks."""
    if test == "test3":
        d = np.load(G.test3_run(physics, t)); k = int(np.argmin(np.abs(np.log(d["t"] / t)))); return d["x"][k][: int(d["ncell"][k])].astype(float)
    d = np.load(F.run_path(test, f"cold_{F.paper_run(physics)}")); k = int(np.argmin(np.abs(np.log(np.maximum(d["t"], 1e-30) / t))))
    return d["x"][k].astype(float)


def run(test, t, physics):
    try:
        t0, mc, q = G.run_frame(test, t, physics)
    except (FileNotFoundError, KeyError):
        return None
    x = positions(test, t, physics)
    assert x.size == mc.size, (test, physics, x.size, mc.size)
    return dict(m=mc, x=x, rho=q["rho"], T=q["T_material"], u=q["u"], p=q["p"], t=t0)


def dashed(ax, X, Y, k, lw=DASH_LW, on=DASH_ON, off=DASH_OFF, **kw):
    """Y(X) dashed; the pattern of the k-th curve is shifted by k/3 period, and is measured along the running median of
    the curve (final_tests_figures.plot_dashed), so that coincident curves lie side by side."""
    from scipy.ndimage import median_filter
    lo, hi = ax.get_xlim(); ok = np.isfinite(X) & np.isfinite(Y); X, Y = X[ok], Y[ok]
    if ax.get_xscale() == "log": pos = X > 0; X, Y = X[pos], Y[pos]
    i0, i1 = max(np.searchsorted(X, lo) - 1, 0), min(np.searchsorted(X, hi) + 1, X.size); X, Y = X[i0:i1], Y[i0:i1]
    if X.size < 2: return
    pt = 72.0 / ax.figure.dpi; x, y = ax.transData.transform(np.c_[X, Y]).T * pt
    ys = median_filter(y, size=15, mode="nearest"); s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(ys)))]
    P = on + off; xs, qs = [], []
    for a in np.arange(-1, np.ceil(s[-1] / P) + 1) * P + k * P / 3:
        a, b = max(a, s[0]), min(a + on, s[-1])
        if b <= a: continue
        i = (s > a) & (s < b)
        xs += [np.interp(a, s, x), *x[i], np.interp(b, s, x), np.nan]; qs += [np.interp(a, s, y), *y[i], np.interp(b, s, y), np.nan]
    xy = ax.transData.inverted().transform(np.c_[xs, qs] / pt)
    ax.plot(xy[:, 0], xy[:, 1], "-", solid_capstyle="butt", lw=lw, **kw)


def axis_break(ax, d=2.6, gap=2.2):
    """Two short slashes on the lower and the upper axis at the left end of ax, where the scale of x changes [points]."""
    from matplotlib.transforms import ScaledTranslation
    dpi = ax.figure.dpi_scale_trans
    for y in (0, 1):
        ax.plot([0], [y], transform=ax.transAxes, marker="s", ms=gap, mew=0, color="white", clip_on=False, zorder=20)
        for s in (-0.5, 0.5):
            tr = ax.transAxes + ScaledTranslation(s * gap / 72, 0, dpi)
            ax.plot([0], [y], transform=tr, marker=[(-0.35, -1), (0.35, 1)], ms=2 * d, mew=0.8, color="black", ls="none", clip_on=False, zorder=21)


def figure(test):
    t = G.TIMES[test]
    G.analytic_solver(test); FF.case_of(test)                       # these reset rcParams: load before the style
    dif, imc, sn = run(test, t, "2T"), run(test, t, "imc1"), run(test, t, "sn8")
    s = G.analytic_solver(test); ms = float(np.ravel(s.shock_solver.shocked_mass(time=dif["t"]))[0])
    m_hi = G.nice_ceiling(1.1 * ms * 1e3)
    sol, mf, ms, xf, xs = analytic(test, dif["t"], m_hi * 1e-3)
    import paper_style as ps
    with plt.rc_context(ps.RC):
        _draw(test, t, sol, dif, imc, sn, mf, ms, xf, xs, m_hi, ps)


def _draw(test, t, sol, dif, imc, sn, mf, ms, xf, xs, m_hi, ps):
    n = int(test[-1])
    fig = plt.figure(figsize=(7.0, 5.65))                        # with the tracer figure it fills one page
    outer = fig.add_gridspec(4, 2, wspace=0.25, hspace=0.24, width_ratios=[1, 1.12])
    curves = [("Transport $S_N$", "blue", 2, 3.5, sn), ("Diffusion", "#00b400", 1, 3, dif), ("Analytic", "red", 0, 4, sol)]
    curves = [c for c in curves if c[4] is not None]
    labels = dict(rho=ps.lab(r"\rho", "g/cm^3"), T=ps.lab("T", "eV"), u=ps.lab("u", "km/s"), p=ps.lab("p", "Mbar"))
    xl_sc = 1e4
    x_lo = float(np.interp(G.M_LO * 1e-3, sol["m"], sol["x"]))
    pending = []
    for i, (key, _, sc) in enumerate(KEYS):
        am = fig.add_subplot(outer[i, 0]); inner = outer[i, 1].subgridspec(1, 2, wspace=0.0)
        al, ar = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        am.set_xscale("log"); am.set_xlim(G.M_LO, m_hi); al.set_xlim(1.02 * x_lo * xl_sc, 0.0); ar.set_xlim(0.0, 1.16 * xs * 1e4)
        G.mass_axis(am, m_hi); am.set_xlabel("")
        vals = []
        for c in (sol, dif) + ((imc,) if imc is not None else ()):
            w = (c["m"] * 1e3 >= G.M_LO) & (c["m"] * 1e3 <= m_hi); vals.append(c[key][w] * sc)
        v = np.concatenate(vals); v = v[np.isfinite(v)]
        if key == "rho":
            v = v[v > 0]; lim = (10.0 ** np.floor(np.log10(v.min())), 10.0 ** np.ceil(np.log10(v.max() * 1.3)))
        else:
            pad = 0.06 * (v.max() - v.min()); lim = (v.min() - pad, v.max() + pad)
        for a in (am, al, ar):
            if key == "rho": a.set_yscale("log")
            a.set_ylim(*lim); a.grid(True, which="major", ls=":", lw=0.5, color="0.6", alpha=1)
        if key == "rho":
            lo, hi = (int(round(np.log10(z))) for z in lim); step = 2 if hi - lo > 5 else 1
            for a in (am, al, ar):
                a.set_yticks([10.0**d for d in range(lo, hi + 1) if (hi - d) % step == 0])
                a.yaxis.set_minor_locator(matplotlib.ticker.FixedLocator([10.0**d for d in range(lo, hi + 1)])); a.yaxis.set_minor_formatter(NullFormatter())
        else:
            for a in (am, al, ar): a.yaxis.set_major_locator(MaxNLocator(5)); a.yaxis.set_minor_locator(AutoMinorLocator(2))
        al.spines["right"].set_visible(False); ar.spines["left"].set_visible(False); axis_break(ar)
        al.tick_params(right=False, which="both"); ar.tick_params(left=False, labelleft=False, which="both")
        al.xaxis.set_major_locator(MaxNLocator(3, prune="upper")); ar.xaxis.set_major_locator(MaxNLocator(4, prune="upper"))
        for a in (al, ar): a.xaxis.set_minor_locator(AutoMinorLocator(2))
        am.set_ylabel(labels[key]); al.set_ylabel(labels[key], labelpad=2)
        if i < 3:
            for a in (am, al, ar): a.tick_params(labelbottom=False)
        else:
            am.set_xlabel(ps.lab("m", "mg/cm^2")); al.set_xlabel(ps.lab("x", r"{\mu}m"), x=1.0, ha="center")
        am.text(0.0, 1.03, f"({'abcd'[i]})", transform=am.transAxes, fontsize=ps.LETTER_SIZE, va="bottom", ha="left")
        al.text(0.0, 1.03, f"({'efgh'[i]})", transform=al.transAxes, fontsize=ps.LETTER_SIZE, va="bottom", ha="left")
        pending += [(am, "m", 1e3, key, sc, 1.0), (al, "x", xl_sc, key, sc, 1.0), (ar, "x", 1e4, key, sc, 1.0)]
        if key in ("T", "u"):                                       # the shocked region, enlarged
            front = np.log(mf * 1e3 / G.M_LO) / np.log(m_hi / G.M_LO)    # the inset of T ends to the left of the front
            box = [0.115, 0.18, min(0.43, front - 0.165), 0.45] if key == "T" else [0.52, 0.2, 0.44, 0.45]
            q = am.inset_axes(box); q.set_xscale("log"); q.set_xlim(0.8 * mf * 1e3, m_hi)
            w = (sol["m"] > 1.002 * mf) & (sol["m"] < ms); top = np.nanmax(sol[key][w]) * sc
            q.set_ylim(*((0, 1.45 * top) if key == "T" else (-1.1 * top, 1.45 * top)))
            q.tick_params(labelsize=6.5, length=2.5, pad=1.5); q.tick_params(which="minor", length=1.4)
            q.yaxis.set_major_locator(MaxNLocator(3)); q.yaxis.set_minor_locator(AutoMinorLocator(2))
            q.xaxis.set_major_locator(LogLocator(base=10, numticks=6)); q.xaxis.set_minor_formatter(NullFormatter())
            q.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); q.grid(False); q.set_zorder(8)
            pending.append((q, "m", 1e3, key, sc, 0.8))
        if i == 0: leg_ax = am
    handles = [Line2D([], [], color="black", lw=IMC_LW, label="Transport IMC")] if imc is not None else []
    handles += [Line2D([], [], color=c, lw=DASH_LW, ls=(0, (DASH_ON / DASH_LW, 0.6 * DASH_OFF / DASH_LW)), label=l) for l, c, *_ in curves]
    leg = leg_ax.legend(handles=handles, loc="upper left", handlelength=2.6, borderpad=0.3, fontsize=7.8, labelspacing=0.15); leg.set_zorder(9)
    fig.text(0.5, 0.955, f"Test {n}", ha="center", va="bottom", fontsize=ps.TITLE_SIZE)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.07, top=0.93)
    fig.canvas.draw()
    for ax in [p[0] for p in pending if p[0].get_xlim()[0] == 0.0]:       # no grid line at the joint x = 0
        ax.xaxis.grid(False); [ax.axvline(v, ls=":", lw=0.5, color="0.6", zorder=0.5) for v in ax.get_xticks() if 0 < v < ax.get_xlim()[1]]
    for ax, xk, xsc, key, sc, f in pending:
        lims = ax.get_xlim(), ax.get_ylim()
        if imc is not None: ax.plot(imc[xk] * xsc, imc[key] * sc, "-", color="black", lw=IMC_LW * f, zorder=2)
        for _, color, k, z, c in curves:
            dashed(ax, c[xk] * xsc, c[key] * sc, k, lw=DASH_LW * f, on=DASH_ON * f, off=DASH_OFF * f, color=color, zorder=z)
        ax.set(xlim=lims[0], ylim=lims[1])
    os.makedirs(OUT, exist_ok=True); path = os.path.join(OUT, f"Test{n}_profiles_sim.pdf")
    fig.savefig(path); fig.savefig(path[:-4] + ".png", dpi=110) if os.environ.get("PNG") else None; plt.close(fig)
    print(f"wrote {path}: x_f = {xf*1e4:.4g} um, x_s = {xs*1e4:.4g} um, x({G.M_LO} mg/cm2) = {x_lo*1e4:.5g} um", flush=True)


if __name__ == "__main__":
    for test in (sys.argv[1:] or list(G.TIMES)):
        figure(test)
