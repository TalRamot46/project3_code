"""Paper figures of the fits, fronts, Eulerian profiles, tracer paths and bath temperature, in the figure style of the
paper (src/paper_style.py): Times throughout, inward ticks on all sides, dotted grid, framed legend, small "Test N"
title.  Vector PDF at the journal's full text width (7 in).  The per-test docs keep their own figures (figs.py).
Velocities of the ablated region are in the laboratory frame: u_heat + dx_f/dt (paper, Sec. III D).

    uv run python paper_figs.py 1 2 3 4 5 6           # from src/fitting/test_docs
Output: subsonic_self_similar_paper/figs/ (override with PAPER_FIGS):
  Test<k>_fits.pdf (k = 1, 2, 5, 6), Test34_shock_fits.pdf, Test<k>_fronts.pdf, Test<k>_profiles_x.pdf,
  Test<k>_tracers.pdf (all tests: paths of the mass elements, and T_bath and T_s).
  NO_TITLES=1 drops the "Test N" titles.  ONLY=tracers draws this figure alone.
"""
import bootstrap  # noqa: F401  (sys.path)
import os, sys, logging
logging.disable(logging.CRITICAL)
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fits
from compute import compute, fit_funcs, YC, NS, KPH
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..")))
import paper_style as ps

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_FIGS = os.environ.get("PAPER_FIGS", os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "subsonic_self_similar_paper", "figs")))
TITLES = os.environ.get("NO_TITLES", "0") != "1"
W, WC = 7.0, 3.4                                  # full text width, column width [in]
RC = dict(ps.RC)
C_REF, C_FIT, C_BAND = "black", "#e00000", "#9ecae1"
NAMES = dict(V=r"\tilde v", U=r"\tilde u", P=r"\tilde p", T=r"\tilde T")
SHOCK_FAM = dict(V="piston", U="blend", P="blend", T="piston")
LETTERS = "abcdefghijklmnop"
ERR = "rel. error"

def _letter(a, i):
    a.text(0.0, 1.03, f"({LETTERS[i]})", transform=a.transAxes, fontsize=ps.LETTER_SIZE, va="bottom", ha="left")

def _logticks(a, labels):
    a.set_xticks([1e-6, 1e-4, 1e-2, 1.0])
    a.set_xticklabels([r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", r"$1$"] if labels else [])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

ERR_TOP = 1e-3                                       # lowest top of the relative-error axes

def _errax(e, ylo):
    top = max((np.nanmax(np.abs(l.get_ydata())) for l in e.lines if len(l.get_ydata()) > 2), default=0.0)
    ERR_TOP_ = max(ERR_TOP, 10.0**np.ceil(np.log10(top))) if top > 0 else ERR_TOP   # first decade above the largest error
    e.set_ylim(ylo, ERR_TOP_)
    dec = list(range(int(round(np.log10(ylo))), int(round(np.log10(ERR_TOP_))) + 1))
    dec = dec[::-1][::2][::-1] if len(dec) > 4 else dec          # at most four labelled decades, the top one always
    e.set_yticks([10.0**d for d in dec]); e.set_yticklabels([rf"$10^{{{d}}}$" for d in dec])
    e.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

def _title(fig, text, y=1.0):
    if TITLES:
        fig.text(0.5, y, ps.title(text), ha="center", va="bottom", fontsize=ps.TITLE_SIZE)

def _sub_rows(R, ax_p, ax_e, i0):
    sp = R["sub_prof"]
    if "prof" not in R:
        fit_funcs(R)
    for i, v in enumerate("VUPT"):
        yl = np.geomspace(1e-6, YC, 120)
        Fl = R["h"].get_self_similar_profiles(xsi_vec=yl * R["h"].xsi_f)[v]
        y = np.r_[yl, sp["y"]]; F = np.r_[Fl, sp[v]]; Ff = R["prof"](v, y)
        a = ax_p[i]; a.plot(y, F, c=C_REF, label="solver"); a.plot(y, Ff, "--", c=C_FIT, lw=1.6, label="fit")
        a.axvline(YC, c="0.45", lw=0.9, ls="-."); a.set_xscale("log"); _logticks(a, False)
        if v in "VP": a.set_yscale("log")
        a.set_ylabel(f"${NAMES[v]}$"); _letter(a, i0 + i)
        e = ax_e[i]; e.loglog(y, np.abs(Ff / F - 1) + 1e-12, c=C_FIT, lw=1.3)
        e.axvline(YC, c="0.45", lw=0.9, ls="-."); _logticks(e, True); _errax(e, 1e-6); e.set_xlabel(r"$y=m/m_f$")
    ax_p[3].legend(loc="lower left", handlelength=1.6, borderpad=0.35); ax_e[0].set_ylabel(ERR)

def _shock_rows(R, ax_p, ax_e, i0, legend=False):
    sp, sf = R["shock_prof"], R["shock_fit"]
    yh = [R["sc"]["yhat"] * (t / NS)**float(R["E"]["yhat"]) for t in (0.1e-9, 2e-9 if R["k"] in (1, 2) else 50e-9)]
    for i, v in enumerate("VUPT"):
        y = sp["y"]; F = sp[v]; Ff = fits.ev(SHOCK_FAM[v], sf[v], y)
        a = ax_p[i]; a.plot(y, F, c=C_REF, label="solver"); a.plot(y, Ff, "--", c=C_FIT, lw=1.6, label="fit")
        a.axvspan(min(yh), max(yh), color=C_BAND, alpha=0.5, lw=0); a.set_xscale("log"); _logticks(a, False)
        if v in "VT": a.set_yscale("log")
        a.set_ylabel(f"${NAMES[v]}_{{\\rm sh}}$"); _letter(a, i0 + i)
        e = ax_e[i]; e.loglog(y, np.abs(Ff / F - 1) + 1e-12, c=C_FIT, lw=1.3)
        _logticks(e, True); _errax(e, 1e-7); e.set_xlabel(r"$y_s=m/m_s$")
    if legend: ax_p[0].legend(loc="upper left", handlelength=1.6, borderpad=0.35)
    ax_e[0].set_ylabel(ERR)

def _blocks(n, height_per_block=3.5):
    hr = []
    for b in range(n):
        hr += [3, 1.25] + ([0.95] if b < n - 1 else [])
    fig, ax = plt.subplots(len(hr), 4, figsize=(W, height_per_block * n),
                           gridspec_kw=dict(height_ratios=hr, hspace=0.1, wspace=0.8))
    rows = []
    for b in range(n):
        r0 = 3 * b; rows.append((ax[r0], ax[r0 + 1]))
        if b < n - 1:
            for a in ax[r0 + 2]: a.set_visible(False)
        for a in ax[r0]: a.tick_params(labelbottom=False)
    return fig, rows

def fits_figure(R, path):
    with plt.rc_context(RC):
        fig, rows = _blocks(2)
        _sub_rows(R, *rows[0], 0); _shock_rows(R, *rows[1], 4)
        _title(fig, R["meta"]["name"], y=0.925)
        fig.savefig(path); plt.close(fig)

def shock_fits_figure(Rs, path):
    with plt.rc_context(RC):
        fig, rows = _blocks(len(Rs))
        for b, R in enumerate(Rs):
            _shock_rows(R, *rows[b], 4 * b, legend=(b == 0))
        _title(fig, "Tests 3 and 4", y=0.925)
        fig.savefig(path); plt.close(fig)

def fronts_figure(R, path):
    F = fit_funcs(R); s = R["s"]
    tc = NS * (1 / R["sc"]["yhat"])**(1 / float(R["E"]["yhat"]))
    t = np.geomspace(max(0.05e-9, 1.5 * tc), 2e-9, 40)
    ref = {k: [] for k in ("x_af", "x_p", "x_s")}
    for ti in t:
        mf = s.heat_solver.ablated_mass(time=ti); ms = s.shock_solver.shocked_mass(time=ti)
        r = s.solve(mass=np.array([mf * 0.5, mf * 0.9, mf + 0.2 * (ms - mf), mf + 0.5 * (ms - mf), mf + 0.9 * (ms - mf)]), time=ti)
        ref["x_af"].append(r["heat_position"]); ref["x_p"].append(r["piston_position"]); ref["x_s"].append(r["shock_position"])
    keys = (("x_af", "red", "$x_f$"), ("x_p", "green", "$x_p$"), ("x_s", "blue", "$x_s$"))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw=dict(wspace=0.5))
        for key, c, lab in keys:
            for a in (ax[0], ax[2]):
                a.plot(t / NS, np.array(ref[key]) * 1e4, c=c, lw=2.2, alpha=0.55, label=lab if a is ax[0] else None)
                a.plot(t / NS, F[key](t) * 1e4, "--", c="k", lw=1.0)
        ax[0].plot(t / NS, F["x_yc"](t) * 1e4, ":", c="purple", lw=1.8, label=f"$y={YC}$")
        ax[0].legend(loc="lower left")
        mf = [s.heat_solver.ablated_mass(time=ti) for ti in t]; ms = [s.shock_solver.shocked_mass(time=ti) for ti in t]
        ax[1].loglog(t / NS, mf, c="red", lw=2.2, alpha=0.55, label="$m_f$"); ax[1].loglog(t / NS, ms, c="blue", lw=2.2, alpha=0.55, label="$m_s$")
        ax[1].loglog(t / NS, R["sc"]["mf"] * (t / NS)**float(R["E"]["mf"]), "--k", lw=1.0)
        ax[1].loglog(t / NS, R["sc"]["ms"] * (t / NS)**float(R["E"]["ms"]), "--k", lw=1.0)
        ax[1].legend(loc="upper left"); ax[1].set_xlim(t[0] / NS * 0.9, t[-1] / NS * 1.1)
        for a, yl in zip(ax, (ps.lab("x", r"{\mu}m"), ps.lab("m", "g/cm^2"), ps.lab("x", r"{\mu}m"))):
            a.set_xlabel(ps.lab("t", "ns")); a.set_ylabel(yl)
        for i, a in enumerate(ax): _letter(a, i)
        _title(fig, R["meta"]["name"], y=0.99)
        fig.savefig(path); plt.close(fig)

def front_velocity(R, t, h=1e-4):
    """dx_f/dt [cm/s]; x_f(t) of the patched solution."""
    F = fit_funcs(R)
    return float(F["x_af"](t * (1 + h)) - F["x_af"](t * (1 - h))) / (2 * h * t)

def profiles_x_figure(R, path, times=(0.5e-9, 1e-9, 2e-9)):
    F = fit_funcs(R); s = R["s"]
    cols = ["blue", "orange", "green"]
    labels = dict(rho=ps.lab(r"\rho", "g/cm^3"), u=ps.lab("u", "km/s"), p=ps.lab("p", "Mbar"), T=ps.lab("T", "HeV"))
    with plt.rc_context(RC):
        fig, axs = plt.subplots(2, 2, figsize=(W, 4.7), gridspec_kw=dict(wspace=0.32, hspace=0.36)); ax = axs.ravel()
        for t, c in zip(times, cols):
            mf = s.heat_solver.ablated_mass(time=t); ms = s.shock_solver.shocked_mass(time=t)
            m_sub = mf * np.unique(np.r_[np.geomspace(1e-3, YC, 80), np.linspace(YC, 0.999, 200)])
            m_sh = np.unique(np.concatenate([mf * (1 + np.geomspace(1e-4, 1e-1, 40)), np.geomspace(mf * 1.1, ms * 0.999, 250)]))
            m = np.concatenate([m_sub, m_sh]); ref = s.solve(mass=m, time=t)
            fs, fh = F["sub"](m_sub, t), F["shock"](m_sh, t)
            fit = {k: np.concatenate([fs[k], fh[k]]) for k in ("v", "u", "p", "T", "x")}
            vf = front_velocity(R, t) * 1e-5; lab_ = np.where(m < mf, vf, 0.0)            # frame of the front -> laboratory
            rv = dict(rho=ref["density"], u=ref["velocity"] * 1e-5 + lab_, p=ref["pressure"] * 1e-12, T=ref["temperature"] / KPH)
            fv = dict(rho=1 / fit["v"], u=fit["u"] + lab_, p=fit["p"], T=fit["T"])
            for j, key in enumerate(("rho", "u", "p", "T")):
                ax[j].plot(ref["position"] * 1e4, rv[key], c=c, lw=2.4, alpha=0.5, label=f"$t={t/NS:g}$ ns")
                ax[j].plot(fit["x"] * 1e4, fv[key], "--", c="k", lw=1.0, label="fit" if t == times[0] else None)
        for j, key in enumerate(("rho", "u", "p", "T")):
            ax[j].set_ylabel(labels[key]); ax[j].set_xlabel(ps.lab("x", r"{\mu}m")); _letter(ax[j], 3 + j)   # (d)-(g): under the fronts
            if key == "rho": ax[j].set_yscale("log")
            ax[j].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            xs_ = np.concatenate([np.asarray(l.get_xdata(), float) for l in ax[j].lines])
            lo_, hi_ = np.nanmin(xs_), np.nanmax(xs_)               # end the axis at the shock, not at a round 150-200 um
            ax[j].set_xlim(lo_ - 0.02 * (hi_ - lo_), hi_ + 0.04 * (hi_ - lo_))
        h_, l_ = ax[0].get_legend_handles_labels(); order = [i for i, l in enumerate(l_) if l != "fit"] + [l_.index("fit")]
        ax[2].legend([h_[i] for i in order], [l_[i] for i in order], loc="upper left")
        fig.savefig(path); plt.close(fig)

def paths_figure(R, path, n=100):
    """Paths of the mass elements over the whole blow-off (a) and in the shocked region (b), and the bath and surface
    temperatures (c).  The time axis of (a), (b) ends at the time of the profile figure: 2 ns in Tests 1-2, 50 ns in 3-6."""
    k = R["k"]; s = R["s"]; h = R["h"]; sh = s.shock_solver
    t_max = 2e-9 if k in (1, 2) else 50e-9
    mf2 = s.heat_solver.ablated_mass(time=t_max); ms2 = float(np.ravel(sh.shocked_mass(time=t_max))[0])
    masses = np.geomspace(0.02 * mf2, 1.2 * ms2, n)
    t = np.geomspace(1e-3, 1, 160) * t_max
    t = t[t > 1.1 * NS * R["sc"]["yhat"]**(-1 / float(R["E"]["yhat"]))]     # the patched solution needs m_f < m_s (Test 4)
    X, xf, xs = [], [], []
    for ti in t:                                   # one element in every region, so the solver always has all three
        mf = s.heat_solver.ablated_mass(time=ti); ms = float(np.ravel(sh.shocked_mass(time=ti))[0])
        extra = np.array([0.5 * mf, mf + 0.5 * (ms - mf), 2 * ms])
        allm = np.r_[extra, masses]; order = np.argsort(allm); inv = np.argsort(order)
        r = s.solve(mass=allm[order], time=ti)
        X.append(np.asarray(r["position"])[inv][3:]); xf.append(float(np.ravel(r["heat_position"])[0])); xs.append(float(np.ravel(r["shock_position"])[0]))
    w, r0 = R["sh"].omega, R["sh"].rho0; x0 = ((1 - w) * masses / r0)**(1 / (1 - w))      # at rest until the shock arrives
    X = np.vstack([x0, X]); xf = np.r_[0.0, xf]; xs = np.r_[0.0, xs]; T = np.r_[0.0, t] / NS
    late = t_max > 1e-8; units = (("mm", 10.0) if late else (r"{\mu}m", 1e4), (r"{\mu}m", 1e4))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw=dict(wspace=0.27, width_ratios=[1.12, 1, 1]))
        fig.subplots_adjust(left=0.06, right=0.985, bottom=0.17, top=0.87)
        for a, (unit, f) in zip(ax, units):
            a.plot(X * f, T, c="0.55", lw=0.45, zorder=1)
            a.plot(xf * f, T, c="red", lw=1.8, label="$x_f$", zorder=3); a.plot(xs * f, T, c="blue", lw=1.8, label="$x_s$", zorder=3)
            a.set_xlabel(ps.lab("x", unit)); a.set_ylabel(ps.lab("t", "ns")); a.set_ylim(0, t_max / NS)
        lo = float(np.nanmin(X)) * units[0][1]
        ax[0].set_xlim(1.02 * lo, max(0.12 * abs(lo), 1.6 * xs.max() * units[0][1])); ax[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        ax[0].legend(loc="lower left", handlelength=1.5, borderpad=0.35)
        ax[1].set_xlim(-0.06 * xs.max() * 1e4, 1.15 * xs.max() * 1e4); ax[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        c = ax[2]; tt = np.geomspace(1e-3 if not late else 1e-2, t_max / NS, 300) * NS
        c.semilogx(tt / NS, h.Tbath(time=tt) / KPH, c="red", label=r"$T_{\mathrm{bath}}$")
        c.semilogx(tt / NS, h.Tb * tt**h.tau / KPH, "--", c="black", label=r"$T_s$")
        c.set_xlabel(ps.lab("t", "ns")); c.set_ylabel(ps.lab("T", "HeV")); c.legend(loc="upper right" if k != 2 else "upper left", handlelength=1.8, borderpad=0.35)
        c.set_xlim(tt[0] / NS, tt[-1] / NS); y1, y2 = c.get_ylim(); c.set_ylim(y1 - 0.05 * (y2 - y1), y2 + 0.04 * (y2 - y1)); c.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
        for i, a in enumerate(ax): _letter(a, i)
        _title(fig, f"Test {k}", y=0.93)
        fig.savefig(path); plt.close(fig)

if __name__ == "__main__":
    os.makedirs(PAPER_FIGS, exist_ok=True)
    ks = list(map(int, sys.argv[1:])) or [1, 2, 3, 4, 5, 6]
    Rs = {}
    for k in ks:
        R = Rs[k] = compute(k)
        paths_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_tracers.pdf"))
        if os.environ.get("ONLY") == "tracers":
            print(f"Test {k}: tracers done", flush=True); continue
        if k in (1, 2, 5, 6):
            fits_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_fits.pdf"))
        if k in (1, 2):
            fronts_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_fronts.pdf"))
            profiles_x_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_profiles_x.pdf"))
        print(f"Test {k}: done", flush=True)
    if 3 in Rs and 4 in Rs and os.environ.get("ONLY") != "tracers":
        shock_fits_figure([Rs[3], Rs[4]], os.path.join(PAPER_FIGS, "Test34_shock_fits.pdf"))
        print("Tests 3-4 shock fits: done")
