"""Paper (Physics of Fluids) versions of the fit-quality figures.

Same data as figs.py (the per-test docs keep their own versions), restyled for the manuscript:
no titles, axis labels instead, larger fonts, serif/Computer Modern math, inward ticks, panel letters, vector PDF
at the journal's full text width (figure* = 7 in).  Output: subsonic_self_similar_paper/figs/ (override PAPER_FIGS).

    uv run python paper_figs.py 1 2 3 4 5 6     # from src/fitting/test_docs
Writes Test<k>_fits.pdf (ablated + shocked fits), Test<k>_fronts.pdf, Test<k>_profiles_x.pdf, and for Tests 3-4
(whose ablated region is Test 1's) Test34_shock_fits.pdf.
"""
import bootstrap  # noqa: F401  (sys.path)
import os, sys, logging
logging.disable(logging.CRITICAL)
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fits, subfit
from compute import compute, fit_funcs, YC, NS, KPH

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_FIGS = os.environ.get("PAPER_FIGS", os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "subsonic_self_similar_paper", "figs")))
W = 7.0                                    # PoF full text width [in]
STYLE = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 10, "axes.labelsize": 12, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
    "axes.linewidth": 0.8, "lines.linewidth": 1.5, "axes.grid": False,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.dpi": 300,
}
C_REF, C_FIT, C_BAND = "black", "#d62728", "#9ecae1"
NAMES = dict(V=r"\tilde v", U=r"\tilde u", P=r"\tilde p", T=r"\tilde T")
SHOCK_FAM = dict(V="piston", U="blend", P="blend", T="piston")
LETTERS = "abcdefghijklmnop"

def _letter(a, i):
    a.text(0.0, 1.03, f"({LETTERS[i]})", transform=a.transAxes, fontsize=10, va="bottom", ha="left")

def _logticks(a, labels):
    a.set_xticks([1e-6, 1e-4, 1e-2, 1.0])
    a.set_xticklabels([r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", r"$1$"] if labels else [])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

def _sub_rows(R, ax_p, ax_e, i0):
    """Ablated region on [1e-6, 1): solver (black) vs fit (red dashed); relative error below."""
    sp = R["sub_prof"]
    if "prof" not in R:
        fit_funcs(R)
    for i, v in enumerate("VUPT"):
        yl = np.geomspace(1e-6, YC, 120)
        Fl = R["h"].get_self_similar_profiles(xsi_vec=yl * R["h"].xsi_f)[v]
        y = np.r_[yl, sp["y"]]; F = np.r_[Fl, sp[v]]; Ff = R["prof"](v, y)
        a = ax_p[i]; a.plot(y, F, c=C_REF, label="solver"); a.plot(y, Ff, "--", c=C_FIT, lw=1.3, label="fit")
        a.axvline(YC, c="0.55", lw=0.8, ls=":"); a.set_xscale("log"); _logticks(a, False)
        if v in "VP": a.set_yscale("log")
        a.set_ylabel(f"${NAMES[v]}$"); _letter(a, i0 + i)
        e = ax_e[i]; e.loglog(y, np.abs(Ff / F - 1) + 1e-12, c=C_FIT, lw=1.1); e.set_ylim(1e-6, 1e-1)
        e.axvline(YC, c="0.55", lw=0.8, ls=":"); _logticks(e, True); e.set_xlabel(r"$y=m/m_f$")
        e.set_yticks([1e-6, 1e-4, 1e-2]); e.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_p[0].legend(loc="lower right"); ax_e[0].set_ylabel("rel. error")

def _shock_rows(R, ax_p, ax_e, i0, legend=False):
    """Shocked region on [1e-6, 1]: solver vs fit; blue band = range of y_hat(t) = m_f/m_s for 0.1-2 ns."""
    sp, sf = R["shock_prof"], R["shock_fit"]
    yh = [R["sc"]["yhat"] * (t / NS)**float(R["E"]["yhat"]) for t in (0.1e-9, 2e-9)]
    for i, v in enumerate("VUPT"):
        y = sp["y"]; F = sp[v]; Ff = fits.ev(SHOCK_FAM[v], sf[v], y)
        a = ax_p[i]; a.plot(y, F, c=C_REF, label="solver"); a.plot(y, Ff, "--", c=C_FIT, lw=1.3, label="fit")
        a.axvspan(min(yh), max(yh), color=C_BAND, alpha=0.45, lw=0); a.set_xscale("log"); _logticks(a, False)
        if v in "VT": a.set_yscale("log")
        a.set_ylabel(f"${NAMES[v]}_{{\\rm sh}}$"); _letter(a, i0 + i)
        e = ax_e[i]; e.loglog(y, np.abs(Ff / F - 1) + 1e-12, c=C_FIT, lw=1.1); e.set_ylim(1e-7, 1e-1)
        _logticks(e, True); e.set_xlabel(r"$y_s=m/m_s$")
        e.set_yticks([1e-6, 1e-4, 1e-2]); e.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if legend: ax_p[0].legend(loc="lower right")
    ax_e[0].set_ylabel("rel. error")

def _grid(nblocks):
    hr = [3, 1.25] * nblocks
    fig, ax = plt.subplots(2 * nblocks, 4, figsize=(W, 2.95 * nblocks + 0.2), sharex="col",
                           gridspec_kw=dict(height_ratios=hr, hspace=0.08, wspace=0.42))
    for b in range(1, nblocks):            # gap between blocks
        for a in ax[2 * b]:
            pos = a.get_position(); a.set_position([pos.x0, pos.y0 - 0.025, pos.width, pos.height])
    return fig, ax

def _blocks(n, height_per_block=3.45):
    """n blocks of (profile row, error row) with a spacer row between blocks."""
    hr = []
    for b in range(n):
        hr += [3, 1.25] + ([0.95] if b < n - 1 else [])
    fig, ax = plt.subplots(len(hr), 4, figsize=(W, height_per_block * n),
                           gridspec_kw=dict(height_ratios=hr, hspace=0.1, wspace=0.78))
    rows = []
    for b in range(n):
        r0 = 3 * b; rows.append((ax[r0], ax[r0 + 1]))
        if b < n - 1:
            for a in ax[r0 + 2]: a.set_visible(False)
        for a in ax[r0]: a.tick_params(labelbottom=False)
    return fig, rows

def fits_figure(R, path):
    with plt.rc_context(STYLE):
        fig, rows = _blocks(2)
        _sub_rows(R, *rows[0], 0); _shock_rows(R, *rows[1], 4)
        fig.savefig(path); plt.close(fig)

def shock_fits_figure(Rs, path):
    """Shocked-region fits of several tests stacked (Tests 3 and 4: their ablated region is Test 1's)."""
    with plt.rc_context(STYLE):
        fig, rows = _blocks(len(Rs))
        for b, R in enumerate(Rs):
            _shock_rows(R, *rows[b], 4 * b, legend=(b == 0))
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
    keys = (("x_af", "#d62728", "$x_f$"), ("x_p", "#2ca02c", "$x_p$"), ("x_s", "#1f77b4", "$x_s$"))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw=dict(wspace=0.45))
        for key, c, lab in keys:
            for a in (ax[0], ax[2]):
                a.plot(t / NS, np.array(ref[key]) * 1e4, c=c, lw=2.2, alpha=0.5, label=lab if a is ax[0] else None)
                a.plot(t / NS, F[key](t) * 1e4, "--", c="k", lw=0.9)
        ax[0].plot(t / NS, F["x_yc"](t) * 1e4, ":", c="#9467bd", label=f"$y={YC}$")
        ax[0].legend(loc="center left", ncol=1, fontsize=8.5)
        mf = [s.heat_solver.ablated_mass(time=ti) for ti in t]; ms = [s.shock_solver.shocked_mass(time=ti) for ti in t]
        ax[1].loglog(t / NS, mf, c="#d62728", lw=2.2, alpha=0.5, label="$m_f$"); ax[1].loglog(t / NS, ms, c="#1f77b4", lw=2.2, alpha=0.5, label="$m_s$")
        ax[1].loglog(t / NS, R["sc"]["mf"] * (t / NS)**float(R["E"]["mf"]), "--k", lw=0.9)
        ax[1].loglog(t / NS, R["sc"]["ms"] * (t / NS)**float(R["E"]["ms"]), "--k", lw=0.9)
        ax[1].legend(loc="upper left"); ax[1].set_xlim(t[0] / NS * 0.9, t[-1] / NS * 1.1)
        for a, yl in zip(ax, (r"$x$ [$\mu$m]", r"$m$ [g/cm$^2$]", r"$x$ [$\mu$m]")):
            a.set_xlabel(r"$t$ [ns]"); a.set_ylabel(yl)
        for i, a in enumerate(ax): _letter(a, i)
        fig.savefig(path); plt.close(fig)

def profiles_x_figure(R, path, times=(0.5e-9, 1e-9, 2e-9)):
    F = fit_funcs(R); s = R["s"]
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    labels = dict(rho=r"$\rho$ [g/cm$^3$]", u=r"$u$ [km/s]", p=r"$p$ [Mbar]", T=r"$T$ [HeV]")
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(2, 2, figsize=(W, 4.6), gridspec_kw=dict(wspace=0.3, hspace=0.32)); ax = axs.ravel()
        for t, c in zip(times, cols):
            mf = s.heat_solver.ablated_mass(time=t); ms = s.shock_solver.shocked_mass(time=t)
            m_sub = mf * np.unique(np.r_[np.geomspace(1e-3, YC, 80), np.linspace(YC, 0.999, 200)])
            m_sh = np.unique(np.concatenate([mf * (1 + np.geomspace(1e-4, 1e-1, 40)), np.geomspace(mf * 1.1, ms * 0.999, 250)]))
            m = np.concatenate([m_sub, m_sh]); ref = s.solve(mass=m, time=t)
            fs, fh = F["sub"](m_sub, t), F["shock"](m_sh, t)
            fit = {k: np.concatenate([fs[k], fh[k]]) for k in ("v", "u", "p", "T", "x")}
            rv = dict(rho=ref["density"], u=ref["velocity"] * 1e-5, p=ref["pressure"] * 1e-12, T=ref["temperature"] / KPH)
            fv = dict(rho=1 / fit["v"], u=fit["u"], p=fit["p"], T=fit["T"])
            for j, key in enumerate(("rho", "u", "p", "T")):
                ax[j].plot(ref["position"] * 1e4, rv[key], c=c, lw=2.2, alpha=0.55, label=f"{t/NS:g} ns")
                ax[j].plot(fit["x"] * 1e4, fv[key], "--", c="k", lw=0.9, label="fit" if t == times[0] else None)
        for j, key in enumerate(("rho", "u", "p", "T")):
            ax[j].set_ylabel(labels[key]); ax[j].set_xlabel(r"$x$ [$\mu$m]"); _letter(ax[j], 3 + j)   # (d)-(g): drawn under the fronts figure
            if key == "rho": ax[j].set_yscale("log")
            ax[j].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        h_, l_ = ax[0].get_legend_handles_labels(); order = [i for i, l in enumerate(l_) if l != "fit"] + [l_.index("fit")]
        ax[2].legend([h_[i] for i in order], [l_[i] for i in order], loc="upper left")
        fig.savefig(path); plt.close(fig)

if __name__ == "__main__":
    os.makedirs(PAPER_FIGS, exist_ok=True)
    ks = list(map(int, sys.argv[1:])) or [1, 2, 3, 4, 5, 6]
    Rs = {}
    for k in ks:
        R = Rs[k] = compute(k)
        if k in (1, 2, 5, 6):
            fits_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_fits.pdf"))
        if k in (1, 2):
            fronts_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_fronts.pdf"))
            profiles_x_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_profiles_x.pdf"))
        print(f"Test {k}: done", flush=True)
    if 3 in Rs and 4 in Rs:
        shock_fits_figure([Rs[3], Rs[4]], os.path.join(PAPER_FIGS, "Test34_shock_fits.pdf"))
        print("Tests 3-4 shock fits: done")
