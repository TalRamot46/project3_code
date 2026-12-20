"""Paper figures of the fits, fronts, Eulerian profiles, bath temperature and tracer paths, drawn in the figure style of
the published Physics of Fluids papers of the series (src/paper_style.py): sans-serif tick labels, CM-math axis labels
with roman units, inward ticks on all sides, dotted grid, framed legend, roman "Test N" title.  Vector PDF at the
journal's full text width (7 in) or column width (3.4 in).  The per-test docs keep their own figures (figs.py).

    uv run python paper_figs.py 1 2 3 4 5 6           # from src/fitting/test_docs
Output: subsonic_self_similar_paper/figs/ (override with PAPER_FIGS):
  Test<k>_fits.pdf (k = 1, 2, 5, 6), Test34_shock_fits.pdf, Test<k>_fronts.pdf, Test<k>_profiles_x.pdf,
  Test<k>_Tbath.pdf and Test<k>_tracers.pdf (k = 1, 2).   NO_TITLES=1 drops the "Test N" titles.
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
RC = dict(ps.RC, **{"axes.labelsize": 13, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5})
C_REF, C_FIT, C_BAND = "black", "#e00000", "#9ecae1"
NAMES = dict(V=r"\tilde v", U=r"\tilde u", P=r"\tilde p", T=r"\tilde T")
SHOCK_FAM = dict(V="piston", U="blend", P="blend", T="piston")
LETTERS = "abcdefghijklmnop"
ERR = r"$\mathrm{rel.\ error}$"               # CM roman, like the other axis labels

def _letter(a, i):
    a.text(0.0, 1.03, f"({LETTERS[i]})", transform=a.transAxes, fontsize=10, va="bottom", ha="left")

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
        fig.suptitle(ps.title(text), y=y, fontsize=15)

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
    ax_p[0].legend(loc="lower left"); ax_e[0].set_ylabel(ERR)

def _shock_rows(R, ax_p, ax_e, i0, legend=False):
    sp, sf = R["shock_prof"], R["shock_fit"]
    yh = [R["sc"]["yhat"] * (t / NS)**float(R["E"]["yhat"]) for t in (0.1e-9, 2e-9)]
    for i, v in enumerate("VUPT"):
        y = sp["y"]; F = sp[v]; Ff = fits.ev(SHOCK_FAM[v], sf[v], y)
        a = ax_p[i]; a.plot(y, F, c=C_REF, label="solver"); a.plot(y, Ff, "--", c=C_FIT, lw=1.6, label="fit")
        a.axvspan(min(yh), max(yh), color=C_BAND, alpha=0.5, lw=0); a.set_xscale("log"); _logticks(a, False)
        if v in "VT": a.set_yscale("log")
        a.set_ylabel(f"${NAMES[v]}_{{\\rm sh}}$"); _letter(a, i0 + i)
        e = ax_e[i]; e.loglog(y, np.abs(Ff / F - 1) + 1e-12, c=C_FIT, lw=1.3)
        _logticks(e, True); _errax(e, 1e-7); e.set_xlabel(r"$y_s=m/m_s$")
    if legend: ax_p[0].legend(loc="lower left")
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
        _title(fig, R["meta"]["name"], y=0.965)
        fig.savefig(path); plt.close(fig)

def shock_fits_figure(Rs, path):
    with plt.rc_context(RC):
        fig, rows = _blocks(len(Rs))
        for b, R in enumerate(Rs):
            _shock_rows(R, *rows[b], 4 * b, legend=(b == 0))
        _title(fig, "Tests 3 and 4", y=0.965)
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
        ax[0].legend(loc="center left")
        mf = [s.heat_solver.ablated_mass(time=ti) for ti in t]; ms = [s.shock_solver.shocked_mass(time=ti) for ti in t]
        ax[1].loglog(t / NS, mf, c="red", lw=2.2, alpha=0.55, label="$m_f$"); ax[1].loglog(t / NS, ms, c="blue", lw=2.2, alpha=0.55, label="$m_s$")
        ax[1].loglog(t / NS, R["sc"]["mf"] * (t / NS)**float(R["E"]["mf"]), "--k", lw=1.0)
        ax[1].loglog(t / NS, R["sc"]["ms"] * (t / NS)**float(R["E"]["ms"]), "--k", lw=1.0)
        ax[1].legend(loc="upper left"); ax[1].set_xlim(t[0] / NS * 0.9, t[-1] / NS * 1.1)
        for a, yl in zip(ax, (ps.lab("x", r"\mu m"), ps.lab("m", "g/cm^2"), ps.lab("x", r"\mu m"))):
            a.set_xlabel(ps.lab("t", "ns")); a.set_ylabel(yl)
        for i, a in enumerate(ax): _letter(a, i)
        _title(fig, R["meta"]["name"], y=1.07)
        fig.savefig(path); plt.close(fig)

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
            rv = dict(rho=ref["density"], u=ref["velocity"] * 1e-5, p=ref["pressure"] * 1e-12, T=ref["temperature"] / KPH)
            fv = dict(rho=1 / fit["v"], u=fit["u"], p=fit["p"], T=fit["T"])
            for j, key in enumerate(("rho", "u", "p", "T")):
                ax[j].plot(ref["position"] * 1e4, rv[key], c=c, lw=2.4, alpha=0.5, label=f"$t={t/NS:g}$ ns")
                ax[j].plot(fit["x"] * 1e4, fv[key], "--", c="k", lw=1.0, label="fit" if t == times[0] else None)
        for j, key in enumerate(("rho", "u", "p", "T")):
            ax[j].set_ylabel(labels[key]); ax[j].set_xlabel(ps.lab("x", r"\mu m")); _letter(ax[j], 3 + j)   # (d)-(g): under the fronts
            if key == "rho": ax[j].set_yscale("log")
            ax[j].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            xs_ = np.concatenate([np.asarray(l.get_xdata(), float) for l in ax[j].lines])
            lo_, hi_ = np.nanmin(xs_), np.nanmax(xs_)               # end the axis at the shock, not at a round 150-200 um
            ax[j].set_xlim(lo_ - 0.02 * (hi_ - lo_), hi_ + 0.04 * (hi_ - lo_))
        h_, l_ = ax[0].get_legend_handles_labels(); order = [i for i, l in enumerate(l_) if l != "fit"] + [l_.index("fit")]
        ax[2].legend([h_[i] for i in order], [l_[i] for i in order], loc="upper left")
        fig.savefig(path); plt.close(fig)

def tbath_figure(R, path):
    h = R["h"]; t = np.geomspace(1e-3, 2, 300) * NS
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(WC, 2.6))
        ax.semilogx(t / NS, h.Tbath(time=t) / KPH, c="red", label=r"$T_{\mathrm{bath}}$")
        ax.semilogx(t / NS, h.Tb * t**h.tau / KPH, "--", c="black", label=r"$T_s$")
        ax.set_xlabel(ps.lab("t", "ns")); ax.set_ylabel(ps.lab("T", "HeV")); ax.legend(loc="best")
        lo = min(np.min(h.Tb * t**h.tau), np.min(h.Tbath(time=t))) / KPH; ax.set_ylim(0.97 * lo, None); ax.set_xlim(t[0] / NS, t[-1] / NS)
        if TITLES: ax.set_title(ps.title(R["meta"]["name"]))
        fig.savefig(path); plt.close(fig)

def tracers_figure(R, path, n=100, t_max=2e-9):
    s = R["s"]; F = fit_funcs(R)
    mf2 = s.heat_solver.ablated_mass(time=t_max); ms2 = s.shock_solver.shocked_mass(time=t_max)
    masses = np.geomspace(0.02 * mf2, 1.2 * ms2, n)
    t = np.geomspace(1e-3, 1, 160) * t_max
    X, xf, xs = [], [], []
    for ti in t:                                   # one element in every region, so the solver always has all three
        mf = s.heat_solver.ablated_mass(time=ti); ms = s.shock_solver.shocked_mass(time=ti)
        extra = np.array([0.5 * mf, mf + 0.5 * (ms - mf), 2 * ms])
        allm = np.r_[extra, masses]; order = np.argsort(allm); inv = np.argsort(order)
        r = s.solve(mass=allm[order], time=ti)
        X.append(np.asarray(r["position"])[inv][3:]); xf.append(r["heat_position"]); xs.append(r["shock_position"])
    X, xf, xs = np.array(X) * 1e4, np.ravel(xf) * 1e4, np.ravel(xs) * 1e4
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw=dict(wspace=0.3))
        for a in ax:
            a.plot(X, t / NS, c="0.55", lw=0.5, zorder=1)
            a.plot(F["x_yc"](t) * 1e4, t / NS, ":", c="purple", lw=1.8, label=f"$y={YC}$", zorder=3)
            a.plot(xf, t / NS, c="red", lw=2.0, label="$x_f$", zorder=3); a.plot(xs, t / NS, c="blue", lw=2.0, label="$x_s$", zorder=3)
            a.set_xlabel(ps.lab("x", r"\mu m")); a.set_ylabel(ps.lab("t", "ns")); a.set_ylim(0, t_max / NS)
        ax[0].legend(loc="upper left")
        ax[1].set_xlim(min(xf.min(), 0) - 0.5, 1.15 * xs.max())
        for i, a in enumerate(ax): _letter(a, i)
        _title(fig, R["meta"]["name"], y=1.06)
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
            tbath_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_Tbath.pdf"))
            tracers_figure(R, os.path.join(PAPER_FIGS, f"Test{k}_tracers.pdf"))
        print(f"Test {k}: done", flush=True)
    if 3 in Rs and 4 in Rs:
        shock_fits_figure([Rs[3], Rs[4]], os.path.join(PAPER_FIGS, "Test34_shock_fits.pdf"))
        print("Tests 3-4 shock fits: done")
