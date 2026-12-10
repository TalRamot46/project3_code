"""Figures of Paper II.  python paper2_figures.py OUTDIR [names]"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[2]; R = REPO / "results"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.2,
                     "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
W1 = 3.37
P3 = R / "theory_extensions/poc3"


def fig_gap():
    d = json.load(open(P3 / "chi_sweep_garnier.json"))
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for k, chi in enumerate(("100", "10", "3", "1")):
        r = d[chi]; col = plt.cm.viridis(k / 4)
        ax.semilogy(r["y"], r["gap_sim"], "o", color=col, ms=4, label=rf"$\chi={chi}$")
        ax.semilogy(r["y"], r["gap_pred"], "-", color=col, lw=1)
    ax.set_xlabel(r"$y=m/m_f$"); ax.set_ylabel(r"$(T_r-T_m)/T$")
    ax.set_ylim(1e-4, 1)
    ax.legend(loc="lower center", ncol=4, title=r"symbols: rad-hydro; lines: $\theta=H/(4\chi ca\kappa_PT^4)$", title_fontsize=7, columnspacing=0.8, handletextpad=0.2)
    fig.savefig(OUT / "fig_gap.pdf"); plt.close(fig)


def fig_precursor():
    d = json.load(open(P3 / "inner_precursor_test.json"))
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for chi, col in (("1", "C0"), ("10", "C3")):
        r = np.array(d[chi]["rows"])
        ax.plot(r[:, 0], r[:, 1], "o", color=col, ms=4, label=rf"rad-hydro, $\chi={chi}$")
        ax.plot(r[:, 0], r[:, 2], "-", color=col, label="inner-layer theory (no fit)" if chi == "1" else None)
    ax.axhline(1, color="0.5", lw=0.5)
    ax.set_xlabel(r"$T_m/T_s$"); ax.set_ylabel(r"$T_r/T_m$ behind the heat front"); ax.legend()
    fig.savefig(OUT / "fig_precursor.pdf"); plt.close(fig)


def fig_composite():
    c = json.load(open(P3 / "composite_matching.json")); s = json.load(open(P3 / "chi_sweep_garnier.json"))
    y = np.array(s["10"]["y"])
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for chi, col in (("10", "C3"), ("3", "C0")):
        ax.plot(y, 100 * (np.array(s[chi]["p_ratio"]) - 1), "o", color=col, ms=4, label=rf"rad-hydro, $\chi={chi}$")
        ax.plot(y, 100 * np.array(c[f"{chi}_1e-06"]["p_rel"]), "-", color=col, label="composite theory")
    out = [0.8, 0.8, 0.7, 0.5, 0.1, -0.4, -1.4]
    ax.plot(y, out, "--", color="C3", lw=0.8, label=r"outer only, $\chi=10$")
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xlabel(r"$y=m/m_f$"); ax.set_ylabel(r"$\delta p/p$ [\%], ablated region"); ax.legend(ncol=2, loc="upper center", fontsize=6.5)
    ax.set_ylim(-2, 6.5)
    fig.savefig(OUT / "fig_composite.pdf"); plt.close(fig)


def fig_collapse():
    d = json.load(open(P3 / "collapse_garnier.json")); t = json.load(open(P3 / "tau0_scaling.json"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(2 * W1, 2.4))
    for k, chi in enumerate(sorted(d, key=float)):
        r = d[chi]; col = plt.cm.viridis(k / len(d))
        a.semilogx(r["Lambda"], r["ms_ratio"], "-", color=col, label=rf"$\chi={chi}$")
    a.set_xlabel(r"$\Lambda=\chi\,(t/t_{\rm eq})_{\rm 1T}$"); a.set_ylabel(r"$m_s^{\rm 2T}/m_s^{\rm 1T}$")
    a.set_xlim(1, 2e3); a.set_ylim(0.6, 1.02); a.legend(loc="lower right"); a.text(0.03, 0.9, r"(a) Garnier point, $\tau=\frac{10}{23}$", transform=a.transAxes)
    rows = np.array(t["rows"])
    for k, chi in enumerate(sorted(set(rows[:, 0]))):
        r = rows[rows[:, 0] == chi]; col = plt.cm.viridis(k / 4)
        b.loglog(r[:, 2], r[:, 3], "o-", color=col, ms=3.5, label=rf"$\chi={chi:g}$")
    L = np.logspace(1, 3.4, 50)
    b.loglog(L, t["A"] / L + t["B"] * L ** (-53 / 79), "k--", lw=0.8, label=r"$0.55/\Lambda+0.46\,\Lambda^{-0.67}$")
    b.set_xlabel(r"$\Lambda$"); b.set_ylabel(r"$1-m_s^{\rm 2T}/m_s^{\rm 1T}$"); b.legend(loc="lower left")
    b.text(0.55, 0.9, r"(b) Test 1, $\tau=0$", transform=b.transAxes)
    fig.tight_layout(w_pad=1.0); fig.savefig(OUT / "fig_collapse.pdf"); plt.close(fig)


def fig_universal():
    u = json.load(open(P3 / "universal_drive_garnier.json"))
    tt = np.array([0.05, 0.1, 0.15, 0.2, 0.25])
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for k, chi in enumerate(("0.3", "1", "3", "10")):
        col = plt.cm.viridis(k / 4)
        lab = " (train)" if float(chi) in u["train"] else ""
        ax.plot(tt, np.array(u[chi]["sim"]) / np.array(u["sim_1T"]), "o", color=col, ms=4)
        ax.plot(tt, np.array(u[chi]["model"]) / np.array(u["model_1T"]), "-", color=col, label=rf"$\chi={chi}${lab}")
    ax.set_xlabel(r"$t$ [ns]"); ax.set_ylabel(r"$m_s^{\rm 2T}/m_s^{\rm 1T}$"); ax.legend(loc="lower right", ncol=2)
    ax.text(0.03, 0.9, "symbols: rad-hydro; lines: boundary-table model", transform=ax.transAxes, fontsize=7)
    fig.savefig(OUT / "fig_universal.pdf"); plt.close(fig)


ALL = [fig_gap, fig_precursor, fig_composite, fig_collapse, fig_universal]
for f in ALL:
    if len(sys.argv) > 2 and f.__name__ not in sys.argv[2:]: continue
    f(); print("ok", f.__name__, flush=True)


def fig_family():
    F = json.load(open(R / "continuation/paper2/family.json"))
    Ls = np.array(sorted(float(k) for k in F))
    dx = np.array([1 - F[f"{L:g}"]["xi_f"] / F[f"{L:g}"]["xi_f_1T"] for L in Ls])
    dp = np.array([1 - F[f"{L:g}"]["Pf"] / F[f"{L:g}"]["Pf_1T"] for L in Ls])
    fig, (a, b) = plt.subplots(1, 2, figsize=(2 * W1, 2.4))
    a.loglog(Ls, dp, "o-", ms=3.5, color="C3", label=r"$1-\tilde p_f/\tilde p_f^{\rm 1T}$")
    a.loglog(Ls, dx, "s-", ms=3.5, color="C0", label=r"$1-\xi_f/\xi_f^{\rm 1T}$")
    sel = Ls >= 1e4
    for y_, col in ((dp, "C3"), (dx, "C0")):
        k, c = np.polyfit(np.log(Ls[sel]), np.log(y_[sel]), 1)
        LL = np.logspace(3.5, 6.2, 20); a.loglog(LL, np.exp(c) * LL ** k, ":", color=col, lw=0.9, label=rf"fit $\propto L^{{{k:.2f}}}$")
    a.set_xlabel(r"coupling constant $L$"); a.set_ylabel("relative change from 1T"); a.legend(loc="lower left")
    a.set_xlim(5, 1e7); a.text(0.92, 0.9, "(a)", transform=a.transAxes)
    for k, L in enumerate((10, 100, 1000, 1e4, 1e5, 1e6)):
        p = F[f"{L:g}"]["prof"]; y = np.array(p["xi"]) / F[f"{L:g}"]["xi_f"]
        col = plt.cm.viridis(k / 6)
        b.semilogx(y, p["Theta"], "-", color=col, label=rf"$L=10^{{{int(np.log10(L))}}}$")
        b.semilogx(y, np.array(p["W"]) ** 0.25, "--", color=col, lw=0.8)
    b.set_xlabel(r"$y=\xi/\xi_f$"); b.set_ylabel(r"$T_m/T_s$ (solid), $T_r/T_s$ (dashed)"); b.set_xlim(1e-6, 1.05); b.set_ylim(0, 1.05)
    b.legend(loc=(0.02, 0.40), ncol=2, fontsize=6.5); b.text(0.03, 0.9, "(b)", transform=b.transAxes)
    fig.tight_layout(w_pad=1.0); fig.savefig(OUT / "fig_family.pdf"); plt.close(fig)


fig_family(); print("ok fig_family")
