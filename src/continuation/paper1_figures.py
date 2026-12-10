"""Figures of Paper I (generalized patching).  python paper1_figures.py OUTDIR"""
import sys, json, glob
from pathlib import Path
from fractions import Fraction as Fr
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory_extensions"))
from critical_line import critical_omega, heat_exponents, shock_exponents

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.2,
                     "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                     "ytick.right": True, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
W1 = 3.37
AU = dict(alpha=Fr(3, 2), beta=Fr(8, 5), lam=Fr(1, 5), mu=Fr(7, 50))
CU = dict(alpha=2.21, beta=1.35, lam=0.29, mu=0.14)
AL = dict(alpha=3.1, beta=1.2, lam=0.3685, mu=0.0)
C = {"t1": "C0", "t2": "C1", "t3": "C2", "t4": "C3", "t5": "C4", "t6": "C5"}


def fig_line():
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    taus = np.linspace(-0.08, 0.49, 300)
    for mat, ls, lab in ((AU, "-", "Au"), (CU, "--", "Cu"), (AL, ":", "Al")):
        m = {k: float(v) for k, v in mat.items()}
        w = [float(critical_omega(m["alpha"], m["beta"], m["lam"], m["mu"], t)) for t in taus]
        ax.plot(taus, w, "k", ls=ls, lw=1.1, label=rf"$\omega^*(\tau)$, {lab}")
    ax.fill_between(taus, [float(critical_omega(**{k: float(v) for k, v in AU.items()}, tau=t)) for t in taus], -0.7,
                    color="0.92", zorder=0)
    ax.text(0.30, -0.45, r"$\gamma<0$: $\varepsilon$ decays", fontsize=7.5)
    ax.text(0.02, 0.78, r"$\gamma>0$: $\varepsilon$ grows", fontsize=7.5)
    S = json.load(open(R / "validation_suite/garnier_line/summary.json"))
    pts = {}
    for k, v in S.items():
        if k.startswith("model/"):
            p = v["point"]; pts[p["name"]] = (p["tau"], p["omega"])
    for n, (t, w) in sorted(pts.items()):
        ax.plot(t, w, "o", mfc="w", mec="k", ms=4.5)
        ax.annotate(n, (t, w), xytext=(4, 3), textcoords="offset points", fontsize=7)
    tests = {"1,5,6": (0, 0), "2": (158 / 1285, 0), "3": (0, 0.5), "4": (0, -0.5)}
    for n, (t, w) in tests.items():
        ax.plot(t, w, "s", color="C3", ms=4)
        ax.annotate(f"T{n}", (t, w), xytext=(-14, -3) if n == "3" else (4, -9), textcoords="offset points", fontsize=7, color="C3")
    ax.set_xlim(-0.08, 0.49); ax.set_ylim(-0.7, 0.95)
    ax.set_xlabel(r"drive exponent $\tau$"); ax.set_ylabel(r"density exponent $\omega$")
    ax.legend(loc="upper right", handlelength=2.2)
    fig.savefig(OUT / "fig_critical_line.pdf"); plt.close(fig)


def fig_garnier():
    r = json.load(open(R / "theory_extensions/poc1/runs/tau0.4348_rho0_2.json"))
    am, ap = 31 / 23, 16 / 23
    d = np.load(R / "theory_extensions/poc1/sim/rho2_N300_0.250ns.npz")
    t = float(d["t"]) * 1e9
    sm = d["m"] * (1 / t) ** am; sp = d["p"] * (1 / t) ** ap
    c = r["coupled"]; P = r["patched"]
    ms = c["m_s"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(W1, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.06))
    mc = sm - 0.5 * np.diff(sm, prepend=0)
    a.plot(mc / ms, sp / 1e12, color="0.55", lw=2.4, label="rad-hydro")
    hp, sh = r["heat_profile"], r["shock_profile"]
    mm = np.concatenate([hp["m"], sh["m"][::-1]]); pp = np.concatenate([hp["p"], sh["p"][::-1]])
    a.plot(mm / ms, pp / 1e12, "k-", label="coupled (this work)")
    a.plot(np.array(P["profile"]["m"]) / ms, np.array(P["profile"]["p"]) / 1e12, "C3--", label="patched (S--M)")
    a.axvline(c["m_f"] / ms, color="0.3", lw=0.5, ls=":")
    a.text(c["m_f"] / ms + 0.01, 3.9, r"$m_f$", fontsize=8)
    a.set_ylabel(r"$p$ [Mbar] at $t=1$\,ns"); a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08)); a.set_ylim(0, None)
    for lab, M, Pp, st in (("coupled", mm, pp, "k-"), ("patched", np.array(P["profile"]["m"]), np.array(P["profile"]["p"]), "C3--")):
        o = np.argsort(M); f = np.interp(mc, M[o], Pp[o], left=np.nan, right=np.nan)
        ok = (mc > 0.05 * c["m_f"]) & (mc < 0.97 * ms) & np.isfinite(f)
        x, q = mc[ok] / ms, sp[ok] / f[ok]
        edges = np.concatenate([np.linspace(x.min(), c["m_f"] / ms * 0.985, 25), np.linspace(c["m_f"] / ms * 1.015, x.max(), 30)])
        idx = np.digitize(x, edges); xb = []; qb = []
        for i in range(1, edges.size):
            sel = idx == i
            if sel.sum() > 2: xb.append(x[sel].mean()); qb.append(q[sel].mean())
        xb, qb = np.array(xb), np.array(qb); cut = xb < c["m_f"] / ms
        b.plot(xb[cut], qb[cut], st, lw=1.0); b.plot(xb[~cut], qb[~cut], st, lw=1.0)
    b.axhline(1, color="0.5", lw=0.5); b.set_ylim(0.9, 1.08)
    b.set_xlabel(r"$m/m_s$"); b.set_ylabel(r"sim/model"); b.set_xlim(0, 1.05)
    fig.savefig(OUT / "fig_garnier_point.pdf"); plt.close(fig)


def fig_line_errors():
    S = json.load(open(R / "validation_suite/garnier_line/summary.json"))
    rows = [v for k, v in S.items() if k.startswith("1T/") and k.endswith("/N1000")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(2 * W1, 2.3))
    mk = {"G1": "o", "G2": "s", "G3": "^", "G4": "D", "G5": "v"}
    for g in sorted(mk):
        rr = sorted([v for v in rows if v["point"] == g], key=lambda v: v["eps_sim"])
        e = [v["eps_sim"] for v in rr]
        col = plt.cm.viridis((int(g[1]) - 1) / 4.2)
        a.plot(e, [100 * (v["ms_sim_over_SM"] - 1) for v in rr], marker=mk[g], color=col, ms=4, label=g)
        a.plot(e, [100 * (v["ms_sim_over_POC1"] - 1) for v in rr], marker=mk[g], color=col, ms=4, mfc="w", ls=":")
        b.plot(e, [100 * v["p_rms_SM"] for v in rr], marker=mk[g], color=col, ms=4)
        b.plot(e, [100 * v["p_rms_POC1"] for v in rr], marker=mk[g], color=col, ms=4, mfc="w", ls=":")
    a.axhline(0, color="0.5", lw=0.5)
    a.set_xlabel(r"$\varepsilon=m_f/m_s$"); a.set_ylabel(r"$m_s^{\rm sim}/m_s^{\rm model}-1$ [\%]")
    b.set_xlabel(r"$\varepsilon=m_f/m_s$"); b.set_ylabel(r"pressure rms deviation [\%]")
    a.legend(ncol=2, loc="upper left", title=r"filled: S--M, open: coupled", title_fontsize=7)
    a.text(0.97, 0.05, "(a)", transform=a.transAxes, ha="right"); b.text(0.03, 0.9, "(b)", transform=b.transAxes)
    fig.tight_layout(w_pad=1.2); fig.savefig(OUT / "fig_line_errors.pdf"); plt.close(fig)


def fig_heat_pressure():
    P = json.load(open(R / "theory_extensions/poc2/profiles_heat.json"))
    fig, axs = plt.subplots(1, 2, figsize=(2 * W1, 2.3), sharey=True)
    for ax, test, lab in ((axs[0], "test4", r"Test 4 ($\omega=-\frac12$)"), (axs[1], "test1", r"Test 1 ($\omega=0$)")):
        for k, row in enumerate(P[test]):
            col = plt.cm.plasma(k / max(1, len(P[test])))
            ax.plot(row["y"], row["sim_over_f0"], "-", color=col, marker="o", ms=3, label=f"{row['t']:g} ns")
            ax.plot(row["y"], row["sim_over_f1"], "--", color=col, marker="o", ms=3, mfc="w")
        ax.axhline(1, color="0.5", lw=0.5); ax.set_xlabel(r"$y=m/m_f$"); ax.set_title(lab, fontsize=9)
    axs[0].set_ylabel(r"$p^{\rm sim}/p^{\rm model}$ (ablated region)")
    axs[0].legend(loc="upper center", ncol=4, title=r"solid: $F_0$ (S--M); dashed: $F_0+g F_1$", title_fontsize=7)
    axs[0].set_ylim(0.92, 1.38)
    fig.tight_layout(w_pad=0.8); fig.savefig(OUT / "fig_heat_pressure.pdf"); plt.close(fig)


def fig_shock_tests():
    fig, axs = plt.subplots(1, 2, figsize=(2 * W1, 2.4), sharey=True)
    lab = {"test1": "T1 Au", "test2": "T2 Au", "test4": r"T4 Au, $\omega=-\frac12$", "test5": "T5 Cu", "test6": "T6 Al"}
    for ax, tests in ((axs[0], ("test1", "test2", "test4")), (axs[1], ("test5", "test6"))):
        for t in tests:
            J = json.load(open(R / f"continuation/paper1/tests_{t}.json"))
            tn = np.array(J["times_ns"]); sm = np.array(J["sim_m_shock"])
            col = C["t" + t[-1]]
            ax.plot(tn, sm / np.array(J["patched"]), "-", color=col, marker="o", ms=3, label=lab[t])
            ax.plot(tn, sm / np.array(J["f1+jump"]), "--", color=col, marker="o", ms=3, mfc="w")
        ax.axhline(1, color="0.5", lw=0.5); ax.set_xscale("log"); ax.set_xlabel(r"$t$ [ns]")
        ax.legend(loc="lower right")
    axs[0].set_ylabel(r"$m_s^{\rm sim}/m_s^{\rm model}$")
    axs[0].text(0.03, 0.92, r"(a) solid: S--M; dashed: first order", transform=axs[0].transAxes, fontsize=7.5)
    axs[1].text(0.03, 0.05, "(b)", transform=axs[1].transAxes)
    fig.tight_layout(w_pad=0.8); fig.savefig(OUT / "fig_shock_tests.pdf"); plt.close(fig)


def fig_front_lead():
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for t in ("test1", "test4", "test5", "test6"):
        J = json.load(open(R / f"continuation/paper1/tests_{t}.json"))
        e = np.array(J["eps"]); r = np.array(J["sim_m_heat"]) / np.array(J["m_f"]) - 1
        ax.plot(e ** 2, 100 * r, "o-", ms=3, color=C["t" + t[-1]], label=f"T{t[-1]} (Marshak bath)")
    D = json.load(open(R / "theory_extensions/poc2/compare_tests.json"))
    e = np.array([q["eps"] for q in D["test4"]]); r = np.array([q["mh_sim"] for q in D["test4"]]) - 1
    ax.plot(e ** 2, 100 * r, "s--", ms=3, mfc="w", color="C3", label="T4 (Dirichlet $T_s$)")
    x = np.linspace(0, 0.26, 10); ax.plot(x, 60 * x, "k:", lw=0.8); ax.text(0.17, 8.0, r"$0.6\,\varepsilon^2$", fontsize=8)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xlabel(r"$\varepsilon^2$"); ax.set_ylabel(r"heat front, $m_f^{\rm sim}/m_f^{\rm S\mbox{-}M}-1$ [\%]")
    ax.legend(loc="upper left")
    fig.savefig(OUT / "fig_front_lead.pdf"); plt.close(fig)


def fig_schematic():
    fig, (a, b) = plt.subplots(2, 1, figsize=(W1, 2.9), sharex=True, gridspec_kw=dict(hspace=0.08))
    m = np.linspace(0, 1, 400); mf, ms = 0.3, 1.0
    for ax, coupled in ((a, False), (b, True)):
        y = m / mf
        p_heat = np.where(m < mf, 1 - (1 - y) ** 0 * 0 - 0.0, np.nan)
        ph = np.where(m < mf, np.clip(y, 0, 1) ** 0.6, np.nan)
        if not coupled:
            ps_ = np.where(m >= 0, 1 + 0.35 * (m / ms) ** 1.1, np.nan)
            ps_ = np.where(m <= ms, ps_ * 0.9 / (1 + 0.35 * (mf) ** 1.1), np.nan)
            ax.plot(m[m < mf], 0.9 * ph[m < mf], "C0", lw=1.4)
            ax.plot(m[m <= ms], ps_[m <= ms], "C3", lw=1.0, ls="--")
            ax.plot(m[(m >= mf) & (m <= ms)], ps_[(m >= mf) & (m <= ms)], "C3", lw=1.4)
            ax.annotate("", xy=(0.0, 0.25), xytext=(0.12, 0.25), arrowprops=dict(arrowstyle="->", lw=0.8))
            ax.text(0.005, 0.12, r"piston at $m=0$", fontsize=7)
            ax.text(0.55, 0.45, r"(a) patched: rigid front, cut at $m_f$", fontsize=7.5)
        else:
            ps_ = 0.9 * (1 + 0.25 * ((m - mf) / (ms - mf)) ** 1.2)
            ax.plot(m[m < mf], 0.9 * ph[m < mf], "C0", lw=1.4)
            ax.plot(m[(m >= mf) & (m <= ms)], 0.86 * ps_[(m >= mf) & (m <= ms)], "C3", lw=1.4)
            ax.annotate(r"$p_-=p_++\dot m_f^2V_+$", xy=(mf, 0.85), xytext=(0.38, 0.25), fontsize=7,
                        arrowprops=dict(arrowstyle="->", lw=0.6))
            ax.annotate(r"body force $-\dot u_f$", xy=(0.15, 0.6), xytext=(0.02, 1.05), fontsize=7,
                        arrowprops=dict(arrowstyle="->", lw=0.6))
            ax.text(0.55, 0.45, r"(b) coupled: moving, swallowing front", fontsize=7.5)
        ax.axvline(mf, color="0.4", lw=0.6, ls=":"); ax.axvline(ms, color="0.4", lw=0.6, ls=":")
        ax.text(mf, 1.32, r"$m_f$", ha="center", fontsize=8); ax.text(ms, 1.32, r"$m_s$", ha="center", fontsize=8)
        ax.set_ylim(0, 1.3); ax.set_yticks([]); ax.set_ylabel(r"$p$")
        ax.text(0.06, 1.12, "ablated", fontsize=7, color="C0"); ax.text(0.6, 1.12, "shocked", fontsize=7, color="C3")
    b.set_xlabel(r"Lagrangian mass $m$"); b.set_xticks([])
    fig.savefig(OUT / "fig_schematic.pdf"); plt.close(fig)


ALL = (fig_line, fig_garnier, fig_line_errors, fig_heat_pressure, fig_shock_tests, fig_front_lead, fig_schematic)
for f in ALL:
    if len(sys.argv) > 2 and f.__name__ not in sys.argv[2:]:
        continue
    f(); print("ok", f.__name__, flush=True)


def fig_binary():
    B = json.load(open(R / "continuation/binary/compare.json"))
    fig, axs = plt.subplots(1, 2, figsize=(2 * W1, 2.4), sharey=True)
    sets = ((axs[0], "Test 1 ($\\omega=0$)", ("test1_r0.25", "test1_r0.8", "test1_r2.1")),
            (axs[1], r"Test 4 ($\omega=-\frac12$)", ("test4_r0.25", "test4_r0.8_Tsw30", "test4_r2.1_Tsw30")))
    for ax, title, keys in sets:
        for k, key in enumerate(keys):
            rows = B[key]["rows"]; col = ("C0", "C2", "C3")[k]
            t = [r["t_ns"] for r in rows]
            ax.plot(t, [r["m_shock_sim"] / r["m_shock_SM"] for r in rows], "o-", color=col, ms=3.5, label=rf"$r_2={B[key]['r2']:g}$")
            ax.plot(t, [r["m_shock_sim"] / r["m_shock_gen"] for r in rows], "o--", color=col, ms=3.5, mfc="w")
        ax.axhline(1, color="0.5", lw=0.5); ax.set_xlabel(r"$t$ [ns]"); ax.set_title(title, fontsize=9)
    axs[0].set_ylabel(r"$m_s^{\rm sim}/m_s^{\rm model}$"); axs[0].legend(loc="lower right", title=r"$r_1=0.25$; solid: S--M, dashed: first order", title_fontsize=7)
    axs[0].set_ylim(0.68, 1.08)
    fig.tight_layout(w_pad=0.8); fig.savefig(OUT / "fig_binary.pdf"); plt.close(fig)


if "fig_binary" in sys.argv[2:]:
    fig_binary(); print("ok fig_binary")
