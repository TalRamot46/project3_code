"""Figures of omega_memory (md/misalignment/09_omega_memory.md).

    uv run python -m test_misalignment.omega_memory_figures
"""
from __future__ import annotations

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from test_misalignment import omega_memory as om

FIG = om.OUT / "figures"
COL = {0.5: "#1f4e9c", 0.25: "#4a90d9", 0.0: "#444444", -0.25: "#e08a3c", -0.5: "#c0392b"}
CASE_W = {"test3": 0.5, "wp025": 0.25, "test1": 0.0, "wm025": -0.25, "test4": -0.5}
LAB = {0.5: r"$\omega=+0.5$ (Test 3)", 0.25: r"$\omega=+0.25$", 0.0: r"$\omega=0$ (Test 1)",
       -0.25: r"$\omega=-0.25$", -0.5: r"$\omega=-0.5$ (Test 4)"}
PS = om.PS


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def fig_solver():
    """(a) t/t_eq and optical depth on each omega's solution; (b) m_s(t) and the one m_f(t): the window."""
    r = json.loads((om.OUT / "part1_solver.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for w in om.OMEGAS:
        rows = r[om.tag(w)]["rows"]
        t = np.array([x["t"] for x in rows]) / PS
        ax[0].plot(t, [x["t_teq_median"] for x in rows], "o-", color=COL[w], ms=3 + 4 * (0.5 - w),
                   mfc="none", mew=1.0, lw=1, label=LAB[w])
    rows = r[om.tag(0.0)]["rows"]
    t = np.array([x["t"] for x in rows]) / PS
    ax[0].plot(t, [x["t_teq_surface"] for x in rows], "k--", lw=0.8, label="surface (all $\\omega$)")
    ax[0].plot(t, [x["tau"] for x in rows], "k:", lw=0.8, label="optical depth $\\mathcal{T}$ (all $\\omega$)")
    ax[0].axhline(1, color="#999", lw=0.5)
    ax[0].axhspan(1e-3, 7, color="#000", alpha=0.05, lw=0)
    ax[0].set(xscale="log", yscale="log", xlabel="t [ps]", ylabel=r"$t/t_{\rm eq}$ (median, $T>T_s/2$)",
              title="the ablated layer: identical for every $\\omega$", ylim=(1e-2, 2e2))
    ax[0].legend(fontsize=7, frameon=False)
    tt = np.geomspace(1e-14, 2e-9, 200)
    s0 = om.solver(0.0)
    ax[1].plot(tt / PS, [s0.heat_solver.ablated_mass(time=x) for x in tt], "k-", lw=2.2, label="$m_f(t)$ (all $\\omega$)")
    for w in om.OMEGAS:
        s = om.solver(w)
        ms = np.array([om.shocked_mass(s, x) for x in tt])
        ax[1].plot(tt / PS, ms, color=COL[w], label=f"$m_s(t)$, {LAB[w]}")
        ms_star = om.shocked_mass(s, 1e-10)
        ax[1].plot([100, 2000], [ms_star, ms_star], color=COL[w], ls=":", lw=0.9)
    ax[1].axvline(100, color="#999", lw=0.6, ls="--")
    ax[1].text(105, 2e-6, "$t_*=0.1$ ns\n($t/t_{\\rm eq}\\approx7$)", fontsize=7)
    ax[1].set(xscale="log", yscale="log", xlabel="t [ps]", ylabel=r"mass [g/cm$^2$]", xlim=(1e-2, 2e3),
              ylim=(1e-6, 1), title="dotted: mass shocked by $t_*$; survives only above $m_f$")
    ax[1].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "solver_coupling_and_window")


def fig_entropy():
    """C = A(chi=1)/A(chi=1000) against the shocking time, every omega, with the kernel prediction."""
    r = json.loads((om.OUT / "part2_runs.json").read_text())
    pr = json.loads((om.OUT / "part3_prediction.json").read_text()) if (om.OUT / "part3_prediction.json").exists() else {}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for c in om.CASES:
        if c not in r:
            continue
        w = CASE_W[c]
        p = r[c]["profile"]
        ax[0].plot(np.array(p["ts"]) / PS, p["C"], color=COL[w], lw=1.4, label=LAB[w])
        ax[0].axvline(r[c]["oldest_surviving_ts"] / PS, color=COL[w], lw=0.6, ls=":")
        if c in pr:
            ax[0].plot(np.array(pr[c]["ts"]) / PS, pr[c]["pred"], color=COL[w], lw=0.9, ls="--")
    ax[0].set(xscale="log", xlabel=r"shocking time $t_s$ [ps]", ylabel=r"$A_{\chi=1}/A_{\chi=1000}$ at 2 ns",
              title="entropy imprint of the coupling; dashed: kernel prediction", xlim=(3e-2, 2e3), ylim=(0.78, 1.02))
    ax[0].legend(fontsize=7, frameon=False, loc="lower right")
    ws = [CASE_W[c] for c in om.CASES if c in r]
    ax[1].plot(ws, [100 * r[c]["coupling_entropy_mean_deficit"] for c in om.CASES if c in r], "o-", color="#1f4e9c",
               label="coupling: mean entropy deficit, $\\chi$=1 vs 1000")
    ax[1].plot(ws, [100 * abs(r[c]["patch_entropy_mean_dev"]) for c in om.CASES if c in r], "s-", color="#c0392b",
               label="patch: |mean entropy error|, $\\chi$=1000 vs solver")
    ax[1].plot(ws, [100 * r[c]["coupling_rho_rms"] for c in om.CASES if c in r], "o--", color="#1f4e9c", mfc="none",
               label="coupling: density rms")
    ax[1].plot(ws, [100 * r[c]["patch_rho_rms"] for c in om.CASES if c in r], "s--", color="#c0392b", mfc="none",
               label="patch: density rms")
    part1 = json.loads((om.OUT / "part1_solver.json").read_text())
    W = []
    for w in ws:
        a = part1[om.tag(w)]["a_shock"]; row = part1[om.tag(w)]["rows"][-1]; e = row["m_f"] / row["m_s"]
        W.append(100 * max(0.0, ((1e-10 / 2e-9) ** a - e) / (1 - e)))
    pos = [(w_, v) for w_, v in zip(ws, W) if v > 0]
    ax[1].plot(*zip(*pos), "k^:", label=r"$W$: % of shocked mass with $t_s<0.1$ ns (0 for $\omega<0$)")
    ax[1].set(xlabel=r"$\omega$ ($\rho_0\propto x^{-\omega}$)", ylabel="% (shocked region at 2 ns)",
              title="the shocked region at 2 ns", yscale="log", ylim=(0.3, 40))
    ax[1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    save(fig, "entropy_imprint_vs_omega")


def fig_kernel():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for test, w in (("test3", 0.5), ("test1", 0.0), ("test4", -0.5)):
        for t1 in om.KERNEL_T1[test]:
            try:
                cur = om.kernel_curve(test, t1)
            except FileNotFoundError:
                continue
            x, R = cur[-1][0], cur[-1][1]
            o = np.argsort(x)
            ax[0].plot(x[o], R[o], color=COL[w], lw=1.2 if t1 == om.KERNEL_T1[test][0] else 0.7,
                       ls="-" if t1 == om.KERNEL_T1[test][0] else "--", label=f"{LAB[w]}, $t_1$={t1 / PS:g} ps")
    k = om.solver(0.0).heat_solver.c3
    ax[0].axhline(2 / (2 + k), color="k", lw=0.7, ls=":")
    ax[0].text(0.012, 2 / (2 + k) + 0.03, r"$R(0)=2/(2+k)=%.3f$" % (2 / (2 + k)), fontsize=8)
    ax[0].set(xscale="log", xlabel=r"$x=t_s/t_1$", ylabel=r"$R(x)=\delta\ln A/\delta\ln p$ (step before $t_1$)",
              title="step response of the shocked adiabat (hydro only)", xlim=(1e-2, 300), ylim=(0, 1.45))
    ax[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    pr = json.loads((om.OUT / "part3_prediction.json").read_text())
    t, phi = np.array(pr["phi"]["t"]) / PS, np.exp(pr["phi"]["phi"])
    ax[1].plot(t, phi, color="#888", lw=1.2, label=r"drive: $p_f(\chi=1)/p_f(\chi=1000)$")
    ax[1].plot(np.array(pr["test3"]["ts"]) / PS, pr["test3"]["C"], color=COL[0.5], lw=1.6, label=r"measured $A_{\chi=1}/A_{\chi=1000}$ (at 2 ns)")
    ax[1].plot(np.array(pr["test3"]["ts"]) / PS, pr["test3"]["pred"], color=COL[0.5], lw=1.0, ls="--",
               label=r"predicted: $\int \varphi(t_s/x)\,(-R')\,dx$")
    ax[1].set(xscale="log", xlabel=r"time / shocking time [ps]", ylabel="ratio", xlim=(1e-2, 2e3), ylim=(0.78, 1.05),
              title="Test 3: drive deficit $\\to$ entropy deficit")
    ax[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "kernel_and_test3_chain")


def all_figures():
    logging.disable(logging.INFO)
    fig_solver()
    fig_entropy()
    fig_kernel()


if __name__ == "__main__":
    all_figures()
