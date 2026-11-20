"""Phase A figures (plan S0-S4): kernel orders, fixup, bath bias, Su-Olson, SiO2 regression.

    python -m sn.verification.phase_a          -> results/sn/phase_a/figures/*.png, summary.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from sn.verification.style import INK, MUTED, SN_COLOR, DIFF_COLOR, IMC_COLOR, RESULTS, REPO, plt, save

OUT = RESULTS / "phase_a"
FIG = OUT / "figures"


def fig_orders(lines):
    sys.path.insert(0, str(REPO))
    from tests.sn.linear_problems import graded_mesh, smooth_sigma, steady_absorber

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    styles = {("dd", None): ("DD, uniform", SN_COLOR, "-o"), ("dd", 3): ("DD, jittered graded", SN_COLOR, "--s"),
              ("ld", None): ("lumped LD, uniform", DIFF_COLOR, "-o"), ("ld", 3): ("lumped LD, jittered graded", DIFF_COLOR, "--s")}
    for (scheme, seed), (lab, col, st) in styles.items():
        hs, es = [], []
        for N in (10, 20, 40, 80, 160, 320):
            e = graded_mesh(N, 2.0, 5.0 if seed else 1.0, seed)
            num, ex, _ = steady_absorber(e, smooth_sigma(e), scheme=scheme)
            hs.append(np.diff(e).max())
            es.append(np.sum(np.abs(num - ex) * np.diff(e)) / np.sum(ex * np.diff(e)))
        p = np.log(es[-1] / es[-2]) / np.log(hs[-1] / hs[-2])
        ax.loglog(hs, es, st, color=col, ms=5, label=f"{lab} (order {p:.2f})")
        lines.append(f"| steady absorber, {lab} | {p:.2f} |")
    h = np.array([hs[0], hs[-1]])
    ax.loglog(h, 0.5 * es[-1] * (h / h[-1]) ** 2, ":", color=MUTED, label=r"$\propto\Delta x^2$")
    ax.set_xlabel(r"largest cell $\Delta x$ [mfp at $\sigma=1$]")
    ax.set_ylabel(r"relative $L_1$ error of $\phi$")
    ax.set_title(r"S1: steady absorber, $\sigma(x)=1+4x^2$, $S_8$", loc="left", color=INK)
    ax.legend(fontsize=9)
    save(fig, FIG / "s1_spatial_orders.png")


def fig_fixup(lines):
    sys.path.insert(0, str(REPO))
    from tests.sn.linear_problems import steady_absorber

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=False)
    for ax, sdx in zip(axes, (1.0, 10.0, 100.0)):
        e = np.linspace(0, 40.0, 41)
        sig = np.full(40, sdx)
        xc = 0.5 * (e[1:] + e[:-1])
        nf, ex, nfix = steady_absorber(e, sig, fixup=True)
        nn, _, _ = steady_absorber(e, sig, fixup=False)
        nl, _, _ = steady_absorber(e, sig, scheme="ld")
        k = slice(0, 8)
        ax.plot(xc[k], ex[k], "-", color=INK, label="exact (same ordinates)")
        ax.plot(xc[k], nn[k], "o:", color=MUTED, ms=4, label="DD, no fixup")
        ax.plot(xc[k], nf[k], "s--", color=SN_COLOR, ms=4, label=f"DD + fixup ({nfix} fixups)")
        ax.plot(xc[k], nl[k], "^--", color=DIFF_COLOR, ms=4, label="lumped LD")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(rf"$\sigma\Delta x={sdx:g}$", loc="left", color=INK)
        ax.set_xlabel("cell")
        lines.append(f"| sigma dx = {sdx:g} | {nfix} | {nn.min():.3g} | {nl.min():.3g} |")
    axes[0].set_ylabel(r"$\phi$ (unit inflow)")
    axes[0].legend(fontsize=8)
    fig.suptitle("S1: thick cells, DD with and without the set-to-zero fixup, vs LD", x=0.01, ha="left", color=INK)
    save(fig, FIG / "s1_thick_cells_fixup.png")


def fig_bath(lines):
    from sn.quadrature import naive_bias

    Ns = np.array([2, 4, 8, 16, 32, 64])
    b = np.array([naive_bias(n) for n in Ns])
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.loglog(Ns, 100 * b, "o-", color=SN_COLOR, label=r"Gauss–Legendre, $\psi_b=4F$")
    for n, v in zip(Ns, b):
        ax.annotate(f"{100 * v:.2f}%", (n, 100 * v), textcoords="offset points", xytext=(6, 4), fontsize=8, color=INK)
        lines.append(f"| S{n} | {100 * v:.3f}% |")
    ax.set_xlabel("number of ordinates $N$")
    ax.set_ylabel("excess bath current [%]")
    ax.set_title("S2: half-range defect of the naive bath (double-Gauss: 0)", loc="left", color=INK)
    save(fig, FIG / "s2_naive_bath_bias.png")


def fig_su_olson(lines):
    from sn.problems import su_olson

    times = (0.1, 1.0, 3.16228, 10.0)
    t0 = time.time()
    xc, out, err = su_olson.run(times, N=400, L=10.0, n_mu=16, dt=0.005)
    xc2, out2, _ = su_olson.run(times, N=200, L=10.0, n_mu=16, dt=0.01)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for k, t in enumerate(times):
        a = 0.35 + 0.65 * k / (len(times) - 1)
        axes[0].semilogy(xc, np.maximum(out[k][0], 1e-8), color=SN_COLOR, alpha=a, label=rf"$\tau={t:g}$")
        axes[1].semilogy(xc, np.maximum(out[k][1], 1e-8), color=SN_COLOR, alpha=a, label=rf"$\tau={t:g}$")
        d = np.max(np.abs(np.interp(xc2, xc, out[k][0]) - out2[k][0])) / out[k][0].max()
        lines.append(f"| tau = {t:g} | {out[k][0][0]:.5f} | {out[k][1][0]:.5f} | {d:.2e} |")
    for ax, name in zip(axes, ("radiation $W$", "material $V=T^4$")):
        ax.set_xlim(0, 6)
        ax.set_ylim(1e-5, 3)
        ax.set_xlabel("x [mfp]")
        ax.set_title(f"Su–Olson ($x_0=0.5$, $\\epsilon=1$): {name}", loc="left", color=INK)
    axes[0].legend(fontsize=9)
    lines.append(f"\nmax relative energy-balance error {err:.1e}; wall {time.time() - t0:.0f} s")
    save(fig, FIG / "s3_su_olson.png")


def fig_sio2(lines):
    from sn import sn as base
    from sn.problems import sio2

    drive = base.Drive(REPO / "src" / "imc" / "data" / "back_pulse.txt")
    ref = base.run_one(drive, 0.001, 3.0, 16, "double-gauss", "current", 1e-10, 1000)
    runs = {"frozen sn.py (S16, DD)": (ref, INK, "-"),
            "kernels.py, DD": (sio2.run_one(drive, 0.001, 3.0), SN_COLOR, "--"),
            "kernels.py, lumped LD": (sio2.run_one(drive, 0.001, 3.0, scheme="ld"), DIFF_COLOR, "-."),
            "kernels.py, DD, graded mesh": (sio2.run_one(
                drive, 0.001, 3.0, dx=np.diff(np.geomspace(1, 4, 101) - 1) * 0.1 / 3), IMC_COLOR, ":")}
    norm = base.SIGMA_SB * (165.0 * base.EV_TO_K) ** 4
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for lab, (r, col, ls) in runs.items():
        ax.plot(r["time_ns"], r["Fout"] / norm, ls, color=col, label=lab)
        br, pk, tp = sio2.breakout_and_peak(r)
        lines.append(f"| {lab} | {br:.4f} | {pk:.4f} | {tp:.4f} | {np.max(np.abs(r['energy_error'])):.1e} |")
    ax.set_xlim(0.8, 3.0)
    ax.set_xlabel("t [ns]")
    ax.set_ylabel(r"$F_{\rm out}/\sigma_{\rm SB}(165\,{\rm eV})^4$")
    ax.set_title("S0: SiO$_2$ foam, outgoing flux (the frozen baseline and the new kernel)", loc="left", color=INK)
    ax.legend(fontsize=9)
    save(fig, FIG / "s0_sio2_regression.png")


def main():
    lines = ["# Phase A (S0-S4) figures and numbers", "", "Generated by `python -m sn.verification.phase_a`.", ""]
    lines += ["## S0: SiO2 regression", "", "| run | breakout [ns] | peak | peak time [ns] | max energy err |", "|---|---|---|---|---|"]
    fig_sio2(lines)
    lines += ["", "## S1: spatial orders", "", "| case | observed order |", "|---|---|"]
    fig_orders(lines)
    lines += ["", "## S1: thick cells", "", "| case | fixups | min phi, DD no fixup | min phi, LD |", "|---|---|---|---|"]
    fig_fixup(lines)
    lines += ["", "## S2: naive Gauss bath bias", "", "| N | bias |", "|---|---|"]
    fig_bath(lines)
    lines += ["", "## S3: Su-Olson (S16, 400 cells, dt = 0.005)", "",
              "| time | W(0) | V(0) | max |W(200 cells, dt 0.01) - W| / max W |", "|---|---|---|---|"]
    fig_su_olson(lines)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
