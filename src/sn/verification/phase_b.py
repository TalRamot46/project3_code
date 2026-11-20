"""Phase B (plan S5): radiation-only Tests 1-6, S_N vs diffusion on one mesh and dt sequence.

    python -m sn.verification.phase_b [--tests test1 ...] [--rerun] [--figures-only]

Runs are cached in results/sn/phase_b/runs (untracked); figures and summary.md go
to results/sn/phase_b.
"""
from __future__ import annotations

import argparse

import numpy as np

from sn.problems import radiation_only as RO
from sn.verification.common import DIFFUSION_FLAGS, K_PER_HEV, simulate
from sn.verification.style import (DIFF_COLOR, INK, MUTED, RESULTS, SIM_COLORS, SN_COLOR, SN_RAMP, plt, restyle, save)

OUT = RESULTS / "phase_b"
RUNS = OUT / "runs"
N_MU = (4, 8, 16, 32)
STORE = 10          # frames every 10 steps


def run_test(test, rerun=False):
    case = RO.case(test)
    cfg = dict(RO.config_items(test), store_every=STORE)
    out = {"diffusion": simulate(case, RUNS / f"{test}_diffusion.npz", rerun, **cfg, **DIFFUSION_FLAGS)}
    for n in N_MU:
        out[f"sn{n}"] = simulate(case, RUNS / f"{test}_sn{n}.npz", rerun, **cfg, **DIFFUSION_FLAGS,
                                 radiation_solver="sn", sn_n_mu=n)
    return out


def bath_curve(test, t):
    from rad_hydro_sim.simulation.iterator import get_dimensionless_boundary_flux
    case = RO.case(test)
    solver, _ = get_dimensionless_boundary_flux(case)
    return np.array([float(solver.Tbath(time=ti)) for ti in t]) / K_PER_HEV, \
        case.T0_Kelvin * (t * 1e9) ** case.tau / K_PER_HEV


def figure_test(test, runs):
    restyle()
    d, s = runs["diffusion"], runs["sn16"]
    log_mass = test in ("test3", "test4")
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    # (a) profiles
    a = ax[0, 0]
    for k, (cd, cs) in enumerate(zip(SIM_COLORS, SN_RAMP)):
        if k >= len(d["t"]) - 1:
            break
        kk = [1, 2, 3][k] if len(d["t"]) > 3 else k
        a.plot(d["m"][kk] * 1e3, d["T_material"][kk] / K_PER_HEV, "-", color=cd, label=f"diffusion {d['t'][kk] * 1e9:.1f} ns")
        a.plot(s["m"][kk] * 1e3, s["T_material"][kk] / K_PER_HEV, "--", color=cs, label=f"$S_{{16}}$ {s['t'][kk] * 1e9:.1f} ns")
    if log_mass:
        a.set_xscale("log")
    else:
        a.set_xlim(0, 1.6 * np.nanmax(s["m_front"]) * 1e3)
    a.set_xlabel(r"mass $m$ [mg/cm$^2$]")
    a.set_ylabel("T [HeV]")
    a.set_title("(a) material temperature", loc="left", color=INK)
    a.legend(fontsize=7.5, ncol=2)
    # (b) surface temperature vs bath
    b = ax[0, 1]
    t = d["series_t"]
    tt = t[t > 0]
    Tb, Ts_target = bath_curve(test, tt)
    b.plot(tt * 1e9, Tb, ":", color=MUTED, label=r"$T_{\rm bath}$")
    b.plot(tt * 1e9, Ts_target, "-", color=INK, lw=1.2, label=r"$T_0t^\tau$ (self-similar $T_s$)")
    b.plot(t * 1e9, d["T_s"] / K_PER_HEV, "-", color=DIFF_COLOR, label="diffusion")
    for n, c in zip(N_MU, ("#e1cdee", "#c9a7de", "#9b62c2", "#5b2183")):
        r = runs[f"sn{n}"]
        b.plot(r["series_t"] * 1e9, r["T_s"] / K_PER_HEV, "--", color=c, label=f"$S_{{{n}}}$")
    b.set_ylim(0.6 * np.nanmin(Ts_target[tt > 0.05e-9]), 1.1 * np.nanmax(Tb[tt > 0.05e-9]))
    b.set_xlabel("t [ns]")
    b.set_ylabel("T [HeV]")
    b.set_title(r"(b) surface temperature $T_s$ (cell 0)", loc="left", color=INK)
    b.legend(fontsize=7.5, ncol=2)
    # (c) heat front ratio
    c_ = ax[0, 2]
    for n, col in zip(N_MU, ("#e1cdee", "#c9a7de", "#9b62c2", "#5b2183")):
        r = runs[f"sn{n}"]
        ratio = np.interp(t, r["series_t"], r["m_front"]) / d["m_front"] - 1.0
        c_.plot(t * 1e9, 100 * ratio, "-", color=col, label=f"$S_{{{n}}}$")
    c_.axhline(0, color=MUTED, lw=0.8)
    c_.set_xlim(0.1, t[-1] * 1e9)
    c_.set_ylim(-15, 15)
    c_.set_xlabel("t [ns]")
    c_.set_ylabel(r"$m_{\rm front}^{S_N}/m_{\rm front}^{\rm diff}-1$ [%]")
    c_.set_title("(c) heat front, S_N vs diffusion", loc="left", color=INK)
    c_.legend(fontsize=8)
    # (d) optical depth of the hot layer
    dd = ax[1, 0]
    dd.semilogy(t * 1e9, d["depth"], "-", color=DIFF_COLOR, label="diffusion")
    dd.semilogy(s["series_t"] * 1e9, s["depth"], "--", color=SN_COLOR, label="$S_{16}$")
    dd.axhline(1, color=MUTED, lw=0.8)
    pos = d["depth"][d["series_t"] > 0.05e-9]
    dd.set_ylim(max(0.3 * pos.min(), 1e-3), 3 * pos.max())
    dd.set_xlabel("t [ns]")
    dd.set_ylabel(r"$\mathcal{T}$ (hot layer, $T>T_s/2$)")
    dd.set_title(r"(d) optical depth $\mathcal{T}(t)$", loc="left", color=INK)
    dd.legend(fontsize=8)
    # (e) surface angular moments
    e = ax[1, 1]
    for n, col in zip(N_MU, ("#e1cdee", "#c9a7de", "#9b62c2", "#5b2183")):
        r = runs[f"sn{n}"]
        e.plot(r["surf_t"] * 1e9, r["surf_mu2"], "-", color=col, label=rf"$\langle\mu^2\rangle$, $S_{{{n}}}$")
    r = runs["sn16"]
    e.plot(r["surf_t"] * 1e9, r["surf_mu1"], "--", color=SN_COLOR, label=r"$\langle\mu\rangle$, $S_{16}$")
    e.axhline(1 / 3, color=INK, lw=1, ls=":", label="1/3 (isotropic / diffusion)")
    e.set_ylim(0, 0.6)
    e.set_xlabel("t [ns]")
    e.set_title("(e) angular shape at the surface (face 0)", loc="left", color=INK)
    e.legend(fontsize=7.5)
    # (f) convergence in N
    f = ax[1, 2]
    ref = runs["sn32"]
    for key, lab, mk in (("m_front", r"$m_{\rm front}$", "o"), ("T_s", r"$T_s$", "s")):
        errs = [abs(runs[f"sn{n}"][key][-1] / ref[key][-1] - 1) for n in N_MU[:-1]]
        f.loglog(N_MU[:-1], np.maximum(errs, 1e-12), mk + "-", color=SN_COLOR if key == "m_front" else INK,
                 label=f"{lab}: |S_N/S_32 - 1| at 2 ns")
        dif = abs(d[key][-1] / ref[key][-1] - 1)
        f.axhline(dif, color=DIFF_COLOR if key == "m_front" else MUTED, ls=":", lw=1,
                  label=f"{lab}: |diffusion/S_32 - 1| = {dif:.2%}")
    f.set_xlabel("N (ordinates)")
    f.set_title("(f) convergence in N", loc="left", color=INK)
    f.legend(fontsize=7.5)
    fig.suptitle(f"{RO.DESCRIPTION[test]}, radiation only (static mesh): S_N vs diffusion",
                 x=0.01, ha="left", color=INK, fontsize=14)
    save(fig, OUT / "figures" / f"{test}_radiation_only.png")


def summary(all_runs):
    restyle()
    lines = ["# Phase B (S5): radiation-only Tests 1-6, S_N vs diffusion", "",
             "Generated by `python -m sn.verification.phase_b`. Same mesh and dt sequence for every solver; "
             "diffusion with the Phase B flags (conservative u_m, Marshak vacuum right BC); S_N double-Gauss, DD.", "",
             "| test | T(2 ns) | m_front diff [mg/cm^2] | S_16 vs diff | S_32 vs diff | T_s diff [HeV] | T_s: S_16 vs diff "
             "| <mu^2>_surf (S_16) | max energy err (S_16) | mean/max sweeps | wall diff / S_16 [s] |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for test, runs in all_runs.items():
        d, s, s32 = runs["diffusion"], runs["sn16"], runs["sn32"]
        dm = s["m_front"][-1] / d["m_front"][-1] - 1
        rows.append((test, d["depth"][-1], dm, s32["m_front"][-1] / d["m_front"][-1] - 1,
                     s["T_s"][-1] / d["T_s"][-1] - 1))
        lines.append(f"| {test} | {d['depth'][-1]:.3g} | {d['m_front'][-1] * 1e3:.4g} | {dm:+.2%} | {rows[-1][3]:+.2%} "
                     f"| {d['T_s'][-1] / K_PER_HEV:.4f} | {rows[-1][4]:+.2%} | {s['surf_mu2'][-1]:.3f} "
                     f"| {float(s['max_energy_error']):.1e} | {float(s['mean_sweeps']):.1f} / {int(s['max_sweeps'])} "
                     f"| {float(d['wall']):.0f} / {float(s['wall']):.0f} |")
    order = sorted(rows, key=lambda r: -abs(r[2]))
    lines += ["", "Ordering by |S_16 - diffusion| in the heat front at 2 ns: " + " > ".join(r[0] for r in order), ""]
    # cross-test figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for r in rows:
        ax[0].loglog(1 / r[1], abs(r[2]), "o", color=SN_COLOR, ms=8)
        ax[0].annotate(r[0], (1 / r[1], abs(r[2])), textcoords="offset points", xytext=(6, 4), color=INK)
        ax[1].loglog(1 / r[1], abs(r[4]), "s", color=INK, ms=8)
        ax[1].annotate(r[0], (1 / r[1], abs(r[4])), textcoords="offset points", xytext=(6, 4), color=INK)
    ax[0].set_ylabel(r"$|m_{\rm front}^{S_{16}}/m_{\rm front}^{\rm diff}-1|$ at 2 ns")
    ax[1].set_ylabel(r"$|T_s^{S_{16}}/T_s^{\rm diff}-1|$ at 2 ns")
    for a in ax:
        a.set_xlabel(r"$1/\mathcal{T}$ (hot layer, 2 ns)")
    fig.suptitle("Radiation only: the transport correction against the inverse optical depth",
                 x=0.01, ha="left", color=INK)
    save(fig, OUT / "figures" / "summary_vs_optical_depth.png")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="*", default=list(RO.TESTS))
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args(argv)
    all_runs = {}
    for test in args.tests:
        print(test, flush=True)
        all_runs[test] = run_test(test, args.rerun)
        figure_test(test, all_runs[test])
    summary(all_runs)


if __name__ == "__main__":
    main()
