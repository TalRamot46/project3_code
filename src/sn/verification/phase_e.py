"""Phase E (plan S11): the S_N / diffusion / IMC comparison machine and the paper figures.

    python -m rad_hydro_sim.verification.transport_vs_diffusion           # everything
    python -m sn.verification.phase_e --stage {fine,figures} --tests ...

S_N needs no seeds: it runs at two resolutions, the Phase C run (coarse: the test's
mesh, S_16, dt_max) and a fine one (2.5x the cells, S_32, dt_max / 2), and the paper
figures plot the fine run with |fine - coarse| as its error band.  Diffusion runs at
the same two resolutions, so each S_N-diffusion difference can be attributed:

  * it does not shrink from coarse to fine  -> transport physics;
  * it shrinks (by more than half)          -> discretization.

IMC (results/imc_vs_diffusion, 3 seeds) is compared at its stored snapshots: S_N vs
IMC is consistent when |S_N - IMC| <= 2 s.e.(IMC) + |S_N fine - coarse| + the
S_N-vs-S_N difference between the IMC's mesh and S_N's coarse mesh (equal here).
"""
from __future__ import annotations

import argparse

import numpy as np

from sn.problems import radiation_only as RO
from sn.verification import phase_c as C
from sn.verification.common import K_PER_HEV, MATCHED, simulate
from sn.verification.style import (DIFF_COLOR, IMC_COLOR, INK, MUTED, RESULTS, SIM_COLORS, SN_COLOR, SN_RAMP,
                                   plt, restyle, save)

OUT = RESULTS / "phase_e"
RUNS = OUT / "runs"
FINE_CELLS = 2.5
FINE_DT = 0.5
FINE_N_MU = 32
# Test 3's graded mesh costs 7 h at 2.5x the cells (md/misalignment); its fine run refines angle and time only.
CELL_SCALE = {"test3": 1.0}
KEYS = (("m_heat", "heat front", 1e3, "mg/cm^2"), ("m_shock", "shock", 1e3, "mg/cm^2"),
        ("p_abl", "ablation pressure", 1e-12, "Mbar"), ("T_s", "surface T", 1 / K_PER_HEV, "HeV"))


def fine_cfg(test):
    spec = RO.spec(test)
    sc = CELL_SCALE.get(test, FINE_CELLS)
    cfg = dict(RO.config_items(test), **MATCHED)
    cfg["N"] = int(round(spec.N * sc))
    cfg["dt_ramp_max"] = spec.dt_max * FINE_DT
    cfg["store_every"] = max(1, int(spec.store_every * sc / FINE_DT))
    return cfg


def run_fine(test, rerun=False, solvers=("diffusion", "sn")):
    case = RO.case(test, scenario="full_rad_hydro")
    out = {}
    if "diffusion" in solvers:
        out["diffusion"] = simulate(case, RUNS / f"{test}_fine_diffusion.npz", rerun, **fine_cfg(test))
    if "sn" in solvers:
        out["sn"] = simulate(case, RUNS / f"{test}_fine_sn{FINE_N_MU}.npz", rerun, **fine_cfg(test),
                             radiation_solver="sn", sn_n_mu=FINE_N_MU)
    return out


def load(test):
    runs = C.load(test)
    # IMC at the fine mesh (imc_vs_diffusion's FINE_OF: 2.5x the cells, same dt); Test 3's fine IMC
    # (test3_smooth) has another mesh, so Test 3 keeps the coarse IMC.
    fine_imc = sorted(C.IMC_DIR.glob(f"{test}_fine_imc[0-9].npz")) if test != "test3" else []
    runs["imc_fine"] = [dict(np.load(f)) for f in fine_imc] or runs["imc"]
    runs["imc_fine_label"] = "2.5x cells" if fine_imc else "coarse mesh"
    for name, f in (("diffusion_fine", RUNS / f"{test}_fine_diffusion.npz"),
                    ("sn_fine", RUNS / f"{test}_fine_sn{FINE_N_MU}.npz")):
        if f.exists():
            runs[name] = dict(np.load(f, allow_pickle=True))
    return runs


def value(run, key, t):
    if key == "T_s":
        return float(np.interp(t, run["series_t"], run["T_s"]))
    return float(np.interp(t, run["series_t"], run[key]))


def attribution(test, runs, t=2e-9):
    """Rows: quantity, diff coarse/fine, S_N coarse/fine, band, Delta coarse/fine, verdict, IMC check."""
    rows = []
    imc = C.imc_fronts(test, runs["imc_fine"]) if runs["imc_fine"] else {}
    for j, (key, name, sc, unit) in enumerate(KEYS):
        dc, df = value(runs["diffusion"], key, t), value(runs["diffusion_fine"], key, t)
        sc_, sf = value(runs["sn16"], key, t), value(runs["sn_fine"], key, t)
        band = abs(sf - sc_)
        delta_c, delta_f = sc_ / dc - 1, sf / df - 1
        if abs(delta_c) < 2e-3 and abs(delta_f) < 2e-3:
            verdict = "none (<0.2%)"
        elif abs(delta_f) < 2e-3:
            verdict = "discretization"
        elif abs(delta_f) >= 0.75 * abs(delta_c):
            verdict = "transport"
        else:
            verdict = f"mixed: {delta_f:+.1%} remains (transport)"
        if CELL_SCALE.get(test, FINE_CELLS) == 1.0:
            verdict += " (mesh not refined: angle/time only)"
        imc_txt = ""
        hit = C.imc_at(imc, t * 1e9) if imc else None
        imc_c = C.imc_fronts(test, runs["imc"]) if runs["imc"] and runs["imc"] is not runs["imc_fine"] else {}
        hit_c = C.imc_at(imc_c, t * 1e9) if imc_c else None
        if key != "T_s" and hit is not None:
            m, se = hit
            gap = abs(sf - m[j])
            imc_mesh = abs(m[j] - hit_c[0][j]) if hit_c is not None else 0.0     # IMC's own coarse-fine change
            if gap <= 2 * se[j] + band:
                verdict_imc = "within 2 s.e. + S_N band"
            elif gap <= 2 * se[j] + band + imc_mesh:
                verdict_imc = f"within once IMC's mesh change ({imc_mesh / m[j]:.1%}) is counted"
            else:
                verdict_imc = f"outside (S_N band {band / m[j]:.1%}, IMC mesh change {imc_mesh / m[j]:.1%})"
            imc_txt = f"{m[j] * sc:.4g} +/- {2 * se[j] * sc:.1g}; |S_N-IMC| = {gap / m[j]:.1%}, {verdict_imc}"
        elif key == "T_s" and runs["imc_fine"]:
            vals = [r["T_material"][-1][0] for r in runs["imc_fine"]]
            m = np.mean(vals)
            imc_txt = f"{m * sc:.4g}; |S_N-IMC| = {abs(sf / m - 1):.1%}"
        rows.append((name, unit, dc * sc, df * sc, sc_ * sc, sf * sc, band * sc, delta_c, delta_f, verdict, imc_txt))
    return rows


def table(test, runs):
    lines = [f"### {RO.DESCRIPTION[test]}", "",
             f"Coarse: {RO.spec(test).N} cells (mesh option {dict(RO.spec(test).config) or 'default'}), "
             f"S_16, dt_max {RO.spec(test).dt_max:g} s. Fine: x{CELL_SCALE.get(test, FINE_CELLS):g} cells, "
             f"S_{FINE_N_MU}, dt_max x{FINE_DT:g}.", "",
             "| at 2 ns | diffusion coarse / fine | S_N coarse / fine (band) | S_N vs diffusion coarse / fine | "
             f"attribution | IMC, 3 seeds ({runs['imc_fine_label']}) |", "|---|---|---|---|---|---|"]
    for name, unit, dc, df, sc_, sf, band, delc, delf, verdict, imc_txt in attribution(test, runs):
        lines.append(f"| {name} [{unit}] | {dc:.4g} / {df:.4g} | {sc_:.4g} / {sf:.4g} (+/-{band:.2g}) | "
                     f"{delc:+.2%} / {delf:+.2%} | {verdict} | {imc_txt} |")
    return lines


def fig_paper(test, runs):
    """The paper figure: rho, p, u, T at 1, 1.5, 2 ns; semi-analytic, diffusion (fine), S_N (fine, with
    its coarse-fine band), IMC mean."""
    d, s, sc_, imc = runs["diffusion_fine"], runs["sn_fine"], runs["sn16"], runs["imc_fine"]
    sol = C.analytic(test)
    restyle()
    log_mass = test in ("test3", "test4")
    keys = (("rho", "density", r"$\rho$ [g/cm$^3$]", 1.0), ("p", "pressure", "p [Mbar]", 1e-12),
            ("u", "velocity", "u [km/s]", 1e-5), ("T_material", "temperature", "T [HeV]", 1 / K_PER_HEV))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4))
    for (key, akey, ylab, scl), ax in zip(keys, axes.ravel()):
        lims = []
        for j, tn in enumerate(C.SNAPS):
            k = int(np.argmin(np.abs(s["t"] - tn * 1e-9)))
            kc = int(np.argmin(np.abs(sc_["t"] - tn * 1e-9)))
            kd = int(np.argmin(np.abs(d["t"] - tn * 1e-9)))
            m = s["m"][k]
            mass = np.geomspace(1e-4 * m[0], m[-1], 1500) if log_mass else np.linspace(1e-9, m[-1], 1500)
            ex = sol.solve(mass=mass, time=s["t"][k])
            ax.plot(mass * 1e3, np.asarray(ex[akey], dtype=float) * scl, "-", color=INK, lw=1.1, zorder=5,
                    label="semi-analytic" if j == 0 else None)
            ax.plot(d["m"][kd] * 1e3, d[key][kd] * scl, "-", color=SIM_COLORS[j], lw=1.6,
                    label=f"diffusion {tn:g} ns")
            coarse_on_fine = np.interp(m, sc_["m"][kc], sc_[key][kc])
            band = np.abs(s[key][k] - coarse_on_fine)
            ax.fill_between(m * 1e3, (s[key][k] - band) * scl, (s[key][k] + band) * scl, color=SN_RAMP[j],
                            alpha=0.3, lw=0)
            ax.plot(m * 1e3, s[key][k] * scl, "--", color=SN_RAMP[j], lw=1.6, label=f"$S_N$ {tn:g} ns")
            lims += [np.nanmin(s[key][k] * scl), np.nanmax(s[key][k] * scl), np.nanmin(d[key][kd] * scl),
                     np.nanmax(d[key][kd] * scl)]
            if imc:
                ki = int(np.argmin(np.abs(imc[0]["t"] - tn * 1e-9)))
                mean = np.mean([r[key][ki] for r in imc], axis=0)
                ax.plot(imc[0]["m"][ki] * 1e3, mean * scl, ":", color=IMC_COLOR, lw=1.5,
                        label="IMC (mean of 3)" if j == 0 else None)
        if log_mass:
            ax.set_xscale("log")
        lo, hi = min(lims), max(lims)
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))   # the band's spikes at the shock are clipped
        ax.set_ylabel(ylab)
        ax.set_xlabel(r"mass $m$ [mg/cm$^2$]")
        ax.set_title(akey, loc="left", color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=8, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{RO.DESCRIPTION[test]}: semi-analytic, diffusion, $S_{{{FINE_N_MU}}}$ (band: |fine − coarse|; "
                 "it spikes where the shock moved between resolutions), IMC", x=0.01, ha="left", color=INK, fontsize=13)
    save(fig, OUT / "figures" / f"{test}_paper_profiles.png")


def fig_fronts(test, runs):
    restyle()
    t = runs["sn_fine"]["series_t"]
    t = t[t > 0.05e-9]
    laws = C.analytic_laws(test, t)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
    imc = C.imc_fronts(test, runs["imc_fine"]) if runs["imc_fine"] else {}
    for a, (key, name, scl, unit) in zip(ax, KEYS):
        ref = laws[key] if key != "T_s" else laws["T_s"] * K_PER_HEV
        for run, col, ls, lab in ((runs["diffusion_fine"], DIFF_COLOR, "-", "diffusion"),
                                  (runs["sn_fine"], SN_COLOR, "--", f"$S_{{{FINE_N_MU}}}$")):
            a.plot(t * 1e9, 100 * (np.interp(t, run["series_t"], run[key]) / ref - 1), ls, color=col, label=lab)
        band = np.abs(np.interp(t, runs["sn_fine"]["series_t"], runs["sn_fine"][key])
                      - np.interp(t, runs["sn16"]["series_t"], runs["sn16"][key])) / ref
        mid = np.interp(t, runs["sn_fine"]["series_t"], runs["sn_fine"][key]) / ref - 1
        a.fill_between(t * 1e9, 100 * (mid - band), 100 * (mid + band), color=SN_COLOR, alpha=0.2, lw=0,
                       label="$S_N$ coarse–fine band")
        if imc and key != "T_s":
            j = ("m_heat", "m_shock", "p_abl").index(key)
            tt = np.array(list(imc))
            lv = C.analytic_laws(test, tt * 1e-9)[key]
            a.errorbar(tt, [100 * (imc[x][0][j] / l_ - 1) for x, l_ in zip(tt, lv)],
                       yerr=[200 * imc[x][1][j] / l_ for x, l_ in zip(tt, lv)], fmt="D", color=IMC_COLOR, ms=5,
                       label="IMC (2 s.e.)")
        a.axhline(0, color=MUTED, lw=0.8)
        late = t > 0.3e-9
        vals = [100 * (np.interp(t[late], r["series_t"], r[key]) / ref[late] - 1)
                for r in (runs["diffusion_fine"], runs["sn_fine"])]
        lo, hi = min(min(np.nanmin(v) for v in vals), 0.0), max(max(np.nanmax(v) for v in vals), 0.0)
        pad = 0.25 * (hi - lo) + 1.0
        a.set_ylim(lo - pad, hi + pad)
        a.set_xlabel("t [ns]")
        a.set_title(f"{name}: relative to semi-analytic [%]", loc="left", color=INK, fontsize=10.5)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{RO.DESCRIPTION[test]}: fronts, ablation pressure and surface temperature",
                 x=0.01, ha="left", color=INK, fontsize=13)
    save(fig, OUT / "figures" / f"{test}_paper_fronts.png")


def fig_overview(all_runs):
    restyle()
    attr = {t_: attribution(t_, all_runs[t_]) for t_ in all_runs}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    names = list(all_runs)
    x = np.arange(len(names))
    for off, (key, name, *_), col in zip((-0.27, -0.09, 0.09, 0.27), KEYS, (SN_COLOR, INK, MUTED, "#2a9d8f")):
        dc = [attr[t_][[k[0] for k in KEYS].index(key)][7] for t_ in names]
        df = [attr[t_][[k[0] for k in KEYS].index(key)][8] for t_ in names]
        ax[0].bar(x + off, 100 * np.array(df), width=0.17, color=col, label=name)
        ax[0].plot(x + off, 100 * np.array(dc), "_", color=INK, ms=12, mew=2)
    ax[0].axhline(0, color=MUTED, lw=0.8)
    ax[0].set_xticks(x, names)
    ax[0].set_ylabel("S_N vs diffusion at 2 ns [%] (bar: fine, tick: coarse)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("transport correction, by test", loc="left", color=INK)
    for t_ in names:
        r = all_runs[t_]["sn_fine"]
        dep = r["depth"][-1]
        dm = attr[t_][0][8]
        ax[1].loglog(1 / dep, abs(dm), "o", color=SN_COLOR, ms=8)
        ax[1].annotate(t_, (1 / dep, abs(dm)), textcoords="offset points", xytext=(6, 3), color=INK)
    ax[1].set_xlabel(r"$1/\mathcal{T}$ of the ablated layer at 2 ns")
    ax[1].set_ylabel(r"$|m_{\rm front}^{S_N}/m_{\rm front}^{\rm diff}-1|$ (fine)")
    ax[1].set_title("heat-front correction vs inverse optical depth", loc="left", color=INK)
    save(fig, OUT / "figures" / "overview_transport_correction.png")


def fig_angular(all_runs):
    restyle()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for t_, col in zip(all_runs, ("#1f1f1d", "#6b6a64", "#7b3fa0", "#eb6834", "#2c6fbb", "#2a9d8f")):
        r = all_runs[t_]["sn_fine"]
        ax[0].plot(r["surf_t"] * 1e9, r["surf_mu2"], "-", color=col, lw=1.4, label=t_)
        ax[1].plot(r["surf_t"] * 1e9, r["surf_J_out"] / np.maximum(r["surf_J_in"], 1e-300), "-", color=col, lw=1.4,
                   label=t_)
    ax[0].axhline(1 / 3, color=INK, ls=":", lw=1)
    ax[0].set_ylim(0.25, 0.42)
    ax[0].set_title(r"$\langle\mu^2\rangle$ of the radiation at the bath face (1/3: diffusion)", loc="left", color=INK)
    ax[1].set_title(r"albedo of the target $J^-/J^+$ at the bath face", loc="left", color=INK)
    for a in ax:
        a.set_xlabel("t [ns]")
        a.legend(fontsize=8, ncol=2)
    save(fig, OUT / "figures" / "surface_angular_shape.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fine", "figures"], default="figures")
    ap.add_argument("--tests", nargs="*", default=list(RO.TESTS))
    ap.add_argument("--solvers", nargs="*", default=["diffusion", "sn"])
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args(argv)
    if args.stage == "fine":
        for t_ in args.tests:
            run_fine(t_, args.rerun, args.solvers)
        return
    all_runs = {}
    lines = ["# Phase E (S11): S_N vs diffusion vs IMC vs semi-analytic, Tests 1-6", "",
             "Generated by `python -m rad_hydro_sim.verification.transport_vs_diffusion`. "
             "Attribution: a difference that keeps more than half its size from the coarse to the fine "
             "resolution is transport physics; one that shrinks is discretization.", ""]
    for t_ in args.tests:
        runs = load(t_)
        if not all(k in runs for k in ("diffusion", "sn16", "diffusion_fine", "sn_fine")):
            print(f"{t_}: runs missing, skipped")
            continue
        all_runs[t_] = runs
        fig_paper(t_, runs)
        fig_fronts(t_, runs)
        lines += table(t_, runs) + [""]
    if all_runs:
        fig_overview(all_runs)
        fig_angular(all_runs)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
