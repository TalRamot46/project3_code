"""Phase C (plan S6-S7): full Lagrangian rad-hydro Tests 1-6 with S_N, diffusion, IMC, semi-analytic.

    python -m sn.verification.phase_c --tests test1 ... [--rerun] [--runs-only | --figures-only]

S_N and diffusion run with the matched coupling (the manuscript's equations: no
radiation pressure, E_r per unit mass, compatible hydro energy), on the mesh and
dt sequence of rad_hydro_sim.verification.imc_vs_diffusion's HYDRO_CASES.  The IMC
runs are read from results/imc_vs_diffusion (made by that module), when present.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from sn.problems import radiation_only as RO
from sn.verification.common import K_PER_HEV, MATCHED, simulate
from sn.verification.style import (DIFF_COLOR, IMC_COLOR, INK, MUTED, REPO, RESULTS, SIM_COLORS, SN_COLOR,
                                   SN_RAMP, plt, restyle, save)

OUT = RESULTS / "phase_c"
RUNS = OUT / "runs"
IMC_DIR = REPO / "results" / "imc_vs_diffusion"
SNAPS = (1.0, 1.5, 2.0)


def run_test(test, rerun=False, solvers=("diffusion", "sn16"), label=None, extra=None, tag=""):
    spec = RO.spec(test)
    case = RO.case(test, scenario="full_rad_hydro")
    cfg = dict(RO.config_items(test), store_every=spec.store_every, **MATCHED, **(extra or {}))
    out = {}
    for name in solvers:
        opts = {} if name == "diffusion" else dict(radiation_solver="sn", sn_n_mu=int(name[2:].split("_")[0]))
        if name.endswith("_ld"):
            opts["sn_scheme"] = "ld"
        out[name] = simulate(case, RUNS / f"{test}{tag}_{name}.npz", rerun, **cfg, **opts)
    return out


def load(test, tag=""):
    runs = {}
    for f in sorted(RUNS.glob(f"{test}{tag}_*.npz")):
        runs[f.stem[len(test + tag) + 1:]] = dict(np.load(f, allow_pickle=True))
    label = RO.TESTS[test]
    runs["imc"] = [dict(np.load(f)) for f in sorted(IMC_DIR.glob(f"{label}_imc[0-9].npz"))]
    return runs


@lru_cache(maxsize=None)
def analytic(test):
    from menahem_new.ablation_solver_og import AblationSolver
    from rad_hydro_sim.verification.menahem_comparison import _ablation_kwargs_from_case
    return AblationSolver(**_ablation_kwargs_from_case(RO.case(test, scenario="full_rad_hydro")))


def analytic_laws(test, t):
    from rad_hydro_sim.simulation.radiation_step import a_Kelvin, c
    from rad_hydro_sim.verification.imc_vs_diffusion import heat_front_mass, shock_front_mass
    sol = analytic(test)
    hs = sol.heat_solver
    p0s = hs.Pf * hs.A**hs.a3 * hs.B**hs.b3
    Tb, tau, B, p = float(hs.Tb), float(hs.tau), float(hs.bath_B), float(hs.bath_power)
    k = 4.0 * tau + p + 1.0
    t = np.asarray(t, dtype=float)
    return dict(m_heat=np.array([heat_front_mass(sol, ti) or np.nan for ti in t]),
                m_shock=np.array([shock_front_mass(sol, ti) or np.nan for ti in t]),
                p_abl=p0s * t**hs.c3, energy_in=2.0 * 0.25 * a_Kelvin * c * Tb**4 * B * t**k / k,
                T_s=float(hs.Tb) * 0 + RO.case(test).T0_Kelvin * (t * 1e9) ** tau / K_PER_HEV)


def series(run, key, t):
    return np.interp(t, run["series_t"], run[key])


def imc_at(fr, t_ns, tol=0.02):
    """The imc_fronts entry within tol ns of t_ns, or None."""
    for k, v in fr.items():
        if abs(k - t_ns) <= tol:
            return v
    return None


def imc_fronts(test, imc):
    """IMC (m_heat, m_shock, p_abl) at its stored snapshots, recomputed with the current front
    definition (the series stored in the older IMC files may predate it): dict t -> (mean, s.e.)."""
    from rad_hydro_sim.verification.imc_vs_diffusion import fronts_of_profile, _initial_density
    case = RO.case(test, scenario="full_rad_hydro")
    out = {}
    for k, tk in enumerate(imc[0]["t"]):
        vals = []
        for r in imc:
            rho_init = r["rho"][0] if case.omega == 0 else _initial_density(r["m"][k], case)
            if case.omega == 0:
                rho_init = np.full_like(r["rho"][k], case.rho0)
            vals.append(fronts_of_profile(r["m"][k], r["T_material"][k], r["rho"][k], r["p"][k], rho_init))
        v = np.array(vals)
        se = v.std(0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.zeros(3)
        out[round(float(tk) * 1e9, 3)] = (v.mean(0), se)
    return out


# ------------------------------------------------------------------ figures
def fig_profiles(test, runs, log_mass=None):
    restyle()
    d, s, imc = runs["diffusion"], runs["sn16"], runs["imc"]
    sol = analytic(test)
    log_mass = test in ("test3", "test4") if log_mass is None else log_mass
    keys = (("rho", "density", r"$\rho$ [g/cm$^3$]", 1.0), ("p", "pressure", "p [Mbar]", 1e-12),
            ("u", "velocity", r"u [km/s]", 1e-5), ("T_material", "temperature", "T [HeV]", 1 / K_PER_HEV))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4))
    for (key, akey, ylab, sc), ax in zip(keys, axes.ravel()):
        for j, tn in enumerate(SNAPS):
            k = int(np.argmin(np.abs(d["t"] - tn * 1e-9)))
            if abs(d["t"][k] - tn * 1e-9) > 0.02e-9:
                continue
            mass = np.geomspace(1e-4 * d["m"][k][0], d["m"][k][-1], 1500) if log_mass else \
                np.linspace(1e-9, d["m"][k][-1], 1500)
            ex = sol.solve(mass=mass, time=d["t"][k])
            ax.plot(mass * 1e3, np.asarray(ex[akey], dtype=float) * sc, "-", color=INK, lw=1.2,
                    label="semi-analytic" if j == 0 else None, zorder=5)
            ax.plot(d["m"][k] * 1e3, d[key][k] * sc, "-", color=SIM_COLORS[j], lw=1.8,
                    label=f"diffusion {tn:g} ns")
            ks = int(np.argmin(np.abs(s["t"] - tn * 1e-9)))
            ax.plot(s["m"][ks] * 1e3, s[key][ks] * sc, "--", color=SN_RAMP[j], lw=1.8, label=f"$S_{{16}}$ {tn:g} ns")
            if imc:
                ki = int(np.argmin(np.abs(imc[0]["t"] - tn * 1e-9)))
                mean = np.mean([r[key][ki] for r in imc], axis=0)
                ax.plot(imc[0]["m"][ki] * 1e3, mean * sc, ":", color=IMC_COLOR, lw=1.6,
                        label="IMC (mean)" if j == 0 else None)
        if log_mass:
            ax.set_xscale("log")
        ax.set_ylabel(ylab)
        ax.set_xlabel(r"mass $m$ [mg/cm$^2$]")
        ax.set_title(akey, loc="left", color=INK)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle(f"{RO.DESCRIPTION[test]}, full rad-hydro: semi-analytic, diffusion, $S_{{16}}$"
                 + (", IMC" if imc else ""), x=0.01, ha="left", color=INK, fontsize=14)
    save(fig, OUT / "figures" / f"{test}_profiles.png")


def fig_diagnostics(test, runs):
    restyle()
    d, s, imc = runs["diffusion"], runs["sn16"], runs["imc"]
    t = d["series_t"][d["series_t"] > 0.02e-9]
    laws = analytic_laws(test, t)
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    # (a) fronts in mass vs the analytic laws
    a = ax[0, 0]
    for key, lab in (("m_heat", "heat front"), ("m_shock", "shock")):
        a.loglog(t * 1e9, laws[key] * 1e3, "-", color=INK, lw=1.2, label=f"analytic {lab}")
        a.loglog(t * 1e9, series(d, key, t) * 1e3, "-", color=DIFF_COLOR, lw=1.4, alpha=0.85,
                 label=f"diffusion {lab}")
        a.loglog(t * 1e9, series(s, key, t) * 1e3, "--", color=SN_COLOR, lw=1.4, label=f"$S_{{16}}$ {lab}")
        if imc:
            fr = imc_fronts(test, imc)
            j = 0 if key == "m_heat" else 1
            a.errorbar(list(fr), [fr[tk][0][j] * 1e3 for tk in fr], yerr=[2 * fr[tk][1][j] * 1e3 for tk in fr],
                       fmt="D", color=IMC_COLOR, ms=5, label=f"IMC {lab} (snapshots)")
    a.set_xlabel("t [ns]")
    a.set_ylabel(r"$m$ [mg/cm$^2$]")
    a.set_title(r"(a) $m_{\rm front}(t)$ and $m_{\rm shock}(t)$ vs the power laws", loc="left", color=INK)
    a.legend(fontsize=7, ncol=2)
    # (b) relative to analytic
    b = ax[0, 1]
    for key, mk in (("m_heat", "-"), ("m_shock", "--"), ("p_abl", ":")):
        b.plot(t * 1e9, 100 * (series(d, key, t) / laws[key] - 1), mk, color=DIFF_COLOR, label=f"diffusion {key}")
        b.plot(t * 1e9, 100 * (series(s, key, t) / laws[key] - 1), mk, color=SN_COLOR, label=f"$S_{{16}}$ {key}")
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_ylim(-25, 25)
    b.set_xlabel("t [ns]")
    b.set_ylabel("relative to semi-analytic [%]")
    b.set_title("(b) fronts and ablation pressure vs semi-analytic", loc="left", color=INK)
    b.legend(fontsize=7, ncol=2)
    # (c) surface temperature and bath
    c_ = ax[0, 2]
    from rad_hydro_sim.simulation.iterator import get_dimensionless_boundary_flux
    solver, _ = get_dimensionless_boundary_flux(RO.case(test, scenario="full_rad_hydro"))
    c_.plot(t * 1e9, [float(solver.Tbath(time=ti)) / K_PER_HEV for ti in t], ":", color=MUTED, label=r"$T_{\rm bath}$")
    c_.plot(t * 1e9, laws["T_s"], "-", color=INK, lw=1.2, label=r"$T_s=T_0t^\tau$ (semi-analytic)")
    c_.plot(d["series_t"] * 1e9, d["T_s"] / K_PER_HEV, "-", color=DIFF_COLOR, label="diffusion")
    c_.plot(s["series_t"] * 1e9, s["T_s"] / K_PER_HEV, "--", color=SN_COLOR, label="$S_{16}$")
    lo = np.nanmin(laws["T_s"])
    c_.set_ylim(0.5 * lo, 1.3 * np.nanmax([float(solver.Tbath(time=ti)) for ti in t[t > 0.1e-9]]) / K_PER_HEV)
    c_.set_xlabel("t [ns]")
    c_.set_ylabel("T [HeV]")
    c_.set_title(r"(c) $T_{\rm bath}$ vs surface $T_s$ (cell 0)", loc="left", color=INK)
    c_.legend(fontsize=8)
    # (d) energies
    e = ax[1, 0]
    for run, ls, lab in ((d, "-", "diffusion"), (s, "--", "$S_{16}$")):
        tb = run["budget_t"]
        col = DIFF_COLOR if ls == "-" else SN_COLOR
        e.loglog(tb * 1e9, run["budget_rad_in_left"], ls, color=col, label=f"{lab}: net inflow")
        e.loglog(tb * 1e9, run["budget_E_material"], ls, color=col, alpha=0.6, lw=1.2, label=f"{lab}: internal")
        e.loglog(tb * 1e9, np.maximum(run["budget_E_kinetic"], 1e-30), ls, color=col, alpha=0.35, lw=1.2,
                 label=f"{lab}: kinetic")
    e.loglog(t * 1e9, laws["energy_in"], "-", color=INK, lw=1.2, label="closed form (paper)")
    e.set_ylim(1e-3 * laws["energy_in"][-1], 3 * laws["energy_in"][-1])
    e.set_xlim(0.02, 2.2)
    e.set_xlabel("t [ns]")
    e.set_ylabel(r"energy [erg/cm$^2$]")
    e.set_title(f"(d) energies; max |budget error| diff {d['max_energy_error']:.0e}, "
                f"S_N {s['max_energy_error']:.0e}", loc="left", color=INK, fontsize=10)
    e.legend(fontsize=6.5, ncol=2)
    # (e) optical depth
    f = ax[1, 1]
    f.semilogy(d["series_t"] * 1e9, d["depth"], "-", color=DIFF_COLOR, label="diffusion")
    f.semilogy(s["series_t"] * 1e9, s["depth"], "--", color=SN_COLOR, label="$S_{16}$")
    f.axhline(1, color=MUTED, lw=0.8)
    pos = s["depth"][s["series_t"] > 0.05e-9]
    f.set_ylim(max(0.3 * np.nanmin(pos), 1e-3), 3 * np.nanmax(pos))
    f.set_xlabel("t [ns]")
    f.set_ylabel(r"$\mathcal{T}$ (hot layer, $T>T_s/2$)")
    f.set_title(r"(e) optical depth of the ablated layer $\mathcal{T}(t)$", loc="left", color=INK)
    f.legend(fontsize=8)
    # (f) x-t tracers and surface <mu^2>
    g = ax[1, 2]
    for j in range(d["tracer_x"].shape[1]):
        g.plot(d["series_t"] * 1e9, d["tracer_x"][:, j] * 1e4, "-", color=DIFF_COLOR, lw=0.7, alpha=0.6,
               label="diffusion tracers" if j == 0 else None)
        g.plot(s["series_t"] * 1e9, s["tracer_x"][:, j] * 1e4, "--", color=SN_COLOR, lw=0.7, alpha=0.8,
               label="$S_{16}$ tracers" if j == 0 else None)
    g.plot(s["series_t"] * 1e9, s["x_heat"] * 1e4, "-", color=INK, lw=1.4, label=r"$S_{16}$ heat front")
    g.plot(s["series_t"] * 1e9, s["x_shock"] * 1e4, "-.", color=INK, lw=1.4, label=r"$S_{16}$ shock")
    xs = s["x_shock"][np.isfinite(s["x_shock"])]
    g.set_ylim(np.nanmin(s["tracer_x"]) * 1e4, 1.5 * np.nanmax(xs) * 1e4 if xs.size else None)
    g.set_xlabel("t [ns]")
    g.set_ylabel(r"x [$\mu$m]")
    g.set_title(r"(f) x–t: Lagrangian tracers and fronts", loc="left", color=INK)
    g.legend(fontsize=7)
    fig.suptitle(f"{RO.DESCRIPTION[test]}, full rad-hydro: diagnostics", x=0.01, ha="left", color=INK, fontsize=14)
    save(fig, OUT / "figures" / f"{test}_diagnostics.png")


def table(test, runs):
    d, s, imc = runs["diffusion"], runs["sn16"], runs["imc"]
    t = np.array(SNAPS) * 1e-9
    laws = analytic_laws(test, t)
    rows = []
    for key, name, sc in (("m_heat", "heat front [mg/cm^2]", 1e3), ("m_shock", "shock [mg/cm^2]", 1e3),
                          ("p_abl", "ablation pressure [Mbar]", 1e-12)):
        for k, tk in enumerate(t):
            a, vd, vs = laws[key][k] * sc, series(d, key, tk) * sc, series(s, key, tk) * sc
            fr = imc_fronts(test, imc) if imc else {}
            j = ("m_heat", "m_shock", "p_abl").index(key)
            hit = imc_at(fr, tk * 1e9)
            vi = hit[0][j] * sc if hit is not None else np.nan
            rows.append(f"| {name} | {tk * 1e9:.1f} | {a:.4g} | {vd:.4g} ({vd / a - 1:+.1%}) | {vs:.4g} ({vs / a - 1:+.1%}) "
                        f"| {vi:.4g} | {vs / vd - 1:+.2%} |")
    e_an = analytic_laws(test, [d["budget_t"][-1]])["energy_in"][0]
    rows.append(f"| energy in [erg/cm^2] | 2.0 | {e_an:.4g} | {d['budget_rad_in_left'][-1]:.4g} "
                f"({d['budget_rad_in_left'][-1] / e_an - 1:+.1%}) | {s['budget_rad_in_left'][-1]:.4g} "
                f"({s['budget_rad_in_left'][-1] / e_an - 1:+.1%}) | | "
                f"{s['budget_rad_in_left'][-1] / d['budget_rad_in_left'][-1] - 1:+.2%} |")
    if imc:
        ei = np.mean([r["budget_rad_in_left"][-1] for r in imc])
        rows[-1] = rows[-1].replace("| | ", f"| {ei:.4g} ({ei / e_an - 1:+.1%}) | ", 1)
    hdr = [f"## {test}: {RO.DESCRIPTION[test]}", "",
           f"T(2 ns) = {s['depth'][-1]:.3g} (S_16), {d['depth'][-1]:.3g} (diffusion); T_s(2 ns): diffusion "
           f"{d['T_s'][-1] / K_PER_HEV:.4f}, S_16 {s['T_s'][-1] / K_PER_HEV:.4f} HeV ({s['T_s'][-1] / d['T_s'][-1] - 1:+.2%}); "
           f"max |energy error| diffusion {d['max_energy_error']:.1e}, S_16 {s['max_energy_error']:.1e}; "
           f"S_N sweeps mean/max {float(s['mean_sweeps']):.1f}/{int(s['max_sweeps'])}; wall diffusion "
           f"{float(d['wall']):.0f} s, S_16 {float(s['wall']):.0f} s; IMC seeds: {len(imc)}", "",
           "| quantity | t [ns] | semi-analytic | diffusion | S_16 | IMC mean (recomputed fronts) | S_16 vs diffusion |",
           "|---|---|---|---|---|---|---|"]
    return "\n".join(hdr + rows) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="*", default=list(RO.TESTS))
    ap.add_argument("--solvers", nargs="*", default=["diffusion", "sn16"])
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--runs-only", action="store_true")
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args(argv)
    texts = []
    for test in args.tests:
        if not args.figures_only:
            run_test(test, args.rerun, solvers=args.solvers)
        if args.runs_only:
            continue
        runs = load(test)
        if "sn16" not in runs or "diffusion" not in runs:
            print(f"{test}: runs missing, skipped")
            continue
        fig_profiles(test, runs)
        fig_diagnostics(test, runs)
        texts.append(table(test, runs))
        (OUT / "tables").mkdir(parents=True, exist_ok=True)
        (OUT / "tables" / f"{test}.md").write_text(texts[-1])
        print(texts[-1])


if __name__ == "__main__":
    main()
