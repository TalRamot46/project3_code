"""Phase D (plan S8-S10): accuracy of the S_N rad-hydro runs.

    python -m sn.verification.phase_d --study {angle,space,newton,time} --tests test1 ... [--runs-only]

  angle   S8: N in {4, 8, 16, 32, 64} (double-Gauss) on Tests 1, 4, 6.
  space   S9: DD + fixup vs lumped LD on Test 1 at 250, 500, 1000 cells (and 2500).
  newton  S10: newton_outer = 0 vs 2 on Tests 1, 2 (the L1/L2 lag shared with IMC).
  time    CFL and dt_ramp_max / 2 and / 4 on Test 1 (time discretization).
Runs: results/sn/phase_d/runs; figures and tables: results/sn/phase_d.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from sn.problems import radiation_only as RO
from sn.verification.common import K_PER_HEV, MATCHED, simulate
from sn.verification.phase_c import RUNS as C_RUNS, analytic_laws, imc_fronts, load as load_c
from sn.verification.style import DIFF_COLOR, IMC_COLOR, INK, MUTED, RESULTS, SN_COLOR, plt, restyle, save

OUT = RESULTS / "phase_d"
RUNS = OUT / "runs"
ANGLES = (4, 8, 16, 32, 64)
CELLS = (250, 500, 1000, 2500)


def _cfg(test, N=None, dt_scale=1.0, store_scale=1.0):
    spec = RO.spec(test)
    c = dict(RO.config_items(test), store_every=max(1, int(spec.store_every * store_scale)), **MATCHED)
    if N is not None:
        c["N"] = N
    c["dt_ramp_max"] = spec.dt_max * dt_scale
    return c


def variants(study, test):
    """(name, SimulationConfig items) of one study."""
    sn = dict(radiation_solver="sn")
    if study == "angle":
        return [(f"sn{n}", dict(_cfg(test), **sn, sn_n_mu=n)) for n in ANGLES]
    if study == "space":
        out = []
        for N in CELLS:
            sc = N / RO.spec(test).N
            out.append((f"N{N}_dd", dict(_cfg(test, N, store_scale=sc), **sn, sn_n_mu=16)))
            out.append((f"N{N}_ld", dict(_cfg(test, N, store_scale=sc), **sn, sn_n_mu=16, sn_scheme="ld")))
            out.append((f"N{N}_diffusion", dict(_cfg(test, N, store_scale=sc))))
        return out
    if study == "newton":
        return [(f"newton{k}", dict(_cfg(test), **sn, sn_n_mu=16, sn_newton_outer=k)) for k in (0, 2)]
    if study == "time":
        # dt is set by min(ramp cap, acoustic CFL); in the full runs the CFL binds, so the time
        # step is refined through the CFL number (and the ramp cap with it).
        from hydro_sim.problems.simulation_config import SimulationConfig
        cfl = SimulationConfig().CFL
        return [(f"dt{f}", dict(_cfg(test, dt_scale=1 / f, store_scale=f), CFL=cfl / f, **sn, sn_n_mu=16))
                for f in (1, 2, 4)]
    raise ValueError(study)


def run(study, test, only=None, rerun=False):
    case = RO.case(test, scenario="full_rad_hydro")
    out = {}
    for name, cfg in variants(study, test):
        if only and name not in only:
            continue
        out[name] = simulate(case, RUNS / f"{test}_{study}_{name}.npz", rerun, **cfg)
    return out


def _load(study, test):
    out = {}
    for name, _ in variants(study, test):
        f = RUNS / f"{test}_{study}_{name}.npz"
        if f.exists():
            out[name] = dict(np.load(f, allow_pickle=True))
    return out


def front(run, key="m_heat", t=2e-9):
    return float(np.interp(t, run["series_t"], run[key]))


def report_angle(tests):
    load_c(tests[0])          # imports rad_hydro_sim (which sets the 'classic' style) before restyling
    restyle()
    lines = ["## S8: convergence in the number of ordinates (Tests 1, 4, 6; DD, double-Gauss)", "",
             "| test | quantity at 2 ns | " + " | ".join(f"S_{n}" for n in ANGLES) + " | diffusion |",
             "|---|---|" + "---|" * (len(ANGLES) + 1)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for test, mk in zip(tests, "osD^v"):
        r = _load("angle", test)
        if len(r) < 2:
            continue
        d = load_c(test).get("diffusion")
        ns = [n for n in ANGLES if f"sn{n}" in r]
        ref = r[f"sn{ns[-1]}"]
        for key, name in (("m_heat", "heat front"), ("m_shock", "shock"), ("T_s", "T_s")):
            v = [r[f"sn{n}"][key][-1] if key == "T_s" else front(r[f"sn{n}"], key) for n in ns]
            dv = (d[key][-1] if key == "T_s" else front(d, key)) if d is not None else np.nan
            sc = 1 / K_PER_HEV if key == "T_s" else 1e3
            lines.append(f"| {test} | {name} | " + " | ".join(f"{x * sc:.5g}" for x in v) + f" | {dv * sc:.5g} |")
        e_heat = [abs(front(r[f"sn{n}"]) / front(ref) - 1) for n in ns[:-1]]
        e_ts = [abs(r[f"sn{n}"]["T_s"][-1] / ref["T_s"][-1] - 1) for n in ns[:-1]]
        ax[0].loglog(ns[:-1], np.maximum(e_heat, 1e-9), mk + "-", color=SN_COLOR, label=test)
        ax[1].loglog(ns[:-1], np.maximum(e_ts, 1e-9), mk + "-", color=INK, label=test)
        if d is not None:
            ax[0].axhline(abs(front(d) / front(ref) - 1), color=DIFF_COLOR, ls=":", lw=1)
    ax[0].set_title(rf"heat front: $|S_N/S_{{{ANGLES[-1]}}}-1|$ at 2 ns (dotted: diffusion)", loc="left", color=INK)
    ax[1].set_title(rf"surface $T_s$: $|S_N/S_{{{ANGLES[-1]}}}-1|$ at 2 ns", loc="left", color=INK)
    for a in ax:
        a.set_xlabel("N")
        a.set_xticks(ANGLES[:-1], [str(n) for n in ANGLES[:-1]])
        a.minorticks_off()
        a.legend(fontsize=8)
    save(fig, OUT / "figures" / "s8_angular_convergence.png")
    return lines


def report_space(test="test1"):
    from sn.verification.phase_c import IMC_DIR
    r = _load("space", test)
    imc = load_c(test)["imc"]
    imc_fine = [dict(np.load(f)) for f in sorted(IMC_DIR.glob(f"{test}_fine_imc[0-9].npz"))]
    laws = analytic_laws(test, [2e-9])
    imc_pts = []                                   # (cells, fronts dict, energy) of the IMC runs
    for runs_, cells in ((imc, RO.spec(test).N), (imc_fine, int(round(2.5 * RO.spec(test).N)))):
        if runs_:
            imc_pts.append((cells, imc_fronts(test, runs_), np.mean([q["budget_rad_in_left"][-1] for q in runs_])))
    restyle()
    lines = [f"## S9: DD + fixup vs lumped LD vs diffusion on {test}, by mesh (S_16)", "",
             "| cells | DD heat front | LD heat front | diffusion heat front | DD shock | LD shock | diffusion shock "
             "| DD energy in | LD energy in | DD fixups |", "|---|---|---|---|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for scheme, col, mk in (("dd", SN_COLOR, "o-"), ("ld", INK, "s--"), ("diffusion", DIFF_COLOR, "^:")):
        Ns = [N for N in CELLS if f"N{N}_{scheme}" in r]
        for a, key in zip(ax, ("m_heat", "m_shock", "energy")):
            if key == "energy":
                v = [r[f"N{N}_{scheme}"]["budget_rad_in_left"][-1] / 1e10 for N in Ns]
            else:
                v = [front(r[f"N{N}_{scheme}"], key) * 1e3 for N in Ns]
            a.semilogx(Ns, v, mk, color=col, label={"dd": "S_16 DD + fixup", "ld": "S_16 lumped LD",
                                                    "diffusion": "diffusion"}[scheme])
    from sn.verification.phase_c import imc_at
    for a, key, j in zip(ax, ("m_heat", "m_shock", "energy"), (0, 1, None)):
        if key == "energy":
            a.axhline(laws["energy_in"][0] / 1e10, color=MUTED, lw=1, label="paper closed form")
            a.plot([c for c, _, _ in imc_pts], [e / 1e10 for _, _, e in imc_pts], "D", color=IMC_COLOR, ms=8,
                   label="IMC (3 seeds)")
        else:
            a.axhline(laws[key][0] * 1e3, color=MUTED, lw=1, label="semi-analytic")
            pts = [(c, imc_at(fr, 2.0)) for c, fr, _ in imc_pts]
            a.errorbar([c for c, h in pts if h is not None], [h[0][j] * 1e3 for c, h in pts if h is not None],
                       yerr=[2e3 * h[1][j] for c, h in pts if h is not None], fmt="D", color=IMC_COLOR, ms=8,
                       label="IMC (3 seeds, 2 s.e.)")
        a.set_xlabel("cells")
        a.set_xscale("log")
        a.set_xlim(180, 3500)
    ax[0].set_ylabel(r"$m$ [mg/cm$^2$]")
    ax[0].set_title("heat front at 2 ns", loc="left", color=INK)
    ax[1].set_title("shock at 2 ns", loc="left", color=INK)
    ax[2].set_title(r"net energy in by 2 ns [$10^{10}$ erg/cm$^2$]", loc="left", color=INK)
    ax[0].legend(fontsize=8)
    ax[2].legend(fontsize=8)
    save(fig, OUT / "figures" / f"s9_{test}_mesh_dd_vs_ld.png")
    for N in CELLS:
        if f"N{N}_dd" not in r:
            continue
        g = lambda name, key: (front(r[name], key) * 1e3 if name in r else np.nan)  # noqa: E731
        e = lambda name: (r[name]["budget_rad_in_left"][-1] if name in r else np.nan)  # noqa: E731
        lines.append(f"| {N} | {g(f'N{N}_dd', 'm_heat'):.4g} | {g(f'N{N}_ld', 'm_heat'):.4g} | "
                     f"{g(f'N{N}_diffusion', 'm_heat'):.4g} | {g(f'N{N}_dd', 'm_shock'):.4g} | "
                     f"{g(f'N{N}_ld', 'm_shock'):.4g} | {g(f'N{N}_diffusion', 'm_shock'):.4g} | "
                     f"{e(f'N{N}_dd'):.4g} | {e(f'N{N}_ld'):.4g} | {int(r[f'N{N}_dd']['fixups'])} |")
    return lines


def report_newton_time(tests):
    lines = ["## S10 and time step: re-linearization and dt (S_16, DD)", "",
             "| test | run | heat front 2 ns [mg/cm^2] | shock [mg/cm^2] | T_s [HeV] | energy in | mean sweeps | wall [s] |",
             "|---|---|---|---|---|---|---|---|"]
    for test in tests:
        for study in ("newton", "time"):
            for name, run_ in _load(study, test).items():
                lines.append(f"| {test} | {study}:{name} | {front(run_) * 1e3:.5g} | {front(run_, 'm_shock') * 1e3:.5g} "
                             f"| {run_['T_s'][-1] / K_PER_HEV:.5f} | {run_['budget_rad_in_left'][-1]:.5g} "
                             f"| {float(run_['mean_sweeps']):.1f} | {float(run_['wall']):.0f} |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["angle", "space", "newton", "time", "report"], default="report")
    ap.add_argument("--tests", nargs="*", default=["test1"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args(argv)
    if args.study != "report":
        for test in args.tests:
            run(args.study, test, args.only, args.rerun)
        return
    lines = ["# Phase D (S8-S10): accuracy of the S_N rad-hydro runs", "",
             "Generated by `python -m sn.verification.phase_d` (report); runs with `--study ...`.", ""]
    lines += report_angle(["test1", "test4", "test6"]) + [""]
    lines += report_space("test1") + [""]
    lines += report_newton_time(["test1", "test2"])
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
