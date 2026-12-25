"""Final results for the paper: every test against the semi-analytic solver, with every correction.

One registry (SPECS, RUNS) defines each test's runs; every run is cached as
results/final/<test>/runs/<run>.npz with its exact configuration in <run>.json, so the figures
are always drawn from cached data and any run can be rerun by name.

Corrections (md/misalignment/README.md, causes A-H):
  30 K target (E), graded log-mass surface mesh (D), 0.3% growth in the shocked region (F),
  analytic start at t0 where the solver's own coupling t/t_eq >~ 7 (C), seeded shock on a face
  and smeared (G), bath calibrated to the surface temperature or to the energy flux (A),
  chi = 1000 as the solver's one-temperature limit (C), late times where the patch fades (B).

Run names: <start>_<physics>[_<bath>]
  start   cold (t = 0) | seeded (solver's profile at the test's t_seed) | relay (cold start with chi = 1000,
          the solver's one-temperature limit, to t_seed; from its state on with the physics named)
  physics 2T (diffusion, chi = 1) | chi1000 (diffusion, coupling x 1000) | imc1..imc5 (IMC seeds)
  bath    (paper, default) | tcal (temperature-calibrated) | fcal (flux-calibrated)
          milne (transport runs of the paper since 24 Dec 2026): B_bath x 0.7104/(2/3) = 1.066, SimulationConfig.bath_extrapolation

    uv run python -m test_misalignment.final_results --list
    uv run python -m test_misalignment.final_results --run test5 seeded_2T --run test5 seeded_imc1
    uv run python -m test_misalignment.final_results --queue test1 test2 --jobs 2       # every missing run
    uv run python -m test_misalignment.final_results --status
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")

from rad_hydro_sim.verification import imc_vs_diffusion as ivd

REPO = ivd.REPO
ROOT = REPO / "results" / "final"
SOLVERS = REPO / "results" / "patching_poc"          # pickled AblationSolvers, solver_<label>.pkl
T_TARGET = 30.0
IMC = dict(radiation_solver="imc", imc_n_emission=5000, imc_n_bath=5000, imc_max_census=50000)


@dataclass(frozen=True)
class TestSpec:
    label: str                 # imc_vs_diffusion.HYDRO_CASES key (preset, dt_max)
    title: str
    t_paper: float             # the paper's time
    t_end: float               # end of the final runs (late panel if > t_paper)
    t_seed: float              # analytic start: the solver's t/t_eq there is >~ 5-7
    domain_mass: float         # g/cm^2: 1.15 x the solver's shock mass at t_end
    h_surface: float           # g/cm^2: equal cells across the ablated layer
    layer_mass: float          # g/cm^2: equal cells to here (>= 1.1 m_f(t_end))
    h_shock: float             # g/cm^2: cell-mass cap in the shocked region
    runs: tuple                # the run names of this test
    imc: dict = field(default_factory=lambda: dict(IMC))
    store_every: int = 50
    existing: dict = field(default_factory=dict)     # run name -> cached file elsewhere (same code)
    imc_t_end: float | None = None                   # IMC runs end here (when the late time adds nothing)


def _seeds(prefix, n=3):
    return tuple(f"{prefix}_imc{k}" for k in range(1, n + 1))


# convergence: "_h2" halves every cell mass (surface, layer and shocked region)
RELAY = ("relay_2T", "relay_imc1", "relay_imc2", "relay_imc3")
GOLD_RUNS = (*RELAY, "cold_2T", "cold_chi1000", "seeded_2T", "seeded_chi1000", *_seeds("seeded", 5), *_seeds("cold"),
             "seeded_2T_h2", "seeded_imc1_h2", "cold_chi1000_h2")
LIGHT_RUNS = (*RELAY, "cold_2T", "cold_chi1000", "cold_2T_tcal", "cold_2T_fcal", "cold_imc1_fcal", "cold_imc2_fcal",
              "cold_imc3_fcal", "seeded_2T", "seeded_chi1000", *_seeds("seeded", 5), *_seeds("cold"),
              "seeded_2T_h2", "seeded_imc1_h2", "cold_chi1000_h2")

SPECS = {
    # to 20 ns: m_f/m_s falls from 0.070 (2 ns) to 0.038 (Test 1), 0.081 to 0.053 (Test 2)
    "test1": TestSpec("test1_full", r"Test 1: Au, $\omega=0$, $T_s$ = 1 HeV", 2e-9, 20e-9, 1e-10,
                      0.143, 2.16e-5, 5.3e-3, 2e-4, (*GOLD_RUNS, "cold_chi1000_L500"), store_every=100),
    "test2": TestSpec("test2_full", r"Test 2: Au, $\omega=0$, $T_s\propto t^{\tau}$", 2e-9, 20e-9, 2e-10,
                      0.174, 1.78e-5, 8.7e-3, 2e-4, (*GOLD_RUNS, "cold_chi1000_L500"), store_every=100,
                      imc_t_end=2e-9),    # Pi - 1 = 0.006 already at 2 ns; IMC to 20 ns would take ~1 h per run
    # omega = -0.5: m_f ~ m_s before 0.1 ns (the patched solution needs t >> 0.1 ns); seeded at 0.3 ns
    # (t/t_eq = 16, m_f/m_s = 0.62).  Run to 50 ns, where m_f/m_s = 0.074: the patch fades.
    "test4": TestSpec("test4_full", r"Test 4: Au, $\omega=-0.5$", 2e-9, 50e-9, 3e-10,
                      0.120, 2.16e-5, 8.5e-3, 2e-4, (*GOLD_RUNS, "cold_chi1000_L1000"), store_every=100),
    # Cu: t/t_eq = 5.7 at 1 ns, 9.9 at 2 ns; seeded at 1.5 ns.  To 50 ns (m_f/m_s = 0.037).
    "test5": TestSpec("test5_full", r"Test 5: Cu, $\omega=0$", 2e-9, 50e-9, 1.5e-9,
                      0.320, 2e-5, 11.5e-3, 3e-4, (*LIGHT_RUNS, "cold_chi1000_L500"), store_every=100),
    # Test 3 and Test 6: the cached runs of test3_on_the_solver and al_long (EXISTING) plus the new ones.
    # Test 3 is costly (1.7e6 steps: the 1e-13 cm surface cells of rho ~ x^-0.5 set dt).
    "test3": TestSpec("test3_smooth", r"Test 3: Au, $\omega=+0.5$", 2e-9, 2e-9, 1e-10,
                      0.319, 2.16e-5, 1.5e-3, 3e-4, ("relay_2T", "relay_imc1", "relay_imc2", "relay_imc3"),
                      imc=dict(radiation_solver="imc", imc_n_emission=2000, imc_n_bath=2000, imc_max_census=20000),
                      store_every=2000),
    "test6": TestSpec("test6_full", r"Test 6: Al, $\omega=0$", 2e-9, 50e-9, 2e-9,
                      0.19, 2e-5, 2e-2, 2e-4, (*RELAY, "cold_2T_tcal", "cold_2T_fcal", "cold_imc1_fcal",
                                               "cold_imc2_fcal", "cold_imc3_fcal", "seeded_imc4", "seeded_imc5",
                                               "seeded_2T_h2", "seeded_imc1_h2", "cold_chi1000_h2",
                                               "cold_chi1000_L500"),
                      store_every=50),
}
# Test 3 and Test 6 were run by test3_on_the_solver and al_long with the same corrections; their
# cached runs are the final ones (same code, same configuration rules).
EXISTING = {
    "test3": {"cold_2T": "misalignment/test3_on_the_solver/runs/cold_2T_30K.npz",
              "cold_chi1000": "misalignment/test3_on_the_solver/runs/cold_2T_30K_chi1000.npz",
              "cold_chi100_fine": "misalignment/test3_on_the_solver/runs/cold_2T_30K_chi100_fine.npz",
              "cold_1T": "misalignment/test3_on_the_solver/runs/cold_1T_30K.npz",
              "seeded_2T": "misalignment/test3_on_the_solver/runs/seeded_2T_30K_smeared.npz",
              **{f"seeded_imc{k}": f"misalignment/test3_on_the_solver/runs/seeded_IMC_30K_smeared_seed{k}.npz"
                 for k in (1, 2, 3)},
              **{f"cold_imc{k}": f"misalignment/test3_on_the_solver/runs/cold_IMC_30K_seed{k}.npz" for k in (1, 2, 3)}},
    # Cu: al_long.py with LONG_MAT=cu (seeded at 1.5 ns, 320 mg/cm^2, to 50 ns), the same configuration
    "test5": {**{n: f"misalignment/cu_long/runs/{n}.npz" for n in ("cold_2T", "cold_chi1000", "seeded_2T",
                                                                    "seeded_chi1000")},
              **{f"seeded_imc{k}": f"misalignment/cu_long/runs/seeded_imc{k}.npz" for k in (1, 2, 3)},
              **{f"cold_imc{k}": f"misalignment/cu_long/runs/cold_imc{k}.npz" for k in (1, 2, 3)},
              "cold_sn8": "misalignment/cu_long/runs/cold_sn8.npz",
              **{f"cold_{p}_milne": f"misalignment/cu_long/runs/cold_{p}_milne.npz" for p in ("sn8", "imc1")}},
    "test6": {"cold_2T": "misalignment/al_long/runs/cold_2T.npz",
              "cold_chi1000": "misalignment/al_long/runs/cold_chi1000.npz",
              "seeded_2T": "misalignment/al_long/runs/seeded_2T.npz",
              "seeded_chi1000": "misalignment/al_long/runs/seeded_chi1000.npz",
              **{f"seeded_imc{k}": f"misalignment/al_long/runs/seeded_imc{k}.npz" for k in (1, 2, 3)},
              **{f"cold_imc{k}": f"misalignment/al_long/runs/cold_imc{k}.npz" for k in (1, 2, 3)},
              "cold_sn8": "misalignment/al_long/runs/cold_sn8.npz",
              **{f"cold_{p}_milne": f"misalignment/al_long/runs/cold_{p}_milne.npz" for p in ("sn8", "imc1")}},
}
# Phase C runs (cold, paper / calibrated baths, 300 K, the fine default meshes): the "before"
PHASE_C = {"test1": "test1_fine", "test2": "test2_fine", "test3": "test3_smooth", "test4": "test4_fine",
           "test5": "test5_fine", "test6": "test6_fine"}
PHASE_C_DIRS = {"paper": "imc_vs_diffusion", "tcal": "imc_vs_diffusion_calibrated",
                "fcal": "imc_vs_diffusion_calibrated_flux"}
BATH_OF = {"tcal": "calibrated", "fcal": "calibrated_flux"}
MILNE = 0.710446             # extrapolation length of the Milne problem [mean free paths]; the Marshak condition has 2/3


def paper_run(physics: str) -> str:
    """The run of the paper for this physics: transport (sn8, imc1) with the bath of the Milne problem, diffusion as it is."""
    return f"{physics}_milne" if physics in ("sn8", "imc1") else physics


def solver_masses(test: str, t: float):
    """(m_f, m_s) of the test's semi-analytic solution at t."""
    import pickle
    with open(SOLVERS / f"solver_{SPECS[test].label}.pkl", "rb") as f:
        s = pickle.load(f)
    return float(s.heat_solver.ablated_mass(time=t)), float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])


def relay_state(test: str):
    return ROOT / test / "runs" / "relay_state.npz"


def ensure_relay_state(test: str):
    """The chi = 1000 cold start to t_seed, its last state saved (run 'state_chi1000')."""
    if not relay_state(test).exists():
        from hydro_sim.problems.simulation_config import SimulationConfig
        from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
        relay_state(test).parent.mkdir(parents=True, exist_ok=True)
        case, cfg = case_and_config(test, "state_chi1000")
        simulate_rad_hydro(case, SimulationConfig(**cfg))
        print(f"  saved   {relay_state(test).relative_to(REPO)} at t = {np.load(relay_state(test))['t']:.4g} s")
    return relay_state(test)


def out_dir(test: str):
    return ROOT / test / "runs"


def run_path(test: str, name: str):
    if test in EXISTING and name in EXISTING[test]:
        return REPO / "results" / EXISTING[test][name]
    return out_dir(test) / f"{name}.npz"


# --------------------------------------------------------------------------- configuration
def case_and_config(test: str, name: str, t_end: float | None = None):
    spec = SPECS[test]
    parts = name.split("_")
    start, physics = parts[0], parts[1]
    bath = next((x for x in parts[2:] if x in BATH_OF), "paper")
    refine = 2.0 if "h2" in parts[2:] else 1.0
    spec = replace(spec, h_surface=spec.h_surface / refine, h_shock=spec.h_shock / refine)
    long = next((float(x[1:]) * 1e-9 for x in parts[2:] if x.startswith("L")), None)
    if long:
        # the patch-convergence runs ("_L<ns>"): to late times, domain and cells sized from the solver
        mf, ms = solver_masses(test, long)
        spec = replace(spec, t_end=long, domain_mass=1.15 * ms, layer_mass=max(spec.layer_mass, 1.1 * mf),
                       h_shock=max(spec.h_shock, 1.15 * ms / 1500), store_every=max(spec.store_every, 200))
        t_end = long
    t_end = t_end or spec.t_end
    if long:
        t_end = long
    hc = ivd.HYDRO_CASES[spec.label]
    base = ivd._hydro_case(replace(hc, x_max_mass=None), t_end)
    w = base.omega
    x_max = ((1.0 - w) * spec.domain_mass / base.rho0) ** (1.0 / (1.0 - w))
    case = replace(base, x_max=x_max, T_initial_Kelvin=T_TARGET, t_sec_end=t_end)
    cfg = dict(store_every=spec.store_every, show_plot=False, energy_diagnostics=True, dt_ramp_max=hc.dt_max,
               bath_drive=BATH_OF.get(bath, "paper"), **ivd.HYDRO_MATCHED)
    if "milne" in parts[2:]:
        cfg["bath_extrapolation"] = MILNE
    if start == "relay":
        cfg.update(initial_state_path=str(relay_state(test)))
        case = replace(case, initial_condition="from_state", t_sec_start=spec.t_seed)
    if start == "seeded":
        segs = ((1.0, spec.h_surface, spec.layer_mass), (1.003, spec.h_shock, float("inf")))
        cfg.update(mesh="log_mass", log_mass_first=spec.h_surface, log_mass_segments=segs,
                   seed_shock_on_face=True, seed_shock_smeared=True)
        case = replace(case, initial_condition="analytic_ablation", t_sec_start=spec.t_seed)
    elif start in ("cold", "relay", "state"):
        segs = ((1.03, spec.h_surface, spec.layer_mass), (1.003, spec.h_shock, float("inf")))
        cfg.update(mesh="log_mass", log_mass_first=1e-7, log_mass_segments=segs, dt_first_frac=2.5e-16)
    if bath != "paper":
        # the calibration tables cover the paper's time only
        t_end = min(t_end, spec.t_paper)
        case = replace(case, t_sec_end=t_end)
    if start == "state":            # the relay state: chi = 1000 from t = 0 to t_seed
        case = replace(case, t_sec_end=spec.t_seed)
        cfg.update(save_state_at=spec.t_seed * (1 - 1e-6), save_state_path=str(relay_state(test)))
    if physics.startswith("chi"):
        case = replace(case, chi=float(physics[3:]))
    elif physics.startswith("imc"):
        cfg.update(spec.imc, imc_seed=int(physics[3:]))
        if spec.imc_t_end:
            t_end = min(t_end, spec.imc_t_end)
            case = replace(case, t_sec_end=t_end)
    elif physics.startswith("sn"):              # deterministic transport (src/sn), S_N with N = sn<N> (S_8 is angle-converged)
        cfg.update(radiation_solver="sn", sn_n_mu=int(physics[2:] or 8))
        if spec.imc_t_end:
            t_end = min(t_end, spec.imc_t_end)
            case = replace(case, t_sec_end=t_end)
    return case, cfg


# --------------------------------------------------------------------------- one run
def fronts(m, T, rho, p, rho_init):
    mh, ms, _ = ivd.fronts_of_profile(m, T, rho, p, rho_init)
    if not np.isfinite(mh):
        return mh, ms, np.nan
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    j = int(np.searchsorted(mc, mh))
    return mh, ms, float(p[j:j + 15].max()) if j < m.size else np.nan


def _jsonable(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (tuple, list)):
            v = [list(x) if isinstance(x, tuple) else x for x in v]
        out[k] = v if isinstance(v, (int, float, str, bool, list, type(None))) else repr(v)
    return out


def run(test: str, name: str, t_end: float | None = None, n_frames: int = 400, force: bool = False, tag: str = ""):
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro

    path = run_path(test, name)
    if tag:
        path = out_dir(test) / "probes" / f"{name}{tag}.npz"
    if path.exists() and not force:
        print(f"  cached  {path.relative_to(REPO)}", flush=True)
        return path
    if path.with_suffix(".skip").exists() and not force:  # deferred by hand (too slow for this pass)
        print(f"  skipped {path.relative_to(REPO)} ({path.with_suffix('.skip').read_text().strip()})", flush=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if name.startswith("relay"):
        ensure_relay_state(test)
    case, cfg = case_and_config(test, name, t_end)
    meta_json = dict(test=test, run=name, case=_jsonable(case.__dict__), config=_jsonable(cfg),
                     command=f"uv run python -m test_misalignment.final_results --run {test} {name}")
    wall = time.time()
    _, _, meta, hist = simulate_rad_hydro(case, SimulationConfig(**cfg))
    wall = time.time() - wall
    m = hist.m[0]
    rho_init = ivd._initial_density(m, case)
    fr = np.array([fronts(m, hist.T_material[k], hist.rho[k], hist.p[k], rho_init) for k in range(hist.t.size)])
    t0 = max(float(hist.t[0]), 1e-13)
    targets = np.unique(np.concatenate((np.geomspace(t0 * 1.0001, hist.t[-1], n_frames),
                                        [x for x in (0.5e-9, 1e-9, 1.5e-9, 2e-9, 5e-9, 1e-8, 2e-8, 5e-8)
                                         if hist.t[0] < x <= hist.t[-1] * (1 + 1e-9)])))
    keep = np.unique(np.concatenate(([int(np.argmin(np.abs(hist.t - x))) for x in targets], [hist.t.size - 1])))
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    b = meta["energy_budget"]
    err = float(np.max(np.abs(b["relative_error"])))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, t=hist.t[keep], m=m, x=f32(hist.x[keep]), rho=f32(hist.rho[keep]), p=f32(hist.p[keep]),
             u=f32(hist.u[keep]), T_material=f32(hist.T_material[keep]), T_rad=f32(hist.T[keep]),
             series_t=hist.t, m_heat=fr[:, 0], m_shock=fr[:, 1], p_dense=fr[:, 2],
             T_surface=hist.T_material[:, 0], Trad_surface=hist.T[:, 0],
             steps=len(b["t"]) - 1, wall=wall, max_energy_error=err, t_start=hist.t[0], chi=case.chi)
    os.replace(tmp, path)
    meta_json.update(steps=len(b["t"]) - 1, wall_s=wall, max_energy_error=err, cells=int(m.size))
    path.with_suffix(".json").write_text(json.dumps(meta_json, indent=1))
    print(f"  ran     {path.relative_to(REPO)}: {m.size} cells, {len(b['t']) - 1} steps, wall {wall:.0f} s, "
          f"energy error {err:.1e}", flush=True)
    return path


def priority(name: str) -> int:
    """Queue order: diffusion first (minutes), then the final IMC runs, then the rest."""
    if "_L" in name:
        return 3
    if "imc" not in name and "h2" not in name:
        return 0
    if name in ("relay_imc1", "seeded_imc1"):
        return 1
    if name in ("relay_imc2", "relay_imc3", "seeded_imc2", "seeded_imc3", "cold_imc1_fcal"):
        return 2
    if name in ("cold_imc1", "seeded_2T_h2", "cold_chi1000_h2"):
        return 3
    return 4


def missing(tests):
    pairs = [(t, n) for t in tests for n in SPECS[t].runs if not run_path(t, n).exists()]
    return sorted(pairs, key=lambda p: (priority(p[1]), tests.index(p[0])))


def queue(pairs, jobs: int):
    """Each run as its own process, `jobs` at a time; logs in results/final/<test>/logs/."""
    from concurrent.futures import ThreadPoolExecutor

    def one(pair):
        test, name = pair
        log = ROOT / test / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, "-m", "test_misalignment.final_results", "--run", test, name],
                                stdout=f, stderr=subprocess.STDOUT, cwd=REPO / "src").returncode
        print(f"  {'done' if rc == 0 else 'FAILED'} {test} {name}", flush=True)

    for test in sorted({t for t, n in pairs if n.startswith("relay")}):
        ensure_relay_state(test)
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, pairs))


def status():
    for t in [*SPECS, *EXISTING]:
        names = SPECS[t].runs if t in SPECS else EXISTING[t]
        for n in names:
            p = run_path(t, n)
            j = p.with_suffix(".json")
            info = json.loads(j.read_text()) if j.exists() else {}
            print(f"{t:6s} {n:22s} {'ok' if p.exists() else '--':3s} "
                  f"{info.get('wall_s', float('nan')) / 60:7.1f} min  {info.get('steps', '')}")


def main(argv=None):
    import logging
    logging.disable(logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", metavar=("TEST", "RUN"))
    ap.add_argument("--t-end", type=float)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="", help="probe runs: results/final/<test>/runs/probes/<run><tag>.npz")
    ap.add_argument("--queue", nargs="+", metavar="TEST")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--pairs", nargs="+", metavar="TEST:RUN", help="explicit queue order (missing runs only)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for t, s in SPECS.items():
            print(t, " ".join(s.runs))
    if a.status:
        status()
    for test, name in a.run or ():
        run(test, name, a.t_end, force=a.force, tag=a.tag)
    if a.queue:
        queue(missing(a.queue), a.jobs)
    if a.pairs:
        pairs = [tuple(x.split(":")) for x in a.pairs]
        queue([(t, n) for t, n in pairs if not run_path(t, n).exists()], a.jobs)


if __name__ == "__main__":
    main()
