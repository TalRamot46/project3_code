"""Paper I, the rad-hydro side: rerun a benchmark's one-temperature simulation, with a finer mesh if wanted.

What a run is (the same setup as the paper's runs, made by test_misalignment/final_results.py):
  - gray diffusion radiation hydrodynamics (rad_hydro_sim), coupling multiplied by chi (1000 = 1T limit);
  - the first paper's Marshak bath (bc="Marshak") or the solver's surface temperature imposed (bc="Dirichlet");
  - a 30 K cold target from t = 0;
  - a mesh graded in mass: equal cells of mass h_surface across the ablated layer, growing by 0.3% per cell
    beyond it up to the cap h_shock.  `refine` divides both h_surface and h_shock (refine 2 = the repo's "_h2").
The setup comes from final_results.case_and_config (unchanged); only the two cell masses, chi and bc are changed.

Output: results/continuation/paper1/runs/<tag>.npz + <tag>.json, tag = config.sim_tag(...), e.g.
test1_Marshak_chi1000_r1.5.  The npz has the same keys as the paper's runs (series_t, m_heat, m_shock, p_dense,
profiles at ~400 frames, ...), so every comparison script reads it the same way.
"""
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "theory_extensions"))
import _paths  # noqa: E402,F401
import numpy as np  # noqa: E402

from config import TESTS, SIM, OUT, RESULTS, sim_tag  # noqa: E402

os.environ.setdefault("TQDM_DISABLE", "1")
RUNS = OUT / "runs"


def case_and_config(test, refine, chi, bc, t_end_ns=None):
    """The paper's cold_chi1000 setup of `test`, with cell masses / refine, coupling chi and boundary bc."""
    from test_misalignment import final_results as fr
    spec = fr.SPECS[test]
    fr.SPECS[test] = replace(spec, h_surface=spec.h_surface / refine, h_shock=spec.h_shock / refine)
    try:
        case, cfg = fr.case_and_config(test, "cold_chi1000", None if t_end_ns is None else t_end_ns * 1e-9)
    finally:
        fr.SPECS[test] = spec
    case = replace(case, chi=float(chi), bc_type=bc)
    return case, cfg


def run(test, refine=None, chi=None, bc=None, t_end_ns=None, force=False):
    """Run (or reuse) one simulation; returns the npz path."""
    import logging
    logging.disable(logging.INFO)
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd
    from test_misalignment import final_results as fr

    refine = SIM["refine"] if refine is None else refine
    chi = SIM["chi"] if chi is None else chi
    bc = SIM["bc"] if bc is None else bc
    t_end_ns = SIM["t_end_ns"] if t_end_ns is None else t_end_ns
    tag = sim_tag(test, refine, chi, bc) + ("" if t_end_ns is None else f"_to{t_end_ns:g}ns")
    path = RUNS / f"{tag}.npz"
    if path.exists() and not force:
        print(f"  cached  {path.relative_to(RESULTS.parent)}", flush=True)
        return path
    RUNS.mkdir(parents=True, exist_ok=True)
    case, cfg = case_and_config(test, refine, chi, bc, t_end_ns)
    cmd = f"python src/continuation/paper1/run.py sim {test} --refine {refine:g} --chi {chi:g} --bc {bc}" + \
          ("" if t_end_ns is None else f" --t-end {t_end_ns:g}")
    meta = dict(test=test, tag=tag, refine=refine, chi=chi, bc=bc, command=cmd,
                case=fr._jsonable(case.__dict__), config=fr._jsonable(cfg))
    print(f"  running {tag} to {case.t_sec_end * 1e9:g} ns ...", flush=True)
    wall = time.time()
    _, _, info, hist = simulate_rad_hydro(case, SimulationConfig(**cfg))
    wall = time.time() - wall
    m = hist.m[0]
    rho_init = ivd._initial_density(m, case)
    fronts = np.array([fr.fronts(m, hist.T_material[k], hist.rho[k], hist.p[k], rho_init) for k in range(hist.t.size)])
    # stored frames: log-spaced, plus the comparison times
    t0 = max(float(hist.t[0]), 1e-13)
    want = np.unique(np.concatenate((np.geomspace(t0 * 1.0001, hist.t[-1], SIM["n_frames"]),
                                     [x * 1e-9 for x in TESTS[test]["times"] if x * 1e-9 <= hist.t[-1] * (1 + 1e-9)])))
    keep = np.unique(np.concatenate(([int(np.argmin(np.abs(hist.t - x))) for x in want], [hist.t.size - 1])))
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    b = info["energy_budget"]
    err = float(np.max(np.abs(b["relative_error"])))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, t=hist.t[keep], m=m, x=f32(hist.x[keep]), rho=f32(hist.rho[keep]), p=f32(hist.p[keep]),
             u=f32(hist.u[keep]), T_material=f32(hist.T_material[keep]), T_rad=f32(hist.T[keep]),
             series_t=hist.t, m_heat=fronts[:, 0], m_shock=fronts[:, 1], p_dense=fronts[:, 2],
             T_surface=hist.T_material[:, 0], Trad_surface=hist.T[:, 0],
             steps=len(b["t"]) - 1, wall=wall, max_energy_error=err, t_start=hist.t[0], chi=case.chi)
    os.replace(tmp, path)
    meta.update(cells=int(m.size), steps=len(b["t"]) - 1, wall_s=wall, max_energy_error=err)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"  ran     {tag}: {m.size} cells, {meta['steps']} steps, {wall:.0f} s, energy error {err:.1e}", flush=True)
    return path


# --------------------------------------------------------------------------- reading runs
def resolve(test, tag):
    """'paper', a full tag (test1_Marshak_chi1000_r1.5) or a short form r<refine> (with config's chi and bc)."""
    import re
    if tag == "paper":
        return tag
    m = re.fullmatch(r"r([0-9.]+)", tag)
    if m:
        tag = sim_tag(test, float(m.group(1)))
    if not tag.startswith(test + "_"):
        raise ValueError(f"run {tag!r} is not a run of {test}")
    if not (RUNS / f"{tag}.npz").exists():
        raise FileNotFoundError(f"no run {tag} in {RUNS}; make it with run.py sim {test} ...")
    return tag


def sim_fronts(test, tag="paper"):
    """{t_ns: (m_heat, m_shock)} at the test's comparison times, from the paper's run (tag "paper") or a sims.py run.

    Fronts as in the paper (final_results.fronts): heat front where T = 0.3 T_s; shock front where the density
    excess over the initial profile falls through half its peak.
    """
    spec = TESTS[test]
    tag = resolve(test, tag)
    out = {}
    if tag == "paper" and "{t" in (spec["paper_sim"] or ""):      # Test 2: one file per time (sim_test.py relay)
        for tn in spec["times"]:
            d = np.load(RESULTS / spec["paper_sim"].format(t=tn))
            out[tn] = (float(d["m_heat"][-1]), float(d["m_shock"][-1]))
        return out
    path = RESULTS / spec["paper_sim"] if tag == "paper" else RUNS / f"{tag}.npz"
    d = np.load(path, allow_pickle=True)
    st = d["series_t"]
    for tn in spec["times"]:
        j = int(np.argmin(abs(st - tn * 1e-9)))
        if abs(st[j] - tn * 1e-9) < 0.02 * tn * 1e-9:
            out[tn] = (float(d["m_heat"][j]), float(d["m_shock"][j]))
    return out


def list_runs():
    """Tags of the runs made so far (the paper's runs are always available as tag 'paper')."""
    return sorted(p.stem for p in RUNS.glob("*.npz") if not p.name.endswith(".tmp.npz"))
