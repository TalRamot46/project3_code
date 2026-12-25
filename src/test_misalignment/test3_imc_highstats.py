"""Study test3_photon_leakage: the last 10 ns of the late Test 3 IMC run (40 -> 50 ns) with many more packets.

Doc: md/misalignment/08_photon_leakage.md, sec. 6.  Why: in long_cold_imc1_keepab (2000 emission + 2000 bath packets
per step, census 20000, 1280 cells) the Monte Carlo noise at the heat front drives sound waves of ~7% rms into the
shocked region, and its 50 ns frame sits in a trough (P/P_sol = 0.84 behind the front).  S_8 on the same cells gives
0.99 +- 0.01, so the trough is noise, not transport physics and not the mesh.

Each seed starts from the saved 40 ns state of that run (long_cold_imc1_keepab_state13.npz) and is run in 1 ns chunks.
A chunk is skipped when its file exists, so an interrupted run resumes when the same command is given again.  A chunk
starts with a new random stream (seed*100 + chunk) and an isotropic census drawn from the saved E_rad, as at every
checkpoint of test3_photon_leakage.py.  Sound from the front crosses 10-200 mg/cm^2 in ~2.5 ns and reaches ~720 mg/cm^2
in 10 ns: beyond that mass the 50 ns frame still carries waves made before 40 ns.

    uv run python -m test_misalignment.test3_imc_highstats --seed 21            # ~5.5 h on one cloud core
    uv run python -m test_misalignment.test3_imc_highstats --seed 21 --merge    # chunks -> one file
    uv run python -m test_misalignment.test3_imc_highstats --mean 21 22         # the average of the seeds
    uv run python -m test_misalignment.test3_imc_highstats --seed 51 --low-noise   # ~2 h; also --merge and --mean 51 52

Result (23 Dec 2026), p/p_sol averaged over 10-200 mg/cm^2 at 50 ns: original run 0.840, seed 21 0.997, seed 22 1.020.

Runs: results/misalignment/test3_photon_leakage/runs/long_cold_imc_keepab_hi_s<seed>.npz (frames as in
test3_photon_leakage.py) and .json; the chunks are in runs/hi_s<seed>/.  The average of the seeds, frame by frame, is
long_cold_imc1_keepab_hi.npz: final_tests_figures.run_frame and paper_profiles.positions take it for Test 3.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")

from test_misalignment import final_results as F
from test_misalignment import test3_photon_leakage as S

START = S.OUT / "long_cold_imc1_keepab_state13.npz"      # t = 40 ns
PACKETS = dict(imc_n_emission=40000, imc_n_bath=40000, imc_max_census=100000)     # 20 x, 20 x, 5 x the original run
# --low-noise: implicit capture + per-cell comb.  Every census packet of the runs above carries the same energy (4.8e5
# erg/cm^2 at 50 ns); one of them absorbed at the foot of the front launches a pressure pulse (the peak of seed 22 at
# 50 ns).  With these options the kicks at the front are ~10-20 x smaller at the same cost per step.
LOW_NOISE = dict(imc_n_emission=20000, imc_n_bath=20000, imc_max_census=50000, imc_absorption="implicit",
                 imc_census_comb="cells")
TAG = "hi"                                               # "ic" with --low-noise; "milne_ic" with --low-noise --milne
MILNE = False                                            # --milne: start state and bath of the runs with B_bath x 1.066
EDGES_NS = tuple(range(40, 51))
FIELDS = ("m", "x", "rho", "p", "u", "T_material", "T_rad")


def chunk(seed: int, k: int, state, out):
    """EDGES_NS[k-1] -> EDGES_NS[k] from `state`; writes out.npz (frames), out_state.npz and out.json."""
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    case, cfg = F.case_and_config("test3", f"cold_imc{seed * 100 + k}", t_end=5e-8)
    sv = np.load(state)
    t0, t1 = float(sv["t"]), EDGES_NS[k] * 1e-9
    case = replace(case, initial_condition="from_state", t_sec_start=t0, t_sec_end=t1, x_max=float(sv["x_max"]))
    cfg = dict(cfg, store_every=500, initial_state_path=str(state), **PACKETS)
    if MILNE:
        cfg["bath_extrapolation"] = F.MILNE
    wall = time.time()
    _, st, meta, h = simulate_rad_hydro(case, SimulationConfig(**cfg))
    wall = time.time() - wall
    b = meta["energy_budget"]
    keep = S.frames_of(h, t0, n=20)
    src = dict(m=h.m, x=h.x, rho=h.rho, p=h.p, u=h.u, T_material=h.T_material, T_rad=h.T)
    arr = {q: np.stack([src[q][j] for j in keep]).astype(np.float64 if q == "m" else np.float32) for q in FIELDS}
    np.savez(f"{out}.npz", t=np.array([float(h.t[j]) for j in keep]), ncell=np.full(len(keep), arr["rho"].shape[1]), **arr)
    sd = S.state_dict(st)
    T = ((sd["e_material"] / case.f_Kelvin) * sd["rho"]**case.mu) ** (1 / case.beta_Rosen)
    np.savez(f"{out}_state.npz", x_max=float(sv["x_max"]), T_material=T, **sd)
    info = dict(seed=seed * 100 + k, t0=t0, t1=float(st.t), steps=len(b["t"]) - 1, wall_s=wall,
                max_energy_error=float(np.max(np.abs(b["relative_error"]))), **PACKETS)
    with open(f"{out}.json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info), flush=True)


def run(seed: int):
    d = S.OUT / f"{TAG}_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    state = START
    for k in range(1, len(EDGES_NS)):
        out = d / f"c{k}"
        if not (d / f"c{k}.json").exists():
            chunk(seed, k, state, out)
        state = d / f"c{k}_state.npz"
    merge(seed)


def merge(seed: int):
    """The chunks of one seed -> long_cold_imc_keepab_hi_s<seed>.npz/.json."""
    d = S.OUT / f"{TAG}_s{seed}"
    parts, segs, last = [], [], 0.0
    for k in range(1, len(EDGES_NS)):
        with np.load(d / f"c{k}.npz") as z:
            c = {q: z[q] for q in z.files}
        ok = c["t"] > last * (1 + 1e-12)
        parts.append({q: v[ok] for q, v in c.items()})
        last = float(c["t"][-1])
        segs.append(json.loads((d / f"c{k}.json").read_text()))
    name = f"long_cold_imc_keepab_{TAG}_s{seed}"
    np.savez(S.OUT / f"{name}.npz", **{q: np.concatenate([c[q] for c in parts]) for q in parts[0]})
    log = dict(test="test3", run=name, start_state=START.name, packets=PACKETS, segments=segs,
               command=f"uv run python -m test_misalignment.test3_imc_highstats --seed {seed}" + (" --low-noise" if TAG.endswith("ic") else "") + (" --milne" if MILNE else ""))
    (S.OUT / f"{name}.json").write_text(json.dumps(log, indent=1))
    print(f"wrote {name}.npz: {sum(c['t'].size for c in parts)} frames to {last * 1e9:.4g} ns")


def mean(seeds):
    """The seeds averaged at equal mass, frame by frame -> long_cold_imc1_keepab_hi.npz/.json."""
    d = []
    for s in seeds:
        with np.load(S.OUT / f"long_cold_imc_keepab_{TAG}_s{s}.npz") as z:
            d.append({q: z[q] for q in z.files})
    n = min(c["t"].size for c in d)
    dt = max(float(np.max(np.abs(c["t"][:n] / d[0]["t"][:n] - 1))) for c in d)
    dm = max(float(np.max(np.abs(c["m"][:n] / d[0]["m"][:n] - 1))) for c in d)
    if dt > 1e-3 or dm > 1e-6 or abs(d[0]["t"][n - 1] / (EDGES_NS[-1] * 1e-9) - 1) > 1e-9:
        raise ValueError(f"frames do not match: dt/t {dt:.1e}, dm/m {dm:.1e}")
    out = {q: np.mean([c[q][:n] for c in d], axis=0).astype(d[0][q].dtype) for q in ("t", *FIELDS)}
    name = f"long_cold_imc1_keepab_{TAG}"
    np.savez(S.OUT / f"{name}.npz", ncell=d[0]["ncell"][:n], **out)
    (S.OUT / f"{name}.json").write_text(json.dumps(dict(
        test="test3", run=name, mean_of=[f"long_cold_imc_keepab_{TAG}_s{s}" for s in seeds], packets=PACKETS,
        max_dt_rel=dt, max_dm_rel=dm,
        command="uv run python -m test_misalignment.test3_imc_highstats --mean " + " ".join(map(str, seeds))
        + (" --low-noise" if TAG.endswith("ic") else "") + (" --milne" if MILNE else "")), indent=1))
    print(f"wrote {name}.npz: {n} frames, dt/t <= {dt:.1e}, dm/m <= {dm:.1e}")


def main(argv=None):
    import logging
    logging.disable(logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--mean", type=int, nargs="+", metavar="SEED", help="average the merged files of these seeds")
    ap.add_argument("--merge", action="store_true", help="only merge the finished chunks")
    ap.add_argument("--low-noise", action="store_true", help="implicit capture and per-cell comb (files ..._ic...)")
    ap.add_argument("--milne", action="store_true", help="the runs with B_bath x 0.7104/(2/3) (files ..._milne_...)")
    a = ap.parse_args(argv)
    global PACKETS, TAG, MILNE, START
    if a.low_noise:
        PACKETS, TAG = LOW_NOISE, "ic"
    if a.milne:
        MILNE, TAG, START = True, "milne_" + TAG, S.OUT / "long_cold_imc1_keepab_milne_state13.npz"
    if a.mean:
        return mean(a.mean)
    if a.seed is None:
        ap.error("--seed or --mean is needed")
    merge(a.seed) if a.merge else run(a.seed)


if __name__ == "__main__":
    main()
