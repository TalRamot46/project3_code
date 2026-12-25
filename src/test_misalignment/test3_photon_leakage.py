"""Study test3_photon_leakage: Test 3 (Au, omega = +1/2) from t = 0 to 50 ns: does radiation leak past the heat
front into the shocked region, and where does the shocked region's entropy (density) error come from?

Doc: md/misalignment/08_photon_leakage.md.  Figures: test3_photon_leakage_figures.py.

The runs are the final-results protocol (final_results.py: 30 K target, graded log-mass mesh, paper bath; start
cold from t = 0, or relay: chi = 1000 to 0.1 ns, then the physics) continued to 50 ns with self-similar rezoning.
m_s ~ t^0.517 doubles every x3.82 in time, so at 2, 7.64 and 29.2 ns neighbouring cells are merged in pairs (cell
masses x2: the resolution in y = m/m_s stays the same) and cold cells (the initial rho0 x^-omega profile at 30 K)
are appended to 1.15 m_s at the next rezone.  Merging conserves mass, internal energy and radiation energy exactly;
the merged nodes' kinetic energy (<~0.15% of the total) is dropped and logged as dKE_rel_rezone.

Every segment between rezones and checkpoints (CHECKPOINTS) saves its frames and the next segment's start state,
so an interrupted run resumes from its last finished segment when the same command is given again.

    uv run python -m test_misalignment.test3_photon_leakage --start cold --run 2T
    uv run python -m test_misalignment.test3_photon_leakage --start relay --run imc1
    uv run python -m test_misalignment.test3_photon_leakage --start cold --run 2T --refine h2 --t-end 2e-9   # convergence
    uv run python -m test_misalignment.test3_photon_leakage --start cold --run imc1 --keep-ablated 1.5      # late IMC

Runs: results/misalignment/test3_photon_leakage/runs/long_<start>_<physics>[_h2].npz (frames: t, ncell, m, x, rho,
p, u, T_material, T_rad, padded with NaN), .json (command, per-segment cells, steps, wall time, energy error,
rezone dKE) and long_..._state<k>.npz (restart states).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")

from rad_hydro_sim.verification import imc_vs_diffusion as ivd
from test_misalignment import final_results as F

REPO = F.REPO
STUDY = REPO / "results" / "misalignment" / "test3_photon_leakage"
OUT = STUDY / "runs"
TEST = "test3"
A_RAD = 7.5657e-15            # erg cm^-3 K^-4
T_COLD = 30.0
STAGES = (2e-9, 7.64e-9, 2.92e-8, 1e-7)     # the last stage ends at t_end (default 50 ns)     # x 3.82: m_s doubles per stage
TARGETS = (0.1e-9, 0.2e-9, 0.5e-9, 1e-9, 2e-9, 5e-9, 1e-8, 2e-8, 5e-8, 1e-7)


def coarsen(st: dict, m_keep: float = 0.0) -> dict:
    """Merge cell pairs (i0,i0+1), (i0+2,i0+3), ...; an odd last cell is kept.  i0 is the first cell whose inner edge
    lies at m >= m_keep: the cells inside m_keep (the ablated layer, --keep-ablated) keep their resolution."""
    x, u, rho, e, Tr = st["x"], st["u"], st["rho"], st["e_material"], st["T_rad"]
    dm = rho * np.diff(x)
    n = dm.size
    m_in = np.concatenate(([0.0], np.cumsum(dm)[:-1]))   # inner edge of each cell
    i0 = int(np.searchsorted(m_in, m_keep)) if m_keep > 0 else 0
    keep = np.ones(n + 1, bool)
    last = n if (n - i0) % 2 == 0 else n - 1             # never remove the outer boundary node
    keep[i0 + 1:last:2] = False
    xn, un = x[keep], u[keep]
    cid = np.cumsum(keep[:-1]) - 1                      # new cell of each old cell
    m_new = np.bincount(cid, dm)
    V_old = np.diff(x)
    E_int = np.bincount(cid, dm * e)
    E_r = np.bincount(cid, V_old * st["E_rad"])
    V_new = np.diff(xn)
    rho_n = m_new / V_new
    e_n = E_int / m_new
    Er_n = E_r / V_new
    # kinetic energy on the staggered mesh before and after
    def ke(xx, uu, rr):
        mc = rr * np.diff(xx)
        M = np.zeros(xx.size)
        M[:-1] += 0.5 * mc
        M[1:] += 0.5 * mc
        return 0.5 * float(np.sum(M * uu**2))
    k0, k1 = ke(x, u, rho), ke(xn, un, rho_n)
    out = dict(x=xn, u=un, rho=rho_n, e_material=e_n, E_rad=Er_n, T_rad=(np.maximum(Er_n, 0) / A_RAD) ** 0.25)
    out["dKE_rel"] = (k1 - k0) / (float(np.sum(dm * e)) + k0)
    return out


def append_cold(st: dict, case, m_end: float, cap: float) -> dict:
    """Cold cells of mass `cap` (initial rho0 x^-omega profile at rest, 30 K) up to m_end."""
    w, r0 = case.omega, case.rho0
    x_of_m = lambda m: ((1.0 - w) * m / r0) ** (1.0 / (1.0 - w))
    dm = st["rho"] * np.diff(st["x"])
    m0 = float(dm.sum())
    if m_end <= m0:
        return st
    k = int(np.ceil((m_end - m0) / cap))
    mm = m0 + cap * np.arange(1, k + 1)
    xa = st["x"][-1] + (x_of_m(mm) - x_of_m(m0))
    xx = np.concatenate((st["x"], xa))
    rho_a = cap / np.diff(np.concatenate(([st["x"][-1]], xa)))
    e_a = case.f_Kelvin * T_COLD**case.beta_Rosen * rho_a**(-case.mu)
    Tr_a = np.full(k, T_COLD)
    out = dict(st)
    out.update(x=xx, u=np.concatenate((st["u"], np.zeros(k))), rho=np.concatenate((st["rho"], rho_a)),
               e_material=np.concatenate((st["e_material"], e_a)), T_rad=np.concatenate((st["T_rad"], Tr_a)),
               E_rad=np.concatenate((st["E_rad"], A_RAD * Tr_a**4)))
    out["x_max"] = float(x_of_m(m0 + cap * k))
    return out


def state_dict(state) -> dict:
    return dict(t=float(state.t), x=np.array(state.x), u=np.array(state.u), rho=np.array(state.rho),
                e_material=np.array(state.e_material), T_rad=np.array(state.T_rad), E_rad=np.array(state.E_rad))


def frames_of(hist, t0, n=120):
    tt = hist.t
    targets = np.unique(np.concatenate((np.geomspace(max(tt[0], 1e-13) * 1.0001, tt[-1], n),
                                        [x for x in TARGETS if tt[0] < x <= tt[-1] * (1 + 1e-9)])))
    keep = np.unique(np.concatenate(([int(np.argmin(np.abs(tt - x))) for x in targets], [tt.size - 1])))
    return keep


CHECKPOINTS = (3e-12, 1e-11, 3e-11, 1e-10, 3e-10, 7e-10, 1.3e-9, 4e-9, 1.5e-8, 4e-8)   # restart points, no rezone


def load_frames(name):
    """Frames already saved by an interrupted run (for --resume)."""
    p = OUT / f"{name}.npz"
    if not p.exists():
        return []
    with np.load(p) as z:
        d = {q: z[q] for q in z.files}          # read each array once (NpzFile re-reads it on every access)
    out = []
    for k in range(d["t"].size):
        n = int(d["ncell"][k])
        out.append(dict(t=float(d["t"][k]), **{q: d[q][k][:n].copy() for q in ("m", "x", "rho", "p", "u", "T_material", "T_rad")}))
    return out


def run(physics: str, t_end: float = 5e-8, tag: str = "", stages_override=None, start: str = "relay", refine: str = "",
        keep_ablated: float = 0.0, milne: bool = False):
    """Segments end at the rezone stages (STAGES: cells merged, cold cells appended) and at the CHECKPOINTS
    (state saved, nothing changed).  Every segment saves the frames (<name>.npz/.json) and the next segment's
    start state (<name>_state<k>.npz), so an interrupted run resumes from its last finished segment."""
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro

    OUT.mkdir(parents=True, exist_ok=True)
    name = f"long_{start}_{physics}{refine and '_' + refine}{'_keepab' if keep_ablated else ''}{'_milne' if milne else ''}{tag}"
    # --keep-ablated F: cells inside F m_f(t_end) are never merged (IMC: merged optically thick cells of the ablated
    # layer teleport emission energy and the heat front runs ahead; md/misalignment/08_photon_leakage.md, sec. 6)
    m_keep = keep_ablated * F.solver_masses(TEST, t_end)[0] if keep_ablated else 0.0
    if start == "relay":
        F.ensure_relay_state(TEST)
    case, cfg = F.case_and_config(TEST, f"{start}_{physics}" + (f"_{refine}" if refine else ""), t_end=t_end)
    cfg["store_every"] = 500
    if milne:                                 # transport runs of the paper: B_bath x 1.066
        cfg["bath_extrapolation"] = F.MILNE
    t0 = case.t_sec_start
    rezone = sorted(set(s for s in (stages_override or STAGES) if t0 < s < t_end * (1 - 1e-9)))
    checks = [] if stages_override else [c for c in CHECKPOINTS if t0 * 1.5 < c < t_end * (1 - 1e-9)]
    bounds = sorted(set(rezone + checks + [t_end]))
    cap0 = F.SPECS[TEST].h_shock / (2.0 if refine == "h2" else 1.0)
    log_path = OUT / f"{name}.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else dict(test=TEST, run=name, segments=[])
    log["command"] = (f"uv run python -m test_misalignment.test3_photon_leakage --start {start} --run {physics}"
                      + (f" --refine {refine}" if refine else "") + f" --t-end {t_end:g}"
                      + (f" --keep-ablated {keep_ablated:g}" if keep_ablated else "") + (" --milne" if milne else ""))
    log["m_keep"] = m_keep
    log.setdefault("segments", [])
    frames = load_frames(name)
    # resume: the last segment whose start state exists and whose frames reach that state's time
    k0, t_start = 0, t0
    for k in range(len(bounds) - 1, 0, -1):
        sp = OUT / f"{name}_state{k}.npz"
        if sp.exists() and frames and frames[-1]["t"] >= float(np.load(sp)["t"]) * (1 - 1e-9):
            k0, t_start = k, float(np.load(sp)["t"])
            break
    if k0 == 0:
        frames, log["segments"] = [], []
    else:
        frames = [f for f in frames if f["t"] <= t_start * (1 + 1e-12)]
        log["segments"] = [x for x in log["segments"] if x["t1"] <= t_start * (1 + 1e-9)]
        print(f"[{name}] resuming at segment {k0} from {t_start * 1e9:.4g} ns ({len(frames)} frames kept)", flush=True)
    st_prev = None
    for k in range(k0, len(bounds)):
        t_seg = bounds[k]
        lower = t_start
        cap = cap0 * 2.0 ** sum(1 for r in rezone if r <= lower * (1 + 1e-9))
        dke = 0.0
        if k > 0:
            path = OUT / f"{name}_state{k}.npz"
            if st_prev is not None:          # fresh state from the previous segment (else: resuming from file)
                st = dict(st_prev)
                is_rezone = any(abs(lower / r - 1) < 1e-6 for r in rezone)
                if is_rezone:
                    st = coarsen(st, m_keep)
                    _, ms_end = F.solver_masses(TEST, min(t_end, min([r for r in rezone if r > lower * 1.000001] + [t_end])))
                    st = append_cold(st, case, 1.15 * ms_end, cap)
                    dke = st["dKE_rel"]
                st["T_material"] = ((st["e_material"] / case.f_Kelvin) * st["rho"]**case.mu) ** (1 / case.beta_Rosen)
                np.savez(path, t=t_start, x_max=st.get("x_max", case.x_max),
                         **{q: st[q] for q in ("x", "u", "rho", "e_material", "T_material", "T_rad", "E_rad")})
            sv = np.load(path)
            case = replace(case, initial_condition="from_state", t_sec_start=t_start, t_sec_end=t_seg,
                           x_max=float(sv["x_max"]) if "x_max" in sv else case.x_max)
            cfg = dict(cfg, initial_state_path=str(path))
        else:
            case = replace(case, t_sec_end=t_seg)
        wall = time.time()
        print(f"[{name}] segment {k}/{len(bounds) - 1}: {t_start * 1e9:.4g} -> {t_seg * 1e9:.4g} ns", flush=True)
        _, state, meta, hist = simulate_rad_hydro(case, SimulationConfig(**cfg))
        wall = time.time() - wall
        b = meta["energy_budget"]
        err = float(np.max(np.abs(b["relative_error"])))
        for j in frames_of(hist, t_start, n=60):
            if frames and hist.t[j] <= frames[-1]["t"]:
                continue
            frames.append(dict(t=float(hist.t[j]), m=hist.m[j].astype(np.float64), x=hist.x[j], rho=hist.rho[j],
                               p=hist.p[j], u=hist.u[j], T_material=hist.T_material[j], T_rad=hist.T[j]))
        log["segments"].append(dict(t0=t_start, t1=t_seg, cells=int(state.rho.size), steps=len(b["t"]) - 1,
                                    wall_s=wall, max_energy_error=err, dKE_rel_rezone=dke))
        print(f"[{name}] segment {k} done: {state.rho.size} cells, {len(b['t']) - 1} steps, wall {wall:.0f} s, "
              f"energy error {err:.1e}, rezone dKE {dke:.1e}", flush=True)
        st_prev = state_dict(state)
        t_start = float(state.t)
        save(name, frames, log)
        if k + 1 < len(bounds):          # the next segment's start state, written now: resumable from here
            pass
    return OUT / f"{name}.npz"


def save(name, frames, log):
    n = max(f["m"].size for f in frames)
    pad = lambda a: np.concatenate((a, np.full(n - a.size, np.nan)))
    arr = {q: np.stack([pad(np.asarray(f[q], dtype=np.float64)) for f in frames]).astype(np.float32 if q != "m" else np.float64)
           for q in ("m", "x", "rho", "p", "u", "T_material", "T_rad")}
    tmp = OUT / f"{name}.tmp.npz"
    np.savez(tmp, t=np.array([f["t"] for f in frames]), ncell=np.array([f["m"].size for f in frames]), **arr)
    os.replace(tmp, OUT / f"{name}.npz")
    (OUT / f"{name}.json").write_text(json.dumps(log, indent=1))


def main(argv=None):
    import logging
    logging.disable(logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--t-end", type=float, default=5e-8)
    ap.add_argument("--start", default="relay", choices=("relay", "cold"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--stages", type=float, nargs="+")
    ap.add_argument("--refine", default="", choices=("", "h2"), help="h2: every cell mass halved (convergence)")
    ap.add_argument("--keep-ablated", type=float, default=0.0, metavar="F",
                    help="never merge the cells inside F m_f(t_end) (late IMC; 1.5 recommended)")
    ap.add_argument("--milne", action="store_true", help="B_bath x 0.7104/(2/3) (transport runs of the paper)")
    a = ap.parse_args(argv)
    run(a.run, a.t_end, a.tag, a.stages, a.start, a.refine, a.keep_ablated, a.milne)


if __name__ == "__main__":
    main()
