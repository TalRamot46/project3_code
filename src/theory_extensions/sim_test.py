"""Short 1T-limit rad-hydro runs of the paper tests for POC-2: final_results' cold_chi1000 setup, but with a Dirichlet
surface temperature (no Marshak/Milne gap) so the heat side sees exactly the solver's T_s.  Chunked relay runs.
    python sim_test.py test4 2.0 [--chunk_ns 0.5]   -> results/theory_extensions/poc2/sim/<test>_<t>ns.npz"""
import _paths, sys, argparse, time, os  # noqa
os.environ.setdefault("TQDM_DISABLE", "1")
from dataclasses import replace
import numpy as np
from adiabatic_marker import markers, Q_CUTS, flux_markers, F_CUTS
OUT = _paths.RESULTS / "poc2" / "sim"; OUT.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("test"); ap.add_argument("t_end_ns", type=float)
    ap.add_argument("--chunk_ns", type=float, default=0.5); ap.add_argument("--budget_s", type=float, default=140)
    ap.add_argument("--bc", default="Dirichlet"); ap.add_argument("--chi", type=float, default=1000.0); ap.add_argument("--h2", action="store_true"); ap.add_argument("--store_every", type=int, default=0); ap.add_argument("--start", default="cold")
    a = ap.parse_args()
    import logging; logging.disable(logging.INFO)
    from test_misalignment import final_results as fr
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd
    tag = f"{a.test}_{a.bc}" + ("" if a.chi == 1000 else f"_chi{a.chi:g}") + ("_h2" if a.h2 else "") + ("" if a.start == "cold" else f"_{a.start}")
    edges = np.arange(0, a.t_end_ns + 1e-9, a.chunk_ns); tw = time.time()
    if a.start == "seeded":       # the seeded run starts at the test's t_seed (S-M profile); first chunk from there
        t_seed_ns = fr.SPECS[a.test].t_seed * 1e9
        edges = np.concatenate(([t_seed_ns], edges[edges > t_seed_ns + 1e-9]))
    for k in range(1, len(edges)):
        seg = OUT / f"{tag}_{edges[k]:.3f}ns.npz"
        if seg.exists(): continue
        if time.time() - tw > a.budget_s: print("budget reached; rerun to continue", flush=True); break
        case, cfg = fr.case_and_config(a.test, f"{a.start}_chi1000" + ("_h2" if a.h2 else ""), t_end=a.t_end_ns * 1e-9)
        case = replace(case, bc_type=a.bc, t_sec_end=edges[k] * 1e-9, chi=a.chi)
        if a.store_every: cfg.update(store_every=a.store_every)
        if k > 1 or a.start == "seeded":
            if k == 1:      # seeded: keep the analytic start of case_and_config
                pass
            else:
                cfg.update(initial_state_path=str(OUT / f"{tag}_{edges[k-1]:.3f}ns.state.npz"))
                case = replace(case, initial_condition="from_state", t_sec_start=edges[k - 1] * 1e-9)
        cfg.update(save_state_at=edges[k] * 1e-9 * (1 - 1e-6), save_state_path=str(OUT / f"{tag}_{edges[k]:.3f}ns.state.npz"))
        w = time.time(); _, _, meta, hist = simulate_rad_hydro(case, SimulationConfig(**cfg)); w = time.time() - w
        m = hist.m[0]; rho_init = ivd._initial_density(m, case)
        fr_ = np.array([fr.fronts(m, hist.T_material[j], hist.rho[j], hist.p[j], rho_init) for j in range(hist.t.size)])
        # density peak just beyond the heat front (start of the adiabatic target) and its pressure, per frame
        mrho = np.full(hist.t.size, np.nan); prho = np.full(hist.t.size, np.nan); mk = np.full((hist.t.size, len(Q_CUTS), 2), np.nan); fk = np.full((hist.t.size, len(F_CUTS), 2), np.nan)
        for q in range(hist.t.size):
            if np.isfinite(fr_[q, 0]):
                mcq = hist.m[q] - 0.5 * np.diff(hist.m[q], prepend=0.0)
                jq = int(np.searchsorted(mcq, fr_[q, 0])); seg_ = hist.rho[q][jq:jq + 40]
                kq = jq + int(np.argmax(seg_)); mrho[q] = mcq[kq]; prho[q] = hist.p[q][kq]
                mk[q] = markers(hist.t[q], hist.m[q], hist.T_material[q], hist.T[q], hist.rho[q], hist.p[q], case, fr_[q, 0])
                fk[q] = flux_markers(hist.m[q], hist.T_material[q], hist.T[q], hist.rho[q], hist.p[q], case, fr_[q, 0])
        j = hist.t.size - 1
        np.savez(seg, t=hist.t[j], m=m, rho=hist.rho[j], p=hist.p[j], u=hist.u[j], T_material=hist.T_material[j], T_rad=hist.T[j],
                 series_t=hist.t, m_heat=fr_[:, 0], m_shock=fr_[:, 1], p_dense=fr_[:, 2], T_surface=hist.T_material[:, 0], wall=w, m_rhomax=mrho, p_rhomax=prho, marker=mk, q_cuts=np.array(Q_CUTS), fmarker=fk, f_cuts=np.array(F_CUTS))
        print(f"  {seg.name}: cells={m.size} steps={len(meta['energy_budget']['t'])-1} wall={w:.0f}s m_heat={fr_[j,0]:.4e} m_shock={fr_[j,1]:.4e} p={fr_[j,2]:.4e}", flush=True)
