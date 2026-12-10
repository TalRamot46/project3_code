"""Rad-hydro runs with a binary EOS (r = r1 above T_switch, r2 below), 1T limit (chi = 1000), Dirichlet T_s.
    python binary_sim.py test1|test4 r2 t_end_ns [--Tsw_eV 10]  -> results/continuation/binary/sim/<test>_r<r2>_<t>ns.npz"""
import sys, os, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory_extensions"))
os.environ.setdefault("TQDM_DISABLE", "1")
import _paths  # noqa
from dataclasses import replace
import numpy as np
from au_kwargs import KELVIN_PER_HEV
OUT = _paths.REPO / "results/continuation/binary/sim"; OUT.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("test"); ap.add_argument("r2", type=float); ap.add_argument("t_end_ns", type=float)
    ap.add_argument("--Tsw_eV", type=float, default=10.0); ap.add_argument("--chunk_ns", type=float, default=0.5)
    a = ap.parse_args()
    import logging; logging.disable(logging.INFO)
    from test_misalignment import final_results as fr
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd
    Tsw = a.Tsw_eV / 100.0 * KELVIN_PER_HEV
    tag = f"{a.test}_r{a.r2:g}" + ("" if a.Tsw_eV == 10.0 else f"_Tsw{a.Tsw_eV:g}")
    edges = np.arange(0, a.t_end_ns + 1e-9, a.chunk_ns)
    for k in range(1, len(edges)):
        seg = OUT / f"{tag}_{edges[k]:.3f}ns.npz"
        if seg.exists(): continue
        case, cfg = fr.case_and_config(a.test, "cold_chi1000", t_end=a.t_end_ns * 1e-9)
        case = replace(case, bc_type="Dirichlet", t_sec_end=edges[k] * 1e-9, r_cold=a.r2, T_switch_Kelvin=Tsw)
        if k > 1:
            cfg.update(initial_state_path=str(OUT / f"{tag}_{edges[k-1]:.3f}ns.state.npz"))
            case = replace(case, initial_condition="from_state", t_sec_start=edges[k - 1] * 1e-9)
        cfg.update(save_state_at=edges[k] * 1e-9 * (1 - 1e-6), save_state_path=str(OUT / f"{tag}_{edges[k]:.3f}ns.state.npz"))
        w = time.time(); _, _, meta, hist = simulate_rad_hydro(case, SimulationConfig(**cfg)); w = time.time() - w
        j = hist.t.size - 1; m = hist.m[0]
        np.savez(seg, t=hist.t[j], m=m, rho=hist.rho[j], p=hist.p[j], u=hist.u[j], T_material=hist.T_material[j],
                 T_rad=hist.T[j], series_t=hist.t, rho_series=None, wall=w, r1=case.r, r2=a.r2, Tsw=Tsw,
                 m_series=hist.m, rho_all=hist.rho, T_all=hist.T_material, p_all=hist.p)
        print(f"  {seg.name}: cells={m.size} wall={w:.0f}s", flush=True)
