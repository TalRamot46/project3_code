"""Rad-hydro runs of the exact 2T self-similar benchmark: Test 1 (Au, tau = 0, uniform rho0 = 19.32), Dirichlet T_r
at the surface, chi = 1, and the synthetic Planck law kP = rho^(89/50) / (gP T^1.5) with gP set by the similarity
coupling constant L.   python twoT_sim.py L t_end_ns [--h2]  -> results/continuation/paper2/sim/L<L>_<t>ns.npz"""
import sys, os, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory_extensions"))
os.environ.setdefault("TQDM_DISABLE", "1")
import _paths  # noqa
from dataclasses import replace
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
OUT = _paths.REPO / "results/continuation/paper2/sim"; OUT.mkdir(parents=True, exist_ok=True)
C_LIGHT, A_RAD = 2.99792458e10, 7.5657e-15


def gP_of_L(h, L, lamP, alphaP=1.5, t=1e-9):
    vs = h.A ** h.a1 * h.B ** h.b1 * t ** h.c1
    ps = h.A ** h.a3 * h.B ** h.b3 * t ** h.c3
    Ts = h.Tb * t ** h.tau
    return C_LIGHT * A_RAD * Ts ** (4 - alphaP) * t / (L * vs ** (1 + lamP) * ps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("L", type=float); ap.add_argument("t_end_ns", type=float)
    ap.add_argument("--h2", action="store_true"); ap.add_argument("--chunk_ns", type=float, default=0.5)
    a = ap.parse_args()
    import logging; logging.disable(logging.INFO)
    from test_misalignment import final_results as fr
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd
    h = heat_solve(au_heat_kwargs(0.0), 0.0)
    lamP = (1 + h.tau * (4 - 1.5 - h.beta)) / h.c1 - h.mu
    gP = gP_of_L(h, a.L, lamP)
    print(f"L={a.L:g} lamP={lamP:.6f} gP={gP:.4e} (check t-independence: {gP_of_L(h, a.L, lamP, t=1e-8) / gP:.8f})", flush=True)
    tag = f"L{a.L:g}" + ("_h2" if a.h2 else "")
    edges = np.arange(0, a.t_end_ns + 1e-9, a.chunk_ns)
    for k in range(1, len(edges)):
        seg = OUT / f"{tag}_{edges[k]:.3f}ns.npz"
        if seg.exists(): continue
        case, cfg = fr.case_and_config("test1", "cold_chi1" + ("_h2" if a.h2 else ""), t_end=a.t_end_ns * 1e-9)
        case = replace(case, bc_type="Dirichlet", t_sec_end=edges[k] * 1e-9, chi=1.0,
                       planck_g_Kelvin=gP, planck_alpha=1.5, planck_lambda=lamP)
        if k > 1:
            cfg.update(initial_state_path=str(OUT / f"{tag}_{edges[k-1]:.3f}ns.state.npz"))
            case = replace(case, initial_condition="from_state", t_sec_start=edges[k - 1] * 1e-9)
        cfg.update(save_state_at=edges[k] * 1e-9 * (1 - 1e-6), save_state_path=str(OUT / f"{tag}_{edges[k]:.3f}ns.state.npz"))
        w = time.time(); _, _, meta, hist = simulate_rad_hydro(case, SimulationConfig(**cfg)); w = time.time() - w
        m = hist.m[0]; rho_init = ivd._initial_density(m, case)
        fr_ = np.array([fr.fronts(m, hist.T_material[j], hist.rho[j], hist.p[j], rho_init) for j in range(hist.t.size)])
        j = hist.t.size - 1
        np.savez(seg, t=hist.t[j], m=m, x=hist.x[j] if hasattr(hist, "x") else m, rho=hist.rho[j], p=hist.p[j], u=hist.u[j],
                 T_material=hist.T_material[j], T_rad=hist.T[j], series_t=hist.t, m_heat=fr_[:, 0], m_shock=fr_[:, 1],
                 p_dense=fr_[:, 2], T_surface=hist.T_material[:, 0], Trad_surface=hist.T[:, 0], wall=w, gP=gP, L=a.L, lamP=lamP)
        print(f"  {seg.name}: cells={m.size} wall={w:.0f}s m_heat={fr_[j,0]:.4e} m_shock={fr_[j,1]:.4e}", flush=True)
