"""Rad-hydro run at a point of the Au critical line (generalises theory_extensions/sim_garnier.py).

Dirichlet T(0,t) = T0 (t/ns)^tau (T0 = 1 HeV), rho = rho0 x^-omega, chi (1000 = 1T/LTE limit),
no radiation pressure ("matched" coupling as in the solvers), 30 K cold start at t = 0 (the problem
is globally self-similar on the line, so no seeding is needed). Chunked relay through saved states,
so the same command works in short shells and natively.

    python sim_line.py G3 <rho0> [--t_end 0.25] [--chi 1000] [--N 1000] [--chunk_ns 0.05] [--budget_s 300]

N sets the mesh: N_shock = N cells to 1.25 m_s, N_surface = N/4 cells across 1.2 m_f (log-mass start).
Output: results/validation_suite/garnier_line/sim/<tag>_<t>ns.npz (+ _series.npz, .state.npz)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")
import line_models as LM  # noqa: E402

SIM = LM.OUT / "sim"


def tag_of(pname, rho0, chi, N, t_end):
    return f"{pname}_rho{rho0:.5g}_N{N}" + ("" if chi == 1000 else f"_chi{chi:g}") + f"_T{t_end:g}"


def build(P, rho0, t0, t1, m_f1, m_s1, chi, N, state_in=None, state_out=None, store_every=200):
    from dataclasses import replace
    from rad_hydro_sim.problems import presets_config as PC
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd
    base = PC.PRESET_TEST_CASES[PC.PRESET_PAPER_TEST1]
    w = P["omega"]
    m_dom = 1.25 * m_s1
    x_max = ((1 - w) * m_dom / rho0) ** (1 / (1 - w))
    case = replace(base, tau=P["tau"], rho0=rho0, omega=w, chi=chi, bc_type="Dirichlet",
                   T_initial_Kelvin=30.0, x_max=x_max, t_sec_end=t1, bath_table=None)
    n_surface, n_shock = max(N // 4, 50), N
    h_surf = 1.2 * m_f1 / n_surface
    h_shock = m_dom / n_shock
    segs = ((1.03, h_surf, 1.2 * m_f1), (1.003, max(h_shock, h_surf), float("inf")))
    cfg = dict(store_every=store_every, show_plot=False, energy_diagnostics=True, dt_ramp_max=2e-12,
               bath_drive="paper", **ivd.HYDRO_MATCHED, mesh="log_mass", log_mass_first=2.5e-5 * m_f1,
               log_mass_segments=segs, dt_first_frac=2.5e-16 if w < 0.3 else 1e-17)
    if state_in:
        cfg.update(initial_state_path=str(state_in))
        case = replace(case, initial_condition="from_state", t_sec_start=t0)
    if state_out:
        cfg.update(save_state_at=t1 * (1 - 1e-6), save_state_path=str(state_out))
    return case, cfg


def run(pname, rho0, t_end=0.25, chi=1000.0, N=1000, chunk_ns=0.05, budget_s=300.0, log=print):
    """returns dict(done=bool, tag, files); resumes from the last saved chunk"""
    import logging
    logging.disable(logging.INFO)
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd

    P = LM.point(pname)
    sm = LM.SM(pname, rho0)
    t1s = t_end * LM.NS
    m_f1, m_s1 = sm.m_f(t1s), sm.m_s(t1s)
    SIM.mkdir(parents=True, exist_ok=True)
    tag = tag_of(pname, rho0, chi, N, t_end)
    edges = np.round(np.arange(0.0, t_end + 1e-12, chunk_ns), 10)
    t_wall = time.time()
    for k in range(1, len(edges)):
        seg = SIM / f"{tag}_{edges[k]:.4f}ns.npz"
        if seg.exists():
            continue
        if time.time() - t_wall > budget_s:
            log(f"budget reached before {edges[k]:.4f} ns; rerun to continue")
            return dict(done=False, tag=tag)
        st_in = SIM / f"{tag}_{edges[k-1]:.4f}ns.state.npz" if k > 1 else None
        st_out = SIM / f"{tag}_{edges[k]:.4f}ns.state.npz"
        case, cfg = build(P, rho0, edges[k - 1] * LM.NS, edges[k] * LM.NS, m_f1, m_s1, chi, N, st_in, st_out)
        w0 = time.time()
        _, _, meta, hist = simulate_rad_hydro(case, SimulationConfig(**cfg))
        wall = time.time() - w0
        rho_init = lambda m: _rho_init(m, rho0, P["omega"])
        nt = hist.t.size
        ser = {k_: np.full(nt, np.nan) for k_ in ("m_heat", "m_shock", "p_heat", "m_rhomax", "p_rhomax")}
        for q in range(nt):
            mq = hist.m[q]
            mh, ms, pf = ivd.fronts_of_profile(mq, hist.T_material[q], hist.rho[q], hist.p[q], rho_init(mq))
            ms = shock_front(mq, hist.rho[q], rho_init(mq))
            ser["m_heat"][q], ser["m_shock"][q], ser["p_heat"][q] = mh, ms, pf
            mc = mq - 0.5 * np.diff(mq, prepend=0.0)
            kq = int(np.argmax(hist.rho[q] / rho_init(mq)))
            ser["m_rhomax"][q], ser["p_rhomax"][q] = mc[kq], hist.p[q][kq]
        np.savez(seg.with_name(seg.stem + "_series.npz"), t=hist.t, **ser)
        j = nt - 1
        np.savez(seg, t=hist.t[j], m=hist.m[j], x=hist.x[j], rho=hist.rho[j], p=hist.p[j], u=hist.u[j],
                 T_material=hist.T_material[j], T_rad=hist.T[j], rho_init=rho_init(hist.m[j]),
                 m_heat=ser["m_heat"][j], m_shock=ser["m_shock"][j], p_heat=ser["p_heat"][j], wall=wall,
                 cells=hist.m[j].size)
        log(f"  {seg.name}: cells={hist.m[j].size} wall={wall:.0f}s m_heat={ser['m_heat'][j]:.4e} "
            f"m_shock={ser['m_shock'][j]:.4e}")
    return dict(done=True, tag=tag)


def shock_front(m_nodes, rho, rho_init):
    """shock mass from the cold side: the outermost cell with rho/rho_init - 1 > 1, then the
    half-level of the post-shock plateau (median of the 10 cells behind it), linear between centres.
    Unlike imc_vs_diffusion.fronts_of_profile (half of the global peak) this does not lock onto the
    density spike at the ablation front when that spike exceeds twice the post-shock compression."""
    mc = m_nodes - 0.5 * np.diff(m_nodes, prepend=0.0)
    ex = rho / rho_init - 1.0
    hot = np.flatnonzero(ex > 1.0)
    if not hot.size:
        return np.nan
    k = int(hot[-1])
    if k + 1 >= ex.size:
        return float(mc[k])
    half = 0.5 * float(np.median(ex[max(k - 10, 0):k + 1]))
    j = k
    while j + 1 < ex.size and ex[j + 1] >= half:
        j += 1
    if j + 1 >= ex.size:
        return float(mc[j])
    return float(np.interp(half, [ex[j + 1], ex[j]], [mc[j + 1], mc[j]]))


def _rho_init(m_nodes, rho0, w):
    """initial density of the cells whose right nodes are m_nodes (rho0 x^-w, exact cell average)"""
    m = np.concatenate([[0.0], np.asarray(m_nodes)])
    x = ((1 - w) * m / rho0) ** (1 / (1 - w))
    return np.diff(m) / np.diff(x)


def load(tag):
    """final profile + concatenated series of a finished run"""
    import glob
    fs = sorted(f for f in glob.glob(str(SIM / f"{tag}_*ns.npz")) if not f.endswith(("state.npz", "series.npz")))
    ss = [f[:-4] + "_series.npz" for f in fs]
    series = {k: np.concatenate([np.load(s)[k] for s in ss]) for k in np.load(ss[0]).files}
    return dict(np.load(fs[-1])), series


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("point")
    ap.add_argument("rho0", type=float)
    ap.add_argument("--t_end", type=float, default=0.25)
    ap.add_argument("--chi", type=float, default=1000.0)
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--chunk_ns", type=float, default=0.05)
    ap.add_argument("--budget_s", type=float, default=300.0)
    a = ap.parse_args()
    print(run(a.point, a.rho0, a.t_end, a.chi, a.N, a.chunk_ns, a.budget_s))
