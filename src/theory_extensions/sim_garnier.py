"""Rad-hydro check of POC-1 at the Garnier critical point (Au, omega = 0, T_s = 1 HeV (t/ns)^{10/23}).

Settings (review items): Dirichlet surface temperature T(0,t) = T0 (t/ns)^{10/23} (no Marshak/Milne gap),
chi = 1000 (the 1T/LTE limit), rad_coupling "matched" (no radiation pressure, as in the solver),
30 K cold start at t = 0 (the problem is globally self-similar, so no seeding is needed).
Runs are chunked (relay through saved states) because each shell call is limited to ~3 min.

    python sim_garnier.py <rho0> <t_end_ns> [--chunk_ns 0.25] [--N_surface 300]
Output: results/theory_extensions/poc1/sim/rho<rho0>_<segment>.npz (+ .json, state files)
"""
import _paths, sys, json, time, argparse, os  # noqa
os.environ.setdefault("TQDM_DISABLE", "1")
from dataclasses import replace
from fractions import Fraction
import numpy as np
from adiabatic_marker import markers, Q_CUTS

OUT = _paths.RESULTS / "poc1" / "sim"; OUT.mkdir(parents=True, exist_ok=True)
TAU = float(Fraction(10, 23))


def build(rho0, t0, t1, m_f1, m_s1, state_in=None, state_out=None, n_surface=300, n_shock=1200, store_every=200, chi=1000.0):
    from rad_hydro_sim.problems import presets_config as P
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd
    base = P.PRESET_TEST_CASES[P.PRESET_PAPER_TEST1]
    domain = 1.25 * m_s1
    case = replace(base, tau=TAU, rho0=rho0, omega=0.0, chi=chi, bc_type="Dirichlet", T_initial_Kelvin=30.0,
                   x_max=domain / rho0, t_sec_end=t1, bath_table=None)
    h_surf = 1.2 * m_f1 / n_surface; h_shock = domain / n_shock
    segs = ((1.03, h_surf, 1.2 * m_f1), (1.003, max(h_shock, h_surf), float("inf")))
    cfg = dict(store_every=store_every, show_plot=False, energy_diagnostics=True, dt_ramp_max=2e-12,
               bath_drive="paper", **ivd.HYDRO_MATCHED, mesh="log_mass", log_mass_first=2.5e-5 * m_f1,
               log_mass_segments=segs, dt_first_frac=2.5e-16)
    if state_in:
        cfg.update(initial_state_path=str(state_in)); case = replace(case, initial_condition="from_state", t_sec_start=t0)
    if state_out:
        cfg.update(save_state_at=t1 * (1 - 1e-6), save_state_path=str(state_out))
    return case, cfg


def fronts(m, T, rho, p, rho_init):
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd
    return ivd.fronts_of_profile(m, T, rho, p, rho_init)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rho0", type=float); ap.add_argument("t_end_ns", type=float)
    ap.add_argument("--chunk_ns", type=float, default=0.25); ap.add_argument("--N_surface", type=int, default=300); ap.add_argument("--N_shock", type=int, default=1200)
    ap.add_argument("--budget_s", type=float, default=150.0); ap.add_argument("--chi", type=float, default=1000.0)
    a = ap.parse_args()
    import logging; logging.disable(logging.INFO)
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    # solver masses at t_end from the POC-1 scan (exactly self-similar: m ~ t^{31/23})
    js = json.load(open(_paths.RESULTS / "poc1" / "runs" / f"tau0.4348_rho0_{a.rho0:g}.json"))
    sc = (a.t_end_ns) ** (31 / 23)
    m_f1, m_s1 = js["coupled"]["m_f"] * sc, max(js["coupled"]["m_s"], js["patched"]["m_s"]) * sc
    tag = f"rho{a.rho0:g}_N{a.N_surface}" + ("" if a.N_shock == 1200 else f"_S{a.N_shock}") + ("" if a.t_end_ns == 0.25 else f"_T{a.t_end_ns:g}") + ("" if a.chi == 1000 else f"_chi{a.chi:g}")
    t_wall = time.time()
    edges = np.arange(0.0, a.t_end_ns + 1e-9, a.chunk_ns)
    for k in range(1, len(edges)):
        seg = OUT / f"{tag}_{edges[k]:.3f}ns.npz"
        if seg.exists():
            continue
        if time.time() - t_wall > a.budget_s:
            print(f"budget reached before segment to {edges[k]:.3f} ns; rerun to continue", flush=True); break
        st_in = OUT / f"{tag}_{edges[k-1]:.3f}ns.state.npz" if k > 1 else None
        st_out = OUT / f"{tag}_{edges[k]:.3f}ns.state.npz"
        case, cfg = build(a.rho0, edges[k-1] * 1e-9, edges[k] * 1e-9, m_f1, m_s1, st_in, st_out, n_surface=a.N_surface, n_shock=a.N_shock, chi=a.chi)
        w = time.time()
        _, _, meta, hist = simulate_rad_hydro(case, SimulationConfig(**cfg))
        w = time.time() - w
        m = hist.m[0]; rho_init = np.full(m.size, a.rho0)
        j = hist.t.size - 1
        mh, ms, pf = fronts(hist.m[j], hist.T_material[j], hist.rho[j], hist.p[j], rho_init)
        # per-frame drive series (POC-3): pressure and temperatures at fixed fractions of the 1T coupled front mass
        ys_ser = np.array([0.3, 0.5, 0.7, 0.85, 0.95])
        mf_c = js["coupled"]["m_f"] * (hist.t / 1e-9) ** (31 / 23)
        ser_p = np.empty((hist.t.size, ys_ser.size)); ser_Tm = np.empty_like(ser_p); ser_Tr = np.empty_like(ser_p)
        ser_mh = np.empty(hist.t.size); ser_ms = np.empty(hist.t.size); ser_pf = np.empty(hist.t.size); ser_pd = np.empty(hist.t.size); ser_mrho = np.empty(hist.t.size); ser_prho = np.empty(hist.t.size); ser_mu0 = np.empty(hist.t.size); ser_mk = np.full((hist.t.size, len(Q_CUTS), 2), np.nan)
        for q in range(hist.t.size):
            mcq = hist.m[q] - 0.5 * np.diff(hist.m[q], prepend=0.0)
            ser_p[q] = np.interp(ys_ser * mf_c[q], mcq, hist.p[q])
            ser_Tm[q] = np.interp(ys_ser * mf_c[q], mcq, hist.T_material[q]); ser_Tr[q] = np.interp(ys_ser * mf_c[q], mcq, hist.T[q])
            ser_mh[q], ser_ms[q], ser_pf[q] = fronts(hist.m[q], hist.T_material[q], hist.rho[q], hist.p[q], rho_init)
            jq = int(np.searchsorted(mcq, ser_mh[q])) if np.isfinite(ser_mh[q]) else 0
            ser_pd[q] = float(hist.p[q][jq:jq + 15].max()) if np.isfinite(ser_mh[q]) else np.nan   # dense-side front pressure
            kq = int(np.argmax(hist.rho[q])); ser_mrho[q] = mcq[kq]; ser_prho[q] = hist.p[q][kq]           # density peak
            ser_mk[q] = markers(hist.t[q], hist.m[q], hist.T_material[q], hist.T[q], hist.rho[q], hist.p[q], case, ser_mh[q])
            uq = hist.u[q]; zc = np.flatnonzero((uq[:-1] < 0) & (uq[1:] >= 0))                              # u = 0 (ablation stagnation)
            ser_mu0[q] = float(np.interp(0.0, [uq[zc[0]], uq[zc[0] + 1]], [hist.m[q][zc[0]], hist.m[q][zc[0] + 1]])) if zc.size else np.nan
        np.savez(seg.with_name(seg.stem + "_series.npz"), t=hist.t, ys=ys_ser, p=ser_p, T_m=ser_Tm, T_r=ser_Tr, m_heat=ser_mh, m_shock=ser_ms, p_heatfront=ser_pf, p_dense=ser_pd, m_rhomax=ser_mrho, p_rhomax=ser_prho, m_u0=ser_mu0, marker=ser_mk, q_cuts=np.array(Q_CUTS))
        np.savez(seg, t=hist.t[j], m=m, x=hist.x[j], rho=hist.rho[j], p=hist.p[j], u=hist.u[j],
                 T_material=hist.T_material[j], T_rad=hist.T[j], m_heat=mh, m_shock=ms, p_heat=pf,
                 series_t=hist.t, T_surface=hist.T_material[:, 0], wall=w)
        print(f"  {seg.name}: t={hist.t[j]*1e9:.4f} ns cells={m.size} steps={len(meta['energy_budget']['t'])-1} wall={w:.0f}s "
              f"m_heat={mh:.4e} m_shock={ms:.4e} p_heat={pf:.4e}", flush=True)
