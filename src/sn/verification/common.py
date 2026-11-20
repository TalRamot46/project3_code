"""Runs shared by the S_N verification phases: one rad_hydro_sim run reduced to an .npz."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")

K_PER_HEV = 1.16045e6
DIFFUSION_FLAGS = dict(material_update="conservative", right_rad_bc="marshak_vacuum")
MATCHED = dict(DIFFUSION_FLAGS, rad_energy_per_mass=True, hydro_energy="compatible")
SNAP_NS = (0.5, 1.0, 1.5, 2.0)


def heat_front(m, T, level=0.3):
    """Mass of the heat front: first cell centre from the surface with T < level T_surface."""
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    below = np.flatnonzero(T < level * T[0])
    if not below.size or below[0] == 0:
        return np.nan
    j = below[0]
    return float(np.interp(level * T[0], [T[j], T[j - 1]], [mc[j], mc[j - 1]]))


def hot_layer_depth(T, rho, x_edges_dx, case, hot_fraction=0.5):
    """Optical depth of the hot layer (T > hot_fraction T_s): the plan's calligraphic T."""
    k_t = rho ** (1.0 + case.lambda_) / (case.g_Kelvin * np.maximum(T, 1.0) ** case.alpha)
    hot = T > hot_fraction * T[0]
    return float(np.sum(k_t[hot] * x_edges_dx[hot]))


def simulate(case, path: Path, rerun=False, **cfg):
    """Run (or load) one case; store snapshots, series and diagnostics in path."""
    if path.exists() and not rerun:
        return dict(np.load(path, allow_pickle=True))
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro

    t0 = time.time()
    _, state, meta, h = simulate_rad_hydro(case, SimulationConfig(show_plot=False, energy_diagnostics=True, **cfg))
    wall = time.time() - t0
    snaps = np.array([s for s in SNAP_NS if s * 1e-9 <= case.t_sec_end * (1 + 1e-9)]) * 1e-9
    idx = [int(np.argmin(np.abs(h.t - ts))) for ts in snaps]
    dx = np.diff(h.m, axis=1, prepend=0.0) / h.rho              # cell widths from mass / rho
    T_s = h.T_material[:, 0]
    m_front = np.array([heat_front(h.m[k], h.T_material[k]) for k in range(h.t.size)])
    depth = np.array([hot_layer_depth(h.T_material[k], h.rho[k], dx[k], case) for k in range(h.t.size)])
    b = meta["energy_budget"]
    keep = np.unique(np.linspace(0, len(b["t"]) - 1, 2000).astype(int))
    out = dict(t=h.t[idx], m=h.m[idx], x=h.x[idx], rho=h.rho[idx], p=h.p[idx], u=h.u[idx],
               T_material=h.T_material[idx], E_rad=h.E_rad[idx], T_rad=h.T[idx],
               series_t=h.t, T_s=T_s, m_front=m_front, depth=depth,
               E_rad_s=h.E_rad[:, 0], wall=wall, max_energy_error=float(np.max(np.abs(b["relative_error"]))),
               **{f"budget_{k}": np.asarray(b[k])[keep] for k in
                  ("t", "rad_in_left", "rad_out_right", "E_material", "E_kinetic", "E_radiation", "relative_error")})
    sn = meta.get("sn")
    if sn is not None:
        for k, v in sn["surface"].items():
            out[f"surf_{k}"] = v
        out.update(mean_sweeps=sn["mean_sweeps"], max_sweeps=sn["max_sweeps"], fixups=sn["fixups"],
                   ledger=sn["max_ledger_error"])
    if case.scenario == "full_rad_hydro":
        from rad_hydro_sim.verification.imc_vs_diffusion import fronts_of_profile, _initial_density
        rho_init = h.rho[0] if case.initial_condition != "analytic_ablation" else _initial_density(h.m[0], case)
        fr = np.array([fronts_of_profile(h.m[k], h.T_material[k], h.rho[k], h.p[k], rho_init)
                       for k in range(h.t.size)])
        out.update(m_heat=fr[:, 0], m_shock=fr[:, 1], p_abl=fr[:, 2])
        mc = h.m - 0.5 * np.diff(h.m, axis=1, prepend=0.0)
        out["x_heat"] = np.array([np.interp(fr[k, 0], mc[k], h.x[k]) for k in range(h.t.size)])
        out["x_shock"] = np.array([np.interp(fr[k, 1], mc[k], h.x[k]) for k in range(h.t.size)])
        # x-t tracers: 16 Lagrangian cells, equally spaced in log mass over the domain
        mm = h.m[0]
        pick = np.unique(np.searchsorted(mm, np.geomspace(max(mm[0], mm[-1] * 1e-4), mm[-1], 16)).clip(0, mm.size - 1))
        out["tracer_m"] = mm[pick]
        out["tracer_x"] = h.x[:, pick]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    print(f"  ran {path.name:34s} wall {wall:7.1f} s  steps {len(b['t']) - 1}  "
          f"max|energy err| {out['max_energy_error']:.1e}", flush=True)
    return out
