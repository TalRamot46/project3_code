"""The SiO2 problem of the frozen src/sn/sn.py, run with the generalized kernel (S0 gate).

Uses sn.py's material, drive and units (cm, ns, MJ); only the per-step kernel
differs (src/sn/kernels.py: cell widths, per-ordinate inflow).  With a uniform
mesh it must reproduce sn.run_one to round-off.
"""
from __future__ import annotations

import numpy as np

from sn import sn as base
from sn.kernels import scalar_flux, transport_step
from sn.quadrature import make_quadrature, unit_inflow_current


def run_one(drive, dt, end_time, n_mu=16, quadrature="double-gauss", bath_norm="current",
            tol=1e-10, max_iters=1000, dx=None, scheme="dd"):
    mu, w = make_quadrature(n_mu, quadrature)
    unit = unit_inflow_current(mu, w)
    N = base.N_CELLS
    dx = np.full(N, base.DX) if dx is None else np.asarray(dx, dtype=float)
    theta = np.full(N, base.THETA0)
    psi = np.zeros((n_mu, N)) if scheme == "dd" else np.zeros((n_mu, N, 2))
    steps = int(np.ceil(end_time / dt))
    t_mid, Fout, err = np.empty(steps), np.empty(steps), np.empty(steps)
    _, _, _, U0 = base.material_coefficients(theta, dt)
    E0 = np.sum(U0 * dx)
    cum_in = cum_out = 0.0
    t0 = 0.0
    for s in range(steps):
        t1 = min(end_time, t0 + dt)
        h = t1 - t0
        sigma, fleck, B, U = base.material_coefficients(theta, h)
        F = drive.flux_average(t0, t1)
        psi_b = F / unit if bath_norm == "current" else 4.0 * F
        psi_left = np.where(mu > 0.0, psi_b, 0.0)
        dep, (il, ol, ir, orr), *_ = transport_step(
            psi, sigma, (1.0 - fleck) * sigma, fleck * sigma * base.C * B, h, dx,
            psi_left, np.zeros(n_mu), mu, w, base.C, tol=tol, max_iters=max_iters, scheme=scheme)
        U_new = U + dep
        theta = base.invert_material_energy(U_new)
        cum_in += (il + ir) * h
        cum_out += (ol + orr) * h
        phi = scalar_flux(psi if psi.ndim == 2 else 0.5 * (psi[..., 0] + psi[..., 1]), w)
        total = np.sum((U_new + phi / base.C) * dx)
        expected = E0 + cum_in - cum_out
        t_mid[s], Fout[s] = 0.5 * (t0 + t1), orr
        err[s] = (total - expected) / max(abs(expected), 1e-30)
        t0 = t1
    return {"time_ns": t_mid, "Fout": Fout, "energy_error": err, "Tm_final_eV": 100.0 * theta}


def breakout_and_peak(run):
    norm = base.SIGMA_SB * (165.0 * base.EV_TO_K) ** 4
    flux = run["Fout"] / norm
    t = run["time_ns"]
    k = int(np.argmax(flux))
    return float(t[np.flatnonzero(flux >= 0.01)[0]]), float(flux[k]), float(t[k])
