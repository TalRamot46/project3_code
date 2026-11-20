"""The Su & Olson (1997) non-equilibrium transport benchmark with the S_N thermal step (S3).

Dimensionless: a = c = sigma = 1, u_m = T^4 (C_v = 4 a T^3, epsilon = 1), so
V = T^4 and W = phi (= E_r / a T_H^4 with T_H = 1).  An isotropic source Q = 1
on |x| < x0 = 0.5 for 0 < tau < tau0 = 10; semi-infinite medium, symmetric at
x = 0 (reflecting wall), vacuum far away.  F&C is exact for this linear problem.
"""
from __future__ import annotations

import numpy as np

from imc.core.material import PowerLawMaterial
from sn.kernels import scalar_flux
from sn.quadrature import make_quadrature
from sn.thermal import sn_thermal_step

SU_OLSON = PowerLawMaterial(f=1.0, beta=4.0, mu=1.0, g=1.0, alpha=0.0, lam=-1.0, a=1.0, c=1.0)
T_COLD = 1e-6


def run(times, N=200, L=10.0, n_mu=16, dt=0.01, x0=0.5, tau0=10.0, scheme="dd", infinite_source=False):
    """W(x), V(x) at each of `times` (and the max energy-balance error)."""
    mu, w = make_quadrature(n_mu)
    edges = np.linspace(0.0, L, N + 1)
    dx = np.diff(edges)
    xc = 0.5 * (edges[1:] + edges[:-1])
    T = np.full(N, T_COLD)
    rho = np.ones(N)
    psi = np.zeros((n_mu, N) if scheme == "dd" else (n_mu, N, 2))
    src = np.where(xc < x0, 1.0, 0.0) if not infinite_source else np.ones(N)
    out, t, k = [], 0.0, 0
    E0 = np.sum(SU_OLSON.u_m(T, rho) * dx)
    inflow = outflow = injected = 0.0
    max_err = 0.0
    z = np.zeros(n_mu)
    for t_out in times:
        while t < t_out - 1e-12:
            h = min(dt, t_out - t)
            q = src if t < tau0 else np.zeros(N)
            r = sn_thermal_step(SU_OLSON, T, rho, dx, psi, h, z, z, mu, w, tol=1e-12,
                                reflect_left=True, reflect_right=infinite_source, scheme=scheme, q_ext=q)
            T = r.T
            il, ol, ir, orr = r.currents
            inflow += h * (il + ir)
            outflow += h * (ol + orr)
            injected += h * np.sum(q * dx)
            pc = psi if psi.ndim == 2 else 0.5 * (psi[..., 0] + psi[..., 1])
            tot = np.sum((r.u + scalar_flux(pc, w)) * dx)
            max_err = max(max_err, abs(tot - (E0 + injected + inflow - outflow)) / max(tot, 1e-300))
            t += h
            k += 1
        pc = psi if psi.ndim == 2 else 0.5 * (psi[..., 0] + psi[..., 1])
        out.append((scalar_flux(pc, w).copy(), r.u.copy()))
    return xc, out, max_err
