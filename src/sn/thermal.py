"""Thermal coupling: the Fleck-Cummings step in S_N (plan milestone S3, derivation Sec. 3, 8).

sn_thermal_step(material, T, rho, dx, psi, dt, psi_left, ...) does

  1. k_a, k_s from the shared PowerLawMaterial (imc.core.material), beta_F, f;
  2. the transport step with sig_t = k_a + k_s, scatter = (1-f) k_a + k_s,
     emission = f k_a c a T*^4 + (1-f)(u^n - u*)/dt;
  3. the material update u^{n+1} = u^n + deposited (exact energy, Theorem 2);
  4. T^{n+1} = T(u^{n+1}, rho) (Newton when u_m = f T^beta rho^(1-mu) - a T^4);
  5. newton_outer = k: re-linearize around T* = T^{n+1} k times, re-solving from
     the same census psi^n (removes the L1/L2 lag: fully implicit backward Euler).

The emission term in 2 is the linearization of a T^4 around T*:
a T^4 ~ a T*^4 + beta_F (u - u*), solved with the matter equation; at T* = T^n
it is the usual f k_a c a T_n^4.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import transport_step


@dataclass
class ThermalResult:
    T: np.ndarray
    u: np.ndarray                 # material energy density u_m^{n+1}
    deposited: np.ndarray
    currents: tuple               # (in_left, out_left, in_right, out_right)
    sweeps: int
    fixups: int
    J: np.ndarray
    face0: np.ndarray
    newton_change: float          # max |T_k - T_{k-1}| / T of the last outer iterate


def coefficients(material, T_star, rho, dt, u_n, u_star):
    k_a, k_s = material.opacities(T_star, rho)
    f = material.fleck(T_star, rho, dt)
    sig_t = k_a + k_s
    scatter = (1.0 - f) * k_a + k_s
    emission = f * k_a * material.c * material.u_r(T_star) + (1.0 - f) * (u_n - u_star) / dt
    return sig_t, scatter, emission


def sn_thermal_step(material, T, rho, dx, psi, dt, psi_left, psi_right, mu, w, *,
                    tol=1e-10, max_iters=1000, scheme="dd", fixup=True,
                    reflect_left=False, reflect_right=False, newton_outer=0, q_ext=None):
    """One coupled step; psi is advanced in place.  Returns a ThermalResult.

    q_ext: optional external isotropic radiation source [energy/(volume time)], e.g.
    the Su-Olson source; it enters the radiation, not the matter.
    """
    u_n = material.u_m(T, rho)
    psi_n = psi.copy()
    T_star = np.asarray(T, dtype=float)
    u_star = u_n
    change = 0.0
    for k in range(newton_outer + 1):
        if k > 0:
            psi[...] = psi_n
        sig_t, scatter, emission = coefficients(material, T_star, rho, dt, u_n, u_star)
        if q_ext is not None:
            emission = emission + q_ext
        dep, cur, sweeps, nfix, J, face0 = transport_step(
            psi, sig_t, scatter, emission, dt, dx, psi_left, psi_right, mu, w, material.c,
            tol=tol, max_iters=max_iters, reflect_left=reflect_left, reflect_right=reflect_right,
            scheme=scheme, fixup=fixup)
        u_new = u_n + dep if q_ext is None else u_n + dep + dt * q_ext
        if np.any(~np.isfinite(u_new)) or np.any(u_new <= 0.0):
            raise RuntimeError("S_N thermal step: non-positive material energy; reduce dt.")
        T_new = material.temperature(u_new, rho)
        change = float(np.max(np.abs(T_new - T_star) / np.maximum(T_new, 1e-300)))
        T_star, u_star = T_new, material.u_m(T_new, rho)
    if q_ext is not None:
        dep = dep + dt * q_ext
    return ThermalResult(T_new, u_new, dep, cur, sweeps, nfix, J, face0, change)
