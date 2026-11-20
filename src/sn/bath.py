"""The Marshak bath boundary for S_N (plan milestone S2, derivation Sec. 2.3-2.4, 5.2).

The bath is an isotropic blackbody at T_bath(t) entering at x = x_0.  Its step
energy is integrated exactly: analytically for the self-similar power law
T^4 = Tb^4 t^(4 tau) (1 + B t^p) (needed at t -> 0 in Test 1, where T^4 ~ t^p
with p < 0), else by Gauss quadrature.  The integrators are the IMC's
(src/imc/core/sources.py, src/imc/coupling/rad_hydro.py), shared so both
transport codes see the same drive.

The inflow psi_b on mu > 0:
  "current": psi_b = F_avg / (0.5 sum_{mu>0} w mu), the discrete incoming
             current equals F_avg exactly (any quadrature);
  "naive":   psi_b = 4 F_avg = a c T^4 (exact only for double-Gauss).
"""
from __future__ import annotations

import numpy as np

from imc.core.sources import BathSource  # noqa: F401  (re-exported)
from imc.coupling.rad_hydro import power_law_bath, tabulated_bath  # noqa: F401

from .quadrature import unit_inflow_current


def power_law_step_energy(Tb, tau, B, p, sigma_sb, t0, t1):
    """int_{t0}^{t1} sigma_SB Tb^4 t^(4 tau) (1 + B t^p) dt, in closed form."""
    k1, k2 = 4.0 * tau + 1.0, 4.0 * tau + p + 1.0
    if k1 <= 0.0 or k2 <= 0.0:
        raise ValueError("bath energy diverges at t = 0 for these exponents.")
    prim = lambda t: t**k1 / k1 + B * t**k2 / k2  # noqa: E731
    return sigma_sb * Tb**4 * (prim(t1) - prim(t0))


def inflow_psi(flux_avg: float, mu, w, norm: str = "current") -> float:
    """Isotropic inflow value psi_b for a step-averaged incident flux."""
    if norm == "current":
        return flux_avg / unit_inflow_current(mu, w)
    if norm == "naive":
        return 4.0 * flux_avg
    raise ValueError("bath norm must be 'current' or 'naive'")


def left_inflow(bath, t0, t1, mu, w, norm="current"):
    """(psi_left per ordinate, the bath energy that enters per area in the step)."""
    flux_avg = bath.step_energy(t0, t1) / (t1 - t0)
    psi_b = inflow_psi(flux_avg, mu, w, norm)
    psi_left = np.where(mu > 0.0, psi_b, 0.0)
    return psi_left, unit_inflow_current(mu, w) * psi_b * (t1 - t0)
