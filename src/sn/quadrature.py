"""Angular quadratures for the 1-D slab S_N solver (derivation Sec. 5.1-5.2).

Ordinates mu are sorted increasingly, none at 0, and the set is symmetric
(mu[n-1-m] = -mu[m]), so the reflection of ordinate m is n-1-m.  Weights sum
to 2, so phi = 0.5 sum_m w_m psi_m equals psi for an isotropic psi.
"""
from __future__ import annotations

import numpy as np


def make_quadrature(n_mu: int, kind: str = "double-gauss"):
    """(mu, w) for an even n_mu.  kind: "gauss" (Gauss-Legendre on [-1, 1]) or
    "double-gauss" (Gauss-Legendre on [0, 1] mirrored: half-range moments exact)."""
    if n_mu < 2 or n_mu % 2 != 0:
        raise ValueError("n_mu must be an even integer >= 2.")
    kind = kind.replace("_", "-")
    if kind == "gauss":
        mu, w = np.polynomial.legendre.leggauss(n_mu)
    elif kind == "double-gauss":
        x, wx = np.polynomial.legendre.leggauss(n_mu // 2)
        half_mu, half_w = 0.5 * (x + 1.0), 0.5 * wx
        mu = np.concatenate((-half_mu[::-1], half_mu))
        w = np.concatenate((half_w[::-1], half_w))
    else:
        raise ValueError("quadrature must be 'gauss' or 'double-gauss'.")
    return mu.astype(np.float64), w.astype(np.float64)


def unit_inflow_current(mu, w) -> float:
    """Discrete incoming current of a unit isotropic psi on mu > 0: exactly 1/4 for double-Gauss."""
    pos = mu > 0.0
    return float(0.5 * np.sum(w[pos] * mu[pos]))


def naive_bias(n_mu: int) -> float:
    """Relative excess current of psi_b = 4 F with Gauss-Legendre (plan finding 2)."""
    mu, w = make_quadrature(n_mu, "gauss")
    return unit_inflow_current(mu, w) / 0.25 - 1.0
