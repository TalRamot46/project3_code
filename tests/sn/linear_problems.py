"""Exact references for the linear S_N verification (plan S1), shared by the tests and the figures."""
import numpy as np

from sn.kernels import scalar_flux, transport_step, cell_average
from sn.quadrature import make_quadrature


def steady_absorber(edges, sig, n_mu=8, kind="double-gauss", scheme="dd", fixup=True, psi_b=1.0):
    """Steady pure absorber with isotropic inflow psi_b on the left, vacuum on the right.

    Returns (phi numeric, phi exact, fixups).  The exact solution uses the same
    ordinates: psi_m(x) = psi_b exp(-tau(x)/mu_m), integrated exactly over each cell
    with cell-wise sigma, so the error is the spatial scheme's alone.
    """
    mu, w = make_quadrature(n_mu, kind)
    dx = np.diff(edges)
    N = dx.size
    psi = np.zeros((n_mu, N) if scheme == "dd" else (n_mu, N, 2))
    z = np.zeros(N)
    _, _, _, nfix, _, _ = transport_step(psi, sig, z, z, 1e300, dx, np.where(mu > 0, psi_b, 0.0),
                                         np.zeros(n_mu), mu, w, 1.0, tol=1e-14, scheme=scheme, fixup=fixup)
    tau = np.concatenate(([0.0], np.cumsum(sig * dx)))
    exact = np.zeros(N)
    for m in np.flatnonzero(mu > 0):
        cell = psi_b * mu[m] * (np.exp(-tau[:-1] / mu[m]) - np.exp(-tau[1:] / mu[m])) / (sig * dx)
        exact += 0.5 * w[m] * cell
    return scalar_flux(cell_average(psi), w), exact, nfix


def graded_mesh(N, L=1.0, ratio=1.0, seed=None):
    """Geometric mesh (cell ratio over the domain = ratio), optionally jittered."""
    q = ratio ** (1.0 / max(N - 1, 1))
    widths = q ** np.arange(N)
    if seed is not None:
        widths = widths * (1.0 + 0.3 * np.random.default_rng(seed).uniform(-1, 1, N))
    return np.concatenate(([0.0], np.cumsum(widths))) * L / widths.sum()


def smooth_sigma(edges):
    xc = 0.5 * (edges[1:] + edges[:-1])
    return 1.0 + 4.0 * xc ** 2


def infinite_medium_source(dt, t_end, sig=1.0, S=1.0, n_mu=4):
    """Infinite medium, reflecting walls: (1/c) dphi/dt = S - sig phi (c = 1).
    Returns (BE phi at t_end, exact)."""
    mu, w = make_quadrature(n_mu)
    psi = np.zeros((n_mu, 1))
    s = np.full(1, sig)
    for _ in range(int(round(t_end / dt))):
        transport_step(psi, s, np.zeros(1), np.full(1, S), dt, np.ones(1), np.zeros(n_mu), np.zeros(n_mu),
                       mu, w, 1.0, tol=1e-14, reflect_left=True, reflect_right=True)
    return float(scalar_flux(psi, w)[0]), S / sig * (1.0 - np.exp(-sig * t_end))
