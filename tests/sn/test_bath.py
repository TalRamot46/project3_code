"""S2: the Marshak bath boundary."""
import numpy as np
import pytest

from sn.bath import inflow_psi, power_law_step_energy
from sn.kernels import transport_step
from sn.quadrature import make_quadrature, naive_bias, unit_inflow_current


@pytest.mark.parametrize("kind", ["gauss", "double-gauss"])
@pytest.mark.parametrize("n", [4, 8, 16, 32])
def test_current_norm_is_exact(kind, n):
    mu, w = make_quadrature(n, kind)
    assert np.isclose(unit_inflow_current(mu, w) * inflow_psi(2.7, mu, w, "current"), 2.7, rtol=1e-14)


@pytest.mark.parametrize("n", [4, 8, 16])
def test_double_gauss_naive_is_exact(n):
    mu, w = make_quadrature(n, "double-gauss")
    assert np.isclose(unit_inflow_current(mu, w), 0.25, rtol=1e-14)


def test_naive_gauss_bias_table():
    """Plan finding 2: +4.3% (S4), +1.15% (S8), +0.30% (S16)."""
    assert round(100 * naive_bias(4), 1) == 4.3
    assert round(100 * naive_bias(8), 2) == 1.15
    assert round(100 * naive_bias(16), 2) == 0.30


def test_power_law_average_matches_quadrature():
    """Analytic step energy of T^4 = Tb^4 t^(4 tau)(1 + B t^p) incl. the singular p < 0 (Test 1)."""
    from scipy.integrate import quad
    Tb, tau, B, p, s = 1.3, 158 / 1285, 0.4, -79 / 192, 0.7
    f = lambda t: s * Tb**4 * t ** (4 * tau) * (1 + B * t**p)  # noqa: E731
    for t0, t1 in ((0.0, 1e-3), (0.2, 0.25), (1.0, 2.0)):
        ref = quad(f, t0, t1, limit=200, points=[t0 + 1e-12])[0]
        assert np.isclose(power_law_step_energy(Tb, tau, B, p, s, t0, t1), ref, rtol=1e-7)


@pytest.mark.parametrize("kind", ["gauss", "double-gauss"])
def test_steady_half_space_absorber(kind):
    """Pure absorber, thick slab: no reflection, deposition equals the incoming current."""
    mu, w = make_quadrature(16, kind)
    N = 400
    dx = np.full(N, 0.05)
    sig = np.full(N, 4.0)
    psi = np.zeros((16, N))
    psi_b = inflow_psi(1.0, mu, w, "current")
    dep, (il, ol, ir, orr), *_ = transport_step(psi, sig, np.zeros(N), np.zeros(N), 1e300, dx,
                                                np.where(mu > 0, psi_b, 0), np.zeros(16), mu, w, 1.0, tol=1e-14)
    assert ol == 0.0 and orr < 1e-30
    assert np.isclose(il, 1.0, rtol=1e-14)
    assert np.isclose(np.sum(dep * dx) / 1e300, il, rtol=1e-10)
