"""S1: linear verification of the kernel (orders, fixup, time order)."""
import numpy as np
import pytest

from .linear_problems import graded_mesh, infinite_medium_source, smooth_sigma, steady_absorber


def _l1(num, ex, edges):
    return np.sum(np.abs(num - ex) * np.diff(edges)) / np.sum(np.abs(ex) * np.diff(edges))


def _orders(scheme, ratio=1.0, seed=None):
    errs, hs = [], []
    for N in (20, 40, 80, 160):
        e = graded_mesh(N, 2.0, ratio, seed)
        num, ex, _ = steady_absorber(e, smooth_sigma(e), scheme=scheme)
        errs.append(_l1(num, ex, e))
        hs.append(np.diff(e).max())
    return np.diff(np.log(errs)) / np.diff(np.log(hs))


def test_dd_second_order_uniform():
    p = _orders("dd")
    assert np.all(p > 1.85), p


def test_dd_second_order_nonuniform_cellwise_sigma():
    """Manufactured-style check: cell-wise sigma(x) on a jittered graded mesh."""
    p = _orders("dd", ratio=5.0, seed=3)
    assert p[-1] > 1.7, p


def test_ld_second_order():
    """Lumped LD: the lumping makes the cell average second order (approached from below)."""
    p = _orders("ld")
    assert p[-1] > 1.8 and np.all(np.diff(p) > 0), p


@pytest.mark.parametrize("sdx", [1.0, 10.0, 100.0])
def test_fixup_triggers_only_in_thick_cells(sdx):
    """DD goes negative only where sigma dx > 2 mu_min (the cell's diamond closure overshoots)."""
    from sn.quadrature import make_quadrature
    mu, _ = make_quadrature(8)
    e = np.linspace(0, 40.0 / sdx * 10, 41)
    sig = np.full(40, sdx / np.diff(e)[0])
    num_f, ex, nfix = steady_absorber(e, sig, fixup=True)
    num_n, _, _ = steady_absorber(e, sig, fixup=False)
    predicted = np.sum(sdx > 2 * mu[mu > 0])
    if predicted == 0:
        assert nfix == 0 and np.all(num_n >= 0)
    else:
        assert nfix > 0 and np.any(num_n < 0)
        assert np.all(num_f >= 0)


def test_time_first_order():
    errs = []
    for dt in (0.2, 0.1, 0.05, 0.025):
        num, ex = infinite_medium_source(dt, 1.0)
        errs.append(abs(num - ex))
    p = np.diff(np.log(errs)) / np.log(0.5)
    assert np.all(np.abs(p - 1.0) < 0.15), p
