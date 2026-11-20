"""S4: the frozen linear step of IMC milestone M1 on the generalized kernel.

tests/imc/test_linear_vs_sn.py compares IMC with imc.problems.linear_step.sn_solution
(the frozen sn.py kernel) at sigma dx = 0.1, 1, 10.  Here the generalized kernel,
with cell-wise coefficients and time sub-steps, must reproduce that reference to
round-off, so the IMC-vs-S_N gate carries over to src/sn/kernels.py.
"""
import numpy as np
import pytest

from imc.problems import linear_step as ls
from sn.kernels import transport_step
from sn.quadrature import make_quadrature, unit_inflow_current


def _generalized(prob, n_sub, n_mu):
    mu, w = make_quadrature(n_mu, "double-gauss")
    psi = np.full((n_mu, ls.N), ls.C * prob.E0)
    psi_left = np.where(mu > 0, prob.F_inc / unit_inflow_current(mu, w), 0.0)
    h = prob.dt / n_sub
    dx = np.full(ls.N, ls.sn.DX)
    sig = np.broadcast_to(prob.sigma, (ls.N,)).astype(float)
    f = np.broadcast_to(prob.fleck, (ls.N,)).astype(float)
    B = np.broadcast_to(prob.B, (ls.N,)).astype(float)
    dep = np.zeros(ls.N)
    for _ in range(n_sub):
        d, *_ = transport_step(psi, sig, (1 - f) * sig, f * sig * ls.C * B, h, dx, psi_left, np.zeros(n_mu),
                               mu, w, ls.C, tol=1e-12, max_iters=5000)
        dep += d
    return psi, dep


@pytest.mark.parametrize("sigma_dx", [0.1, 1.0, 10.0])
def test_generalized_kernel_reproduces_linear_step_reference(sigma_dx):
    prob = ls.make_problem(sigma_dx)
    ref = ls.sn_solution(prob, 16, 8)
    psi, dep = _generalized(prob, 16, 8)
    E = 0.5 * np.sum(make_quadrature(8)[1][:, None] * psi, axis=0) / ls.C
    assert np.allclose(E, ref["E"], rtol=1e-10, atol=1e-14 * np.abs(ref["E"]).max())
    assert np.allclose(dep, ref["net_dep"], rtol=1e-8, atol=1e-12 * np.abs(ref["net_dep"]).max())
