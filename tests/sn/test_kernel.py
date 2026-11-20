"""S0: the generalized per-step kernel (src/sn/kernels.py)."""
from pathlib import Path

import numpy as np
import pytest

from sn.kernels import scalar_flux, transport_step, cell_average
from sn.quadrature import make_quadrature

C = 1.0
REPO = Path(__file__).resolve().parents[2]


def _infinite(n_mu=8, scheme="dd"):
    mu, w = make_quadrature(n_mu)
    shape = (n_mu, 4) if scheme == "dd" else (n_mu, 4, 2)
    return mu, w, shape


@pytest.mark.parametrize("scheme", ["dd", "ld"])
def test_pure_absorber_decay(scheme):
    """f = 1, B = 0, reflecting walls: phi^n = phi^0 (1 + sigma c dt)^-n (Lemma 0 check 1)."""
    mu, w, shape = _infinite(scheme=scheme)
    psi = np.ones(shape)
    sig, dt = np.full(4, 2.0), 0.1
    z = np.zeros(4)
    for n in range(1, 6):
        transport_step(psi, sig, z, z, dt, np.full(4, 0.3), np.zeros(8), np.zeros(8), mu, w, C,
                       tol=1e-14, reflect_left=True, reflect_right=True, scheme=scheme)
        phi = scalar_flux(cell_average(psi), w)
        assert np.allclose(phi, (1.0 + 2.0 * dt) ** -n, rtol=1e-11)


@pytest.mark.parametrize("scheme", ["dd", "ld"])
def test_pure_source_growth(scheme):
    """sigma c dt << 1 with emission S: phi grows as c S t (Lemma 0 check 2)."""
    mu, w, shape = _infinite(scheme=scheme)
    psi = np.zeros(shape)
    sig, S, dt = np.full(4, 1e-8), np.full(4, 3.0), 0.01
    z = np.zeros(4)
    for _ in range(10):
        transport_step(psi, sig, z, S, dt, np.full(4, 0.3), np.zeros(8), np.zeros(8), mu, w, C,
                       tol=1e-14, reflect_left=True, reflect_right=True, scheme=scheme)
    assert np.allclose(scalar_flux(cell_average(psi), w), C * 3.0 * 0.1, rtol=1e-6)


@pytest.mark.parametrize("scheme", ["dd", "ld"])
def test_symmetric_problem_stays_symmetric(scheme):
    n_mu, N = 16, 40
    mu, w = make_quadrature(n_mu)
    x = np.linspace(0, 1, N + 1)
    dx = np.diff(x) * (1 + 0.5 * np.sin(np.pi * 0.5 * (x[:-1] + x[1:])))      # symmetric widths
    sig = 1.0 + 5.0 * np.cos(np.pi * (0.5 * (x[:-1] + x[1:]) - 0.5)) ** 2
    psi = np.zeros((n_mu, N) if scheme == "dd" else (n_mu, N, 2))
    inflow = np.full(n_mu, 2.0)
    for _ in range(5):
        transport_step(psi, sig, 0.3 * sig, 0.1 * sig, 0.05, dx, np.where(mu > 0, inflow, 0),
                       np.where(mu < 0, inflow, 0), mu, w, C, tol=1e-13, scheme=scheme)
    phi = scalar_flux(cell_average(psi), w)
    assert np.allclose(phi, phi[::-1], rtol=1e-10)
    assert np.all(psi >= 0.0)


@pytest.mark.parametrize("scheme", ["dd", "ld"])
@pytest.mark.parametrize("tol", [1e-2, 1e-6, 1e-12])
def test_energy_balance_any_tolerance(scheme, tol):
    """Theorem 2: radiation + deposition = net inflow, to round-off, for any tolerance."""
    rng = np.random.default_rng(7)
    n_mu, N = 8, 60
    mu, w = make_quadrature(n_mu, "gauss")
    dx = rng.uniform(0.01, 0.2, N)
    sig = 10 ** rng.uniform(-1, 2, N)
    psi = rng.uniform(0, 1, (n_mu, N) if scheme == "dd" else (n_mu, N, 2))
    E0 = np.sum(scalar_flux(cell_average(psi), w) / C * dx)
    dep, (il, ol, ir, orr), *_ = transport_step(
        psi, sig, 0.6 * sig, 0.2 * sig, 0.3, dx, np.where(mu > 0, 1.5, 0), np.where(mu < 0, 0.7, 0),
        mu, w, C, tol=tol, scheme=scheme)
    E1 = np.sum(scalar_flux(cell_average(psi), w) / C * dx)
    lhs = E1 - E0 + np.sum(dep * dx)
    rhs = 0.3 * (il - ol + ir - orr)
    assert abs(lhs - rhs) <= 1e-12 * max(abs(rhs), E0)


def test_face_currents_consistent():
    n_mu, N = 8, 30
    mu, w = make_quadrature(n_mu)
    psi = np.zeros((n_mu, N))
    dep, (il, ol, ir, orr), _, _, J, face0 = transport_step(
        psi, np.full(N, 3.0), np.zeros(N), np.zeros(N), 1e3, np.full(N, 0.1),
        np.where(mu > 0, 1.0, 0), np.zeros(n_mu), mu, w, C, tol=1e-13)
    assert np.isclose(J[0], il - ol) and np.isclose(J[-1], orr - ir)
    assert np.isclose(0.5 * np.sum(w * mu * face0), J[0])


def test_s0_gate_reproduces_frozen_sn():
    """Uniform dx: the generalized kernel reproduces src/sn/sn.py to round-off (S0 gate)."""
    from sn import sn as base
    from sn.problems import sio2

    drive = base.Drive(REPO / "src" / "imc" / "data" / "back_pulse.txt")
    ref = base.run_one(drive, 0.001, 3.0, 16, "double-gauss", "current", 1e-10, 1000)
    new = sio2.run_one(drive, 0.001, 3.0)
    assert np.allclose(new["Fout"], ref["Fout"], rtol=1e-11, atol=1e-14 * ref["Fout"].max())
    br, peak, tpk = sio2.breakout_and_peak(new)
    assert abs(br - 1.4675) < 1e-9 and abs(peak - 0.9506) < 5e-5 and abs(tpk - 1.9485) < 1e-9
    assert np.max(np.abs(new["energy_error"])) <= 1e-13
