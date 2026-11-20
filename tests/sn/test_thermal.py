"""S3: the F&C thermal step in S_N (0-D map, Su-Olson, Newton outer, positivity)."""
import numpy as np
import pytest

from imc.core.material import PowerLawMaterial
from sn.kernels import scalar_flux
from sn.quadrature import make_quadrature
from sn.thermal import sn_thermal_step

GOLD = PowerLawMaterial(f=3.4e13 / 1.16045e6**1.6, beta=1.6, mu=0.14, g=1 / 7200 / 1.16045e6**1.5,
                        alpha=1.5, lam=0.2, a=7.5657e-15, c=2.99792458e10, T_floor=1.0)


def _zero_d(material, T0, phi0, rho, dt, steps, subtract=False, newton=0):
    mu, w = make_quadrature(4)
    psi = np.full((4, 1), phi0)
    T = np.array([T0])
    rho = np.array([rho])
    z = np.zeros(4)
    out = []
    for _ in range(steps):
        r = sn_thermal_step(material, T, rho, np.ones(1), psi, dt, z, z, mu, w, tol=1e-15,
                            reflect_left=True, reflect_right=True, newton_outer=newton)
        T = r.T
        out.append((float(scalar_flux(psi, w)[0]), float(r.u[0]), float(T[0])))
    return out


@pytest.mark.parametrize("subtract", [False, True])
def test_zero_d_map_matches_recursion(subtract):
    """One cell, reflecting walls: the discrete map is the BE-linearized recursion to round-off."""
    from dataclasses import replace
    m = replace(GOLD, subtract_radiation=subtract)
    rho, dt, T0 = 0.1, 2e-12, 1.16045e6 * 1.5
    phi, T = 0.0, T0
    for phi_sn, u_sn, T_sn in _zero_d(m, T0, 0.0, rho, dt, 20):
        u = float(m.u_m(T, rho))
        k = float(m.opacities(T, rho)[0])
        f = float(m.fleck(T, rho, dt))
        cB = m.c * float(m.u_r(T))
        phi = (phi / (m.c * dt) + f * k * cB) / (1 / (m.c * dt) + f * k)
        u = u + dt * f * k * (phi - cB)
        T = float(m.temperature(np.array([u]), rho)[0])
        assert np.isclose(phi_sn, phi, rtol=1e-12) and np.isclose(u_sn, u, rtol=1e-12)
        assert np.isclose(T_sn, T, rtol=1e-12)


def test_newton_outer_converges_to_implicit_be():
    """newton_outer re-linearizes about T^{n+1}: the step then satisfies the fully implicit
    BE equations u^{n+1} - u^n = dt k(T^{n+1}) (phi - c a T^{n+1,4})."""
    rho, dt, T0 = 0.1, 2e-10, 1.16045e6 * 1.5
    phi, u, T = _zero_d(GOLD, T0, 0.0, rho, dt, 1, newton=12)[0]
    u0 = float(GOLD.u_m(T0, rho))
    k = float(GOLD.opacities(T, rho)[0])
    res = (u - u0) - dt * k * (phi - GOLD.c * float(GOLD.u_r(T)))
    assert abs(res) < 1e-9 * u0
    phi0, u_0, T_0 = _zero_d(GOLD, T0, 0.0, rho, dt, 1, newton=0)[0]
    k0 = float(GOLD.opacities(T_0, rho)[0])
    lag = (u_0 - u0) - dt * k0 * (phi0 - GOLD.c * float(GOLD.u_r(T_0)))
    assert abs(lag) > 1e-4 * u0              # the L1/L2 lag is visible without Newton


def test_su_olson_infinite_source_exact():
    """Su-Olson with the source everywhere (0-D): W + V = tau, W - V = (1 - e^{-2 tau})/2,
    first order in dt, and the BE recursion of the linear 2x2 system to round-off."""
    from sn.problems import su_olson
    errs = []
    for dt in (0.1, 0.05, 0.025):
        _, out, err = su_olson.run([1.0], N=2, L=1.0, n_mu=4, dt=dt, infinite_source=True)
        W, V = out[0][0][0], out[0][1][0]
        errs.append(abs(W - 0.5 * (1.0 + 0.5 * (1 - np.exp(-2.0)))))
        assert err < 1e-12
        A = np.array([[1 + dt, -dt], [-dt, 1 + dt]])
        x = np.array([0.0, su_olson.T_COLD ** 4])
        for _ in range(int(round(1.0 / dt))):
            x = np.linalg.solve(A, x + dt * np.array([1.0, 0.0]))
        assert np.allclose([W, V], x, rtol=1e-10)
    p = np.log(errs[0] / errs[1]) / np.log(2), np.log(errs[1] / errs[2]) / np.log(2)
    assert all(abs(q - 1) < 0.1 for q in p), p


def test_su_olson_space_convergence_and_energy():
    from sn.problems import su_olson
    res = []
    for N in (50, 100, 200):
        xc, out, err = su_olson.run([1.0], N=N, L=5.0, n_mu=8, dt=0.02)
        assert err < 1e-12
        res.append((xc, out[0][0]))
    fine = np.interp(res[0][0], res[2][0], res[2][1])
    mid = np.interp(res[0][0], res[1][0], res[1][1])
    assert np.max(np.abs(mid - fine)) < np.max(np.abs(res[0][1] - fine))
    assert np.all(res[2][1] >= 0)
