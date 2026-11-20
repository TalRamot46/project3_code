"""The per-step S_N kernel on a non-uniform 1-D slab (plan milestone S0).

Generalizes `sweep` and `transport_step` of the frozen src/sn/sn.py:
  * cell widths dx[i] instead of one global DX (Lagrangian meshes);
  * per-ordinate inflow on both faces, psi_left[m] (used for mu > 0) and
    psi_right[m] (mu < 0), with optional reflection, for reflecting walls and
    the 0-D problem.  The ordinates are swept mu < 0 first, so a left wall
    reflects the fresh outflow (exact within each sweep); a right wall reflects
    the previous iterate's, solved exactly for the pair when both walls reflect;
  * the coefficients come in as arrays (sig_t, scatter, emission), so the
    material model lives outside (src/imc/core/material.py, shared with IMC);
  * two spatial schemes: diamond difference with the set-to-zero fixup
    ("dd", as sn.py) and lumped linear discontinuous ("ld", plan S9).

Each step solves, by source iteration, the backward-Euler equation

    mu dpsi/dx + (sig_t + 1/(c dt)) psi = scatter phi + emission + psi^n/(c dt),

with phi = 0.5 sum_m w_m psi_m.  For the Fleck-Cummings step
sig_t = k_a + k_s, scatter = (1-f) k_a + k_s, emission = f k_a c a T^4.
The energy handed to the matter is taken from the last sweep,

    deposited = dt (sig_t phi - scatter phi_prev - emission)     [energy/volume],

which makes the global balance exact for any iteration tolerance
(derivation Theorem 2): sum dx (phi^{n+1}-phi^n)/c + sum dx deposited
= dt (J_in_left - J_out_left + J_in_right - J_out_right).

Units are the caller's (c is an argument): sn.py's cm/ns/MJ or rad_hydro_sim's CGS.
"""
from __future__ import annotations

import numpy as np
from numba import njit

PHI_FLOOR = 1.0e-3        # relative floor in the convergence test (as sn.py)


@njit(cache=True)
def scalar_flux(psi, w):
    """phi_i = 0.5 sum_m w_m psi[m, i] (= c E_r); psi (n_mu, N)."""
    phi = np.zeros(psi.shape[1])
    for m in range(psi.shape[0]):
        for i in range(psi.shape[1]):
            phi[i] += 0.5 * w[m] * psi[m, i]
    return phi


@njit(cache=True)
def scalar_flux_ld(psi, w):
    """Nodal phi (N, 2) from the LD psi (n_mu, N, 2)."""
    n_mu, N, _ = psi.shape
    phi = np.zeros((N, 2))
    for m in range(n_mu):
        for i in range(N):
            phi[i, 0] += 0.5 * w[m] * psi[m, i, 0]
            phi[i, 1] += 0.5 * w[m] * psi[m, i, 1]
    return phi


@njit(cache=True)
def sweep_dd(psi, rhs, mu, w, sig_eff, dx, psi_left, psi_right, fixup, out_left, out_right, J,
             reflect_left=False):
    """Diamond-difference sweep of every ordinate.

    Cell balance |mu| (psi_out - psi_in)/dx + sig_eff psi_cell = rhs, psi_cell =
    (psi_in + psi_out)/2.  With fixup, an outflow < 0 is set to 0 and the balance
    kept.  Fills out_left[m] (mu < 0) and out_right[m] (mu > 0) with the outgoing
    face values and J[0..N] with the net current 0.5 sum w mu psi_face.
    Returns the number of fixups.
    """
    n_mu, N = psi.shape
    nfix = 0
    for i in range(N + 1):
        J[i] = 0.0
    for m in range(n_mu):
        a = abs(mu[m])
        if mu[m] > 0.0:
            if reflect_left:             # mu < 0 were swept first: reflect their fresh outflow
                psi_left[m] = out_left[n_mu - 1 - m]
            face = psi_left[m]
            J[0] += 0.5 * w[m] * mu[m] * face
            for k in range(N):
                tm = 2.0 * a / dx[k]
                cell = (rhs[m, k] + tm * face) / (sig_eff[k] + tm)
                out = 2.0 * cell - face
                if fixup and out < 0.0:
                    cell = (rhs[m, k] + a * face / dx[k]) / sig_eff[k]
                    out = 0.0
                    nfix += 1
                psi[m, k] = cell
                face = out
                J[k + 1] += 0.5 * w[m] * mu[m] * face
            out_right[m] = face
        else:
            face = psi_right[m]
            J[N] += 0.5 * w[m] * mu[m] * face
            for j in range(N):
                k = N - 1 - j
                tm = 2.0 * a / dx[k]
                cell = (rhs[m, k] + tm * face) / (sig_eff[k] + tm)
                out = 2.0 * cell - face
                if fixup and out < 0.0:
                    cell = (rhs[m, k] + a * face / dx[k]) / sig_eff[k]
                    out = 0.0
                    nfix += 1
                psi[m, k] = cell
                face = out
                J[k] += 0.5 * w[m] * mu[m] * face
            out_left[m] = face
    return nfix


@njit(cache=True)
def sweep_ld(psi, rhs, mu, w, sig_eff, dx, psi_left, psi_right, out_left, out_right, J,
             reflect_left=False):
    """Lumped linear-discontinuous sweep; psi, rhs (n_mu, N, 2) hold the left/right
    nodal values in each cell.  For mu > 0, with h = dx, a = mu/2, s = sig h/2:

        (a + s) psi_L + a psi_R = h/2 Q_L + mu psi_in
        -a psi_L + (a + s) psi_R = h/2 Q_R,              psi_out = psi_R,

    mirrored for mu < 0.  Summing the two rows gives the exact cell balance with
    the cell average (psi_L + psi_R)/2.  Returns the number of negative nodes.
    """
    n_mu, N, _ = psi.shape
    nneg = 0
    for i in range(N + 1):
        J[i] = 0.0
    for m in range(n_mu):
        am = abs(mu[m])
        if mu[m] > 0.0:
            if reflect_left:
                psi_left[m] = out_left[n_mu - 1 - m]
            face = psi_left[m]
            J[0] += 0.5 * w[m] * mu[m] * face
            for k in range(N):
                h = dx[k]
                a = 0.5 * am
                s = 0.5 * sig_eff[k] * h
                bL = 0.5 * h * rhs[m, k, 0] + am * face
                bR = 0.5 * h * rhs[m, k, 1]
                det = (a + s) * (a + s) + a * a
                pL = ((a + s) * bL - a * bR) / det
                pR = ((a + s) * bR + a * bL) / det
                if pL < 0.0 or pR < 0.0:
                    nneg += 1
                psi[m, k, 0] = pL
                psi[m, k, 1] = pR
                face = pR
                J[k + 1] += 0.5 * w[m] * mu[m] * face
            out_right[m] = face
        else:
            face = psi_right[m]
            J[N] += 0.5 * w[m] * mu[m] * face
            for j in range(N):
                k = N - 1 - j
                h = dx[k]
                a = 0.5 * am
                s = 0.5 * sig_eff[k] * h
                bR = 0.5 * h * rhs[m, k, 1] + am * face
                bL = 0.5 * h * rhs[m, k, 0]
                det = (a + s) * (a + s) + a * a
                pR = ((a + s) * bR - a * bL) / det
                pL = ((a + s) * bL + a * bR) / det
                if pL < 0.0 or pR < 0.0:
                    nneg += 1
                psi[m, k, 0] = pL
                psi[m, k, 1] = pR
                face = pL
                J[k] += 0.5 * w[m] * mu[m] * face
            out_left[m] = face
    return nneg


@njit(cache=True)
def _reflect(dst, src, mu, positive):
    n = mu.size
    for m in range(n):
        if (mu[m] > 0.0) == positive:
            dst[m] = src[n - 1 - m]


@njit(cache=True)
def _transmission(mu_abs, sig_eff, dx, ld):
    """d(outflow)/d(inflow) of one ordinate across the slab (no fixup): the product of the
    cells' factors, (tm - s)/(tm + s) for DD and a|mu|/((a+s)^2 + a^2) for lumped LD."""
    A = 1.0
    for k in range(dx.size):
        if ld:
            a = 0.5 * mu_abs
            s = 0.5 * sig_eff[k] * dx[k]
            A *= a * mu_abs / ((a + s) * (a + s) + a * a)
        else:
            tm = 2.0 * mu_abs / dx[k]
            A *= (tm - sig_eff[k]) / (tm + sig_eff[k])
    return A


@njit(cache=True)
def _reflect_right(pr, pl, out_left, out_right, mu, sig_eff, dx, both, ld):
    """Right-wall inflow for the next sweep.

    Right wall only: psi_right(-mu) = out_right(mu), exact after one sweep (out_right
    does not depend on psi_right).  Both walls: the outflows are linear in the inflows,
    out_right = A pl + B, out_left = A pr + B' (A from _transmission), and the left
    inflow is the fresh reflection of out_left; solving the pair exactly,
    pr = (A B' + B) / (1 - A^2), removes the neutral DD face mode (a plain lag
    does not converge in thick cells).  The fixed point is the exact reflection.
    """
    n = mu.size
    for m in range(n):
        if mu[m] < 0.0:
            mp = n - 1 - m
            if not both:
                pr[m] = out_right[mp]
            else:
                A = _transmission(-mu[m], sig_eff, dx, ld)
                Bp = out_left[m] - A * pr[m]
                B = out_right[mp] - A * pl[mp]
                if A * A < 1.0:
                    pr[m] = max((A * Bp + B) / (1.0 - A * A), 0.0)
                else:
                    pr[m] = out_right[mp]


@njit(cache=True)
def _currents(mu, w, psi_left, psi_right, out_left, out_right):
    """(in_left, out_left, in_right, out_right) partial currents, all >= 0 for psi >= 0."""
    il = 0.0
    ol = 0.0
    ir = 0.0
    orr = 0.0
    for m in range(mu.size):
        if mu[m] > 0.0:
            il += 0.5 * w[m] * mu[m] * psi_left[m]
            orr += 0.5 * w[m] * mu[m] * out_right[m]
        else:
            ir += 0.5 * w[m] * (-mu[m]) * psi_right[m]
            ol += 0.5 * w[m] * (-mu[m]) * out_left[m]
    return il, ol, ir, orr


@njit(cache=True)
def transport_step_dd(psi, sig_t, scatter, emission, dt, dx, psi_left, psi_right,
                      reflect_left, reflect_right, mu, w, c, tol, max_iters, fixup):
    """One backward-Euler DD step by source iteration; psi (n_mu, N) is updated in place.

    Returns (deposited [energy/volume], currents (in_l, out_l, in_r, out_r),
    sweeps, fixups in the last sweep, J (N+1) net face currents, psi at face 0 (n_mu)).
    """
    n_mu, N = psi.shape
    inv_c_dt = 1.0 / (c * dt)
    sig_eff = sig_t + inv_c_dt
    psi_old = psi.copy()
    rhs = np.empty_like(psi)
    pl = psi_left.copy()
    pr = psi_right.copy()
    out_left = np.zeros(n_mu)
    out_right = np.zeros(n_mu)
    for m in range(n_mu):            # first guess for reflected inflow: the census at the walls
        out_left[m] = psi_old[m, 0]
        out_right[m] = psi_old[m, N - 1]
        if reflect_right and mu[m] < 0.0:
            pr[m] = psi_old[n_mu - 1 - m, N - 1]
    J = np.zeros(N + 1)
    phi = scalar_flux(psi, w)
    phi_prev = phi
    sweeps = 0
    nfix = 0
    il = 0.0
    ol = 0.0
    ir = 0.0
    orr = 0.0
    for it in range(max_iters):
        phi_prev = phi
        if reflect_right and it > 0:
            _reflect_right(pr, pl, out_left, out_right, mu, sig_eff, dx, reflect_left, False)
        for m in range(n_mu):
            for i in range(N):
                rhs[m, i] = scatter[i] * phi_prev[i] + emission[i] + psi_old[m, i] * inv_c_dt
        nfix = sweep_dd(psi, rhs, mu, w, sig_eff, dx, pl, pr, fixup, out_left, out_right, J, reflect_left)
        il, ol, ir, orr = _currents(mu, w, pl, pr, out_left, out_right)
        phi = scalar_flux(psi, w)
        sweeps = it + 1
        floor = PHI_FLOOR * phi.max() + 1.0e-300
        if np.max(np.abs(phi - phi_prev) / (phi + floor)) < tol:
            break
    deposited = dt * (sig_t * phi - scatter * phi_prev - emission)
    face0 = np.empty(n_mu)
    for m in range(n_mu):
        face0[m] = pl[m] if mu[m] > 0.0 else out_left[m]
    return deposited, (il, ol, ir, orr), sweeps, nfix, J, face0


@njit(cache=True)
def transport_step_ld(psi, sig_t, scatter, emission, dt, dx, psi_left, psi_right,
                      reflect_left, reflect_right, mu, w, c, tol, max_iters):
    """As transport_step_dd for the lumped LD scheme; psi (n_mu, N, 2).

    Coefficients are cell constants; the scattering and census sources are nodal.
    """
    n_mu, N, _ = psi.shape
    inv_c_dt = 1.0 / (c * dt)
    sig_eff = sig_t + inv_c_dt
    psi_old = psi.copy()
    rhs = np.empty_like(psi)
    pl = psi_left.copy()
    pr = psi_right.copy()
    out_left = np.zeros(n_mu)
    out_right = np.zeros(n_mu)
    for m in range(n_mu):
        out_left[m] = psi_old[m, 0, 0]
        out_right[m] = psi_old[m, N - 1, 1]
        if reflect_right and mu[m] < 0.0:
            pr[m] = psi_old[n_mu - 1 - m, N - 1, 1]
    J = np.zeros(N + 1)
    phin = scalar_flux_ld(psi, w)
    phin_prev = phin
    sweeps = 0
    nneg = 0
    il = 0.0
    ol = 0.0
    ir = 0.0
    orr = 0.0
    for it in range(max_iters):
        phin_prev = phin
        if reflect_right and it > 0:
            _reflect_right(pr, pl, out_left, out_right, mu, sig_eff, dx, reflect_left, True)
        for m in range(n_mu):
            for i in range(N):
                for q in range(2):
                    rhs[m, i, q] = scatter[i] * phin_prev[i, q] + emission[i] + psi_old[m, i, q] * inv_c_dt
        nneg = sweep_ld(psi, rhs, mu, w, sig_eff, dx, pl, pr, out_left, out_right, J, reflect_left)
        il, ol, ir, orr = _currents(mu, w, pl, pr, out_left, out_right)
        phin = scalar_flux_ld(psi, w)
        sweeps = it + 1
        phic = 0.5 * (phin[:, 0] + phin[:, 1])
        phic_prev = 0.5 * (phin_prev[:, 0] + phin_prev[:, 1])
        floor = PHI_FLOOR * phic.max() + 1.0e-300
        if np.max(np.abs(phic - phic_prev) / (np.abs(phic) + floor)) < tol:
            break
    phic = 0.5 * (phin[:, 0] + phin[:, 1])
    phic_prev = 0.5 * (phin_prev[:, 0] + phin_prev[:, 1])
    deposited = dt * (sig_t * phic - scatter * phic_prev - emission)
    face0 = np.empty(n_mu)
    for m in range(n_mu):
        face0[m] = pl[m] if mu[m] > 0.0 else out_left[m]
    return deposited, (il, ol, ir, orr), sweeps, nneg, J, face0


def cell_average(psi):
    """Cell-average psi (n_mu, N) for either scheme."""
    return psi if psi.ndim == 2 else 0.5 * (psi[..., 0] + psi[..., 1])


def transport_step(psi, sig_t, scatter, emission, dt, dx, psi_left, psi_right, mu, w, c,
                   tol=1e-10, max_iters=1000, reflect_left=False, reflect_right=False,
                   scheme="dd", fixup=True):
    """Dispatch on the scheme (psi.ndim must match: 2 for "dd", 3 for "ld")."""
    args = (np.ascontiguousarray(sig_t, dtype=np.float64), np.ascontiguousarray(scatter, dtype=np.float64),
            np.ascontiguousarray(emission, dtype=np.float64), float(dt),
            np.ascontiguousarray(dx, dtype=np.float64),
            np.ascontiguousarray(psi_left, dtype=np.float64), np.ascontiguousarray(psi_right, dtype=np.float64),
            bool(reflect_left), bool(reflect_right), mu, w, float(c), float(tol), int(max_iters))
    if scheme == "dd":
        return transport_step_dd(psi, *args, bool(fixup))
    if scheme == "ld":
        return transport_step_ld(psi, *args)
    raise ValueError("scheme must be 'dd' or 'ld'")
