"""The start of the adiabatic target: where radiative heating ends.

Local heating number Q = t * chi c kappa_P (a T_r^4 - a T_m^4) / e  (per unit mass; kappa_P = rho^lambda/(g T_m^alpha),
e = f T_m^beta rho^-mu, the code's own opacity and EOS).  Q is the physical heating rate in units of e/t, so it does
not depend on chi in the 1T limit.  The marker is the first cell beyond the matter-temperature heat front where
Q < Q_cut; the region beyond it is adiabatic (pure hydro), whatever the target's density profile."""
import numpy as np
A_RAD, C_LIGHT = 7.5646e-15, 2.99792458e10
Q_CUTS = (0.003, 0.01, 0.03)


def heating_number(t, T_m, T_r, rho, case):
    kP = rho ** case.lambda_ / (case.g_Kelvin * np.maximum(T_m, 1.0) ** case.alpha)
    e = case.f_Kelvin * np.maximum(T_m, 1.0) ** case.beta_Rosen * rho ** (-case.mu)
    return t * case.chi * C_LIGHT * kP * A_RAD * (T_r ** 4 - T_m ** 4) / e


def markers(t, m_edges, T_m, T_r, rho, p, case, m_heat, q_cuts=Q_CUTS, back=0.7):
    """for each Q_cut: (mass coordinate, pressure) of the first cell past back*m_heat with |Q| < Q_cut and T_m < T_r(0)/2."""
    mc = m_edges - 0.5 * np.diff(m_edges, prepend=0.0)
    Q = heating_number(t, T_m, T_r, rho, case)
    out = []
    if not np.isfinite(m_heat):
        return [(np.nan, np.nan)] * len(q_cuts)
    j0 = int(np.searchsorted(mc, back * m_heat))
    for qc in q_cuts:
        k = np.flatnonzero((np.abs(Q[j0:]) < qc) & (T_m[j0:] < 0.5 * T_r[0]))
        if k.size:
            i = j0 + int(k[0]); out.append((float(mc[i]), float(p[i])))
        else:
            out.append((np.nan, np.nan))
    return out


A_K = 7.5646e-15
F_CUTS = (3e-4, 1e-3, 3e-3)


def flux_markers(m_edges, T_m, T_r, rho, p, case, m_heat, f_cuts=F_CUTS, back=0.7):
    """Integral criterion: the first cell face past back*m_heat where the radiative flux F (diffusion, the code's
    Rosseland law) has fallen below f_cut * F(surface), with T_m < T_r(0)/2.  Beyond it the target receives less than
    f_cut of the drive's heating, so it is adiabatic by construction (unlike the local, noisy Q)."""
    if not np.isfinite(m_heat):
        return [(np.nan, np.nan)] * len(f_cuts)
    dm = np.diff(m_edges, prepend=0.0); dx = dm / rho; xc = np.cumsum(dx) - 0.5 * dx
    sig = rho ** (1 + case.lambda_) / (case.g_Kelvin * np.maximum(T_m, 1.0) ** case.alpha)
    F = -(C_LIGHT / 3) / (0.5 * (sig[1:] + sig[:-1])) * np.diff(A_K * T_r ** 4) / np.diff(xc)   # at faces m_edges[:-1]
    F0 = max(abs(F[0]), 1e-300); mf = m_edges[:-1]
    j0 = int(np.searchsorted(mf, back * m_heat)); out = []
    for fc in f_cuts:
        k = np.flatnonzero((np.abs(F[j0:]) < fc * F0) & (T_m[j0:-1] < 0.5 * T_r[0]))
        if k.size:
            i = j0 + int(k[0]); out.append((float(mf[i]), float(0.5 * (p[i] + p[i + 1]))))
        else:
            out.append((np.nan, np.nan))
    return out
