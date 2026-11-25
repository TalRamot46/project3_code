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
    """for each Q_cut: (mass coordinate, pressure) of the first cell past back*m_heat with |Q| < Q_cut and T_m < T_m(0)/2."""
    mc = m_edges - 0.5 * np.diff(m_edges, prepend=0.0)
    Q = heating_number(t, T_m, T_r, rho, case)
    out = []
    if not np.isfinite(m_heat):
        return [(np.nan, np.nan)] * len(q_cuts)
    j0 = int(np.searchsorted(mc, back * m_heat))
    for qc in q_cuts:
        k = np.flatnonzero((np.abs(Q[j0:]) < qc) & (T_m[j0:] < 0.5 * T_m[0]))
        if k.size:
            i = j0 + int(k[0]); out.append((float(mc[i]), float(p[i])))
        else:
            out.append((np.nan, np.nan))
    return out
