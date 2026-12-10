"""Fits of the subsonic profiles in the surface layer y = m/m_f in [Y_MIN, YC] (default 1e-6 ... 0.05).

Near the ablation surface the exact solution is an isothermal rarefaction into vacuum: V -> inf (about as 1/y),
P -> 0 (about as y), U -> -inf (logarithmically for mu = 0) and T -> 1.  The outer family (subfit.py) cannot follow
this, so the layer gets its own fits, polynomials in ell = ln(y/YC):

    V, P, T :  F(y) = F_out(YC) * exp( c_1 ell + c_2 ell^2 + ... + c_K ell^K )
    U       :  U(y) = U_out(YC) + c_1 ell + c_2 ell^2 + ... + c_K ell^K

The constant term is the outer fit at y = YC, so the two pieces join continuously.  K is the smallest degree (2..5)
whose maximal relative error on [Y_MIN, YC] is below `tol`.
"""
import numpy as np
from scipy.optimize import least_squares

Y_MIN = 1e-6


def ev(p, y):
    ell = np.log(np.asarray(y, float) / p["yc"])
    s = sum(c * ell ** (k + 1) for k, c in enumerate(p["c"]))
    return p["F0"] * np.exp(s) if p["kind"] == "log" else p["F0"] + s


def fit(y, F, F0, yc, kind, tol=2e-3, degrees=(2, 3, 4, 5)):
    """F on y in [Y_MIN, yc]; F0 = outer fit at yc (fixed constant term)."""
    ell = np.log(y / yc)
    best = None
    for K in degrees:
        M = np.stack([ell ** (k + 1) for k in range(K)], 1)
        if kind == "log":
            b = np.log(F / F0)
            c = np.linalg.lstsq(M, b, rcond=None)[0]
            c = least_squares(lambda s: np.exp(M @ s - b) - 1, c).x
        else:
            b = F - F0
            c = np.linalg.lstsq(M / np.abs(F)[:, None], b / np.abs(F), rcond=None)[0]
            c = least_squares(lambda s: (F0 + M @ s) / F - 1, c).x
        p = dict(kind=kind, F0=float(F0), yc=float(yc), c=[float(v) for v in c], K=K, y_min=float(y.min()))
        err = np.abs(ev(p, y) / F - 1)
        p.update(max_err=float(err.max()), avg_err=float(err.mean()))
        if best is None or p["max_err"] < best["max_err"]:
            best = p
        if p["max_err"] < tol:
            return p
    return best
