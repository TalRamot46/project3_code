"""Install a high-precision separatrix table into a SubsonicHeatWave (and re-drive the shock of an AblationSolver).

The tables are made by test_misalignment/hiprec_separatrix.py (results/patching_poc/separatrix_<label>.npz): the
subsonic solution shot in 200-bit arithmetic, P_f bisected to ~1e-50 and xi_f refined to T(surface) = 1, so that the
profiles follow the exact solution down to xi ~ 1e-10 xi_f.  The exact surface is an isothermal free surface
(T -> 1; V ~ 1/xi, P ~ xi, U ~ ln xi exactly for mu = 0, about so otherwise): P(0) = 0, V(0) = inf, U(0) = -inf (the ablation surface x_b is at -infinity: the
isothermal rarefaction has no edge), while P U -> 0 and the surface flux S -> S0 stay finite.

    install(h, npz)                 # h: SubsonicHeatWave; replaces xi_f, P_f, S0, bath_B and the profiles
    redrive_shock(s)                # s: AblationSolver; rebuilds the shock with the new front pressure
"""
from __future__ import annotations

import types

import numpy as np
from scipy.interpolate import CubicSpline

ARAD_C = 4.0 * 5.670374419e-5           # a c = 4 sigma_SB  (Units.arad * Units.clight)


def surface_flux(h, d):
    """S0 = lim_{xi->0} S on the separatrix: Aitken extrapolation of S at y = 1e-5, 1e-6, 1e-7."""
    y = d["xi"] / d["xsi_f"]
    S = h.get_S(V=d["V"], Vp=d["Vp"], P=d["P"], Pp=d["Pp"])
    s = [float(np.interp(np.log(v), np.log(y), S)) for v in (1e-5, 1e-6, 1e-7)]
    den = (s[2] - s[1]) - (s[1] - s[0])
    return s[2] - (s[2] - s[1]) ** 2 / den if abs(den) > 1e-300 else s[2]


def install(h, npz):
    d = np.load(npz) if not isinstance(npz, dict) else npz
    h.xsi_f, h.Pf = float(d["xsi_f"]), float(d["Pf"])
    h.S0 = surface_flux(h, d)
    h.P0, h.V0, h.U0, h.T0 = 0.0, np.inf, -np.inf, 1.0
    h.Vp0 = h.Pp0 = np.nan
    h.xsi_min = 0.0
    h.bath_power = h.cS - 4.0 * h.tau
    h.bath_B = 2.0 * h.S0 * (h.A ** h.aS) * (h.B ** h.bS) / (ARAD_C * h.Tb ** 4)
    lx = np.log(d["xi"])
    spl = {"V": CubicSpline(lx, np.log(d["V"])), "P": CubicSpline(lx, np.log(d["P"])),
           "Vp": CubicSpline(lx, np.log(-d["Vp"])), "Pp": CubicSpline(lx, np.log(d["Pp"])),
           "U": CubicSpline(lx, d["U"])}
    xi_lo, xi_hi = float(d["xi"][0]) * (1 - 1e-12), float(d["xi"][-1])   # (round-off at y = y_end)

    def profiles(self, *, xsi_vec, xsi_f=None, Pf=None):
        xsi_vec = np.asarray(xsi_vec, float)
        out = {k: np.full(xsi_vec.size, np.nan) for k in ("V", "Vp", "P", "Pp", "U")}
        tab = (xsi_vec >= xi_lo) & (xsi_vec <= xi_hi)
        lv = np.log(xsi_vec[tab])
        out["V"][tab], out["P"][tab] = np.exp(spl["V"](lv)), np.exp(spl["P"](lv))
        out["Vp"][tab], out["Pp"][tab] = -np.exp(spl["Vp"](lv)), np.exp(spl["Pp"](lv))
        out["U"][tab] = spl["U"](lv)
        for i in np.flatnonzero(xsi_vec > xi_hi):
            if xsi_vec[i] < self.xsi_f:
                out["V"][i], out["Vp"][i], out["P"][i], out["Pp"][i], out["U"][i] = \
                    self.get_asymptotic_solution_near_front(xsi=xsi_vec[i])
            else:
                for k in out:
                    out[k][i] = np.inf
        out["T"] = self.get_T(V=out["V"], P=out["P"])
        out["S"] = self.get_S(V=out["V"], Vp=out["Vp"], P=out["P"], Pp=out["Pp"])
        ok = np.isfinite(out["V"])
        out.update(imin=int(np.argmax(ok)) if ok.any() else len(ok) - 1,
                   xsi_min=float(xsi_vec[ok][0]) if ok.any() else None, succ_all=bool(ok.all()), succ_most=True)
        return out

    h.get_self_similar_profiles = types.MethodType(profiles, h)
    h.separatrix = dict(xi_lo=xi_lo, xi_hi=xi_hi, Pf_str=str(d["Pf_str"]) if "Pf_str" in d else None)
    return h


def redrive_shock(s):
    """Rebuild s.shock_solver with the front pressure of the (new) heat solution: p0 = P_f A^a3 B^b3."""
    h, old = s.heat_solver, s.shock_solver
    p0s = h.Pf * (h.A ** h.a3) * (h.B ** h.b3)
    if abs(p0s / old.p0 - 1) < 1e-14:
        return s
    s.shock_solver = type(old)(rho0=old.rho0, omega=old.omega, p0=p0s, tau=h.c3, gamma=old.gamma)
    return s
