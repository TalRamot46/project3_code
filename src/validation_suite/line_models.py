"""Suite B models on the Au critical line gamma = 0 (m_f/m_s = eps constant in time).

    point(name)                      -> (omega, tau) of G1..G5
    SM(point, rho0)                  -> Shussman-Menahem patched solution (heat + PistonShock)
    rho0_for_eps(point, eps)         -> rho0 giving the S-M eps
    poc1(point, rho0)                -> POC-1 coupled solution (json-cached)
    lambda_law(point)                -> Lambda(t) = chi L1 (t/ns)^EX of the 1T heat profile
    poc3_ms(point, rho0, chi, times) -> POC-3 2T prediction of m_s(t) (Garnier universal tables)

Every model profile is self-similar on the line: m ~ t^a_m, p ~ t^a_p, u ~ t^a_u.
"""
from __future__ import annotations

import json
from fractions import Fraction as Fr
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

import vs_paths  # noqa: F401  (sys.path: src, src/theory_extensions)
import _paths  # noqa: F401    (theory_extensions aliases + scipy shims)
from vs_paths import RESULTS
from critical_line import AU, critical_omega, heat_exponents
from au_kwargs import au_heat_kwargs

NS = 1e-9
GAMMA = 1.25
OUT = RESULTS / "garnier_line"
TAU_G = Fr(10, 23)

POINTS = {   # name: (omega, tau) ; tau = tau_crit(omega)
    "G1": dict(omega=0.0, tau=None),
    "G2": dict(omega=0.15, tau=None),
    "G3": dict(omega=0.25, tau=None),
    "G4": dict(omega=0.375, tau=None),
    "G5": dict(omega=None, tau=0.0),
}


def tau_crit(omega: float) -> float:
    """critical_omega decreases from 100/199 (tau = 0) to 0 (tau = 10/23)"""
    if omega == 0.0:
        return float(TAU_G)
    f = lambda t: float(critical_omega(**AU, tau=t)) - omega
    return brentq(f, 0.0, float(TAU_G), xtol=1e-14)


@lru_cache(None)
def point(name: str):
    p = POINTS[name]
    if p["tau"] is None:
        om, tau = p["omega"], tau_crit(p["omega"])
    else:
        tau = p["tau"]
        om = float(critical_omega(**AU, tau=Fr(tau).limit_denominator(10**6)))
    ex = heat_exponents(**{k: float(v) for k, v in AU.items()}, tau=tau)
    return dict(name=name, omega=float(om), tau=float(tau), **{k: float(v) for k, v in ex.items()})


@lru_cache(None)
def heat(tau: float):
    from coupled_critical import heat_solve
    return heat_solve(au_heat_kwargs(tau=tau), 0.0)


class SM:
    """Shussman-Menahem: Menahem's heat wave patched to PistonShock at m_f (both at U_a = 0)."""

    def __init__(self, pname: str, rho0: float):
        from piston_shock import PistonShock
        self.P = point(pname)
        self.rho0 = rho0
        h = self.h = heat(self.P["tau"])
        self.ps = PistonShock(rho0=rho0, omega=self.P["omega"], p0=h.Pf * h.A**h.a3 * h.B**h.b3,
                              tau=h.c3, gamma=GAMMA)
        self.ps.find_xsi_s_bisect()

    def m_f(self, t):
        return float(self.h.ablated_mass(time=t))

    def m_s(self, t):
        return float(np.ravel(self.ps.shocked_mass(time=t))[0])

    @property
    def eps(self):
        return self.m_f(NS) / self.m_s(NS)

    def p_f(self, t):
        return float(self.h.Pf * self.h.p_scale(t))

    def profile(self, t, n=200):
        mf, ms = self.m_f(t), self.m_s(t)
        mh = np.linspace(mf * 1e-3, mf * (1 - 1e-9), n)
        ms_ = np.linspace(mf, ms * (1 - 1e-9), n)
        hp = self.h.solve(mass=mh, time=t)
        sp = self.ps.solve(mass=ms_, time=t)
        return dict(m=np.concatenate([mh, ms_]), p=np.concatenate([hp["pressure"], sp["pressure"]]),
                    u=np.concatenate([hp["velocity"], sp["velocity"]]),
                    rho=np.concatenate([hp["density"], sp["density"]]))


def rho0_for_eps(pname: str, eps: float) -> float:
    f = lambda lr: np.log(SM(pname, float(np.exp(lr))).eps / eps)
    lo, hi = np.log(1e-4), np.log(1e3)
    return float(np.exp(brentq(f, lo, hi, xtol=1e-6)))


def poc1_path(pname, rho0):
    return OUT / "models" / f"poc1_{pname}_rho{rho0:.6g}.json"


def poc1(pname: str, rho0: float, recompute=False) -> dict:
    """POC-1 coupled 1T solution at t = 1 ns (json cache)"""
    fn = poc1_path(pname, rho0)
    if fn.exists() and not recompute:
        return json.loads(fn.read_text())
    from coupled_critical import solve_coupled
    P = point(pname)
    kw = au_heat_kwargs(tau=P["tau"])
    h, r, sh, hist, omega = solve_coupled(kw, rho0=rho0, gamma=GAMMA, verbose=False)
    sol = r["sol"]
    m_f = float(h.ablated_mass(time=NS))
    m_grid = np.linspace(r["m_s"], m_f, 200)
    prof = sol.sol(m_grid)
    res = dict(point=P, rho0=rho0, omega=omega, m_f=m_f, m_s=float(r["m_s"]),
               p_plus=float(r["p"]), p_f_heat=float(r["p_heat"]), u_plus=float(r["u"]),
               U_a=float(hist[-1]["U_new"]), iterations=len(hist),
               shock_profile=dict(m=m_grid.tolist(), u=prof[0].tolist(), p=prof[1].tolist()))
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.write_text(json.dumps(res, indent=1))
    return res


def scale(P, t):
    """self-similar factors (mass, pressure) from 1 ns to t"""
    s = t / NS
    return s**P["a_m"], s**P["a_p"]


# ------------------------------------------------------------------ POC-3 (2T)
@lru_cache(None)
def lambda_law(pname: str):
    """Lambda = chi * L1 * (t/ns)^EX : median local t/t_eq of the 1T heat profile at chi = 1"""
    from poc3_lambda_map import profile_map
    P = point(pname)
    h = heat(P["tau"])
    med = [float(np.median(profile_map(h, t * NS)["t_teq"])) for t in (0.1, 1.0, 10.0)]
    EX = np.log(med[2] / med[0]) / np.log(100.0)
    return dict(L1=med[1], EX=float(EX))


@lru_cache(None)
def garnier_tables():
    U = json.loads((vs_paths.REPO / "results" / "theory_extensions" / "poc3" /
                    "universal_drive_garnier.json").read_text())
    T = U["table"]
    return np.array(T["Lambda"]), np.array(T["Psi"]), np.array(T["Phi"])


def tab(L, Y):
    Lc, _, _ = garnier_tables()
    return float(np.interp(np.log(L), np.log(Lc), Y, left=Y[0],
                           right=1.0 + (Y[-1] - 1.0) * Lc[-1] / max(L, Lc[-1])))


def poc3_ms(pname: str, rho0: float, chi: float | None, times, n_cells=3000) -> np.ndarray:
    """m_s(t) of the target hydro driven by the POC-1 coupled front (m_f, p+) times the universal
    2T boundary tables Psi(Lambda), Phi(Lambda) (trained at the Garnier point, chi = 1, 10).
    chi=None gives the 1T driven-target model (POC-1 boundary data)."""
    from target_hydro import TargetHydro, shock_mass
    P = point(pname)
    C = poc1(pname, rho0)
    _, PSI, PHI = garnier_tables()
    lam = lambda_law(pname)
    mf_c = lambda t: C["m_f"] * (t / NS)**P["a_m"]
    pp_c = lambda t: C["p_plus"] * (t / NS)**P["a_p"]
    if chi:
        Lam = lambda t: max(chi * lam["L1"] * (t / NS)**lam["EX"], 1e-12)
        psi = lambda t: tab(Lam(t), PSI)
        phi = lambda t: tab(Lam(t), PHI)
    else:
        psi = phi = lambda t: 1.0
    times = np.asarray(times)
    th = TargetHydro(rho0=rho0, omega=P["omega"], gamma=GAMMA, m_front=lambda t: mf_c(t) * psi(t),
                     p_front=lambda t, v, m: pp_c(t) * phi(t),
                     m_max=1.3 * C["m_s"] * (times.max() / NS)**P["a_m"], n_cells=n_cells, front="massless")
    snaps, _ = th.run(times, t_start=1e-14)
    out = []
    for s in snaps:
        M = s["M"]
        rho_init = np.diff(M) / np.diff(th.initial_position(M))
        v = s["v"]
        ri = rho_init if rho_init.size == v.size else np.full(v.size, rho0)
        # robust front (see sim_line.shock_front): the swallowing spike at the driven front can exceed
        # twice the post-shock compression, which fools the half-of-global-peak criterion
        from sim_line import shock_front
        out.append(shock_front(M[1:], 1.0 / v, ri))
    return np.array(out)


if __name__ == "__main__":
    for n in POINTS:
        P = point(n)
        print(n, {k: round(v, 5) if isinstance(v, float) else v for k, v in P.items()})
