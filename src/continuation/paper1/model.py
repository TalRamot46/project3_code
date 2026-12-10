"""Paper I, the semi-analytic side: the patched (S-M) solution and the first-order generalized model.

Read top to bottom; each function is one step of the paper.

 1. load_test        the S-M ingredients of a benchmark: the heat wave (ablated region, 0 < m < m_f) and the
                     piston shock (shocked region, piston at m = 0, cut at m_f).                  [Paper I Sec. II]
 2. constants        the exponents and first-order numbers: gamma = d ln eps/d ln t, a_up (front acceleration
                     exponent, = c_u), dPf/dg (response of the ablation pressure to the front-frame body force),
                     and the closed-form estimates Pi - 1 and the reliability criterion.  [Sec. IV C, V B, VI B]
 3. front_drive      the pressure applied to the target at the moving front: rigid (S-M), first order (f1), or
                     first order minus the swallowing jump mdot_f^2 V+ (the Paper I model).    [Eq. (pb)]
 4. model_shock_mass the target integrated exactly by 1-D Lagrangian hydro, driven at m_f(t); returns m_s(t).
                                                                                                [Sec. V D]
The heavy lifting is in the theory-extension modules this imports (unchanged):
  theory_extensions/coupled_critical.py  heat_solve: Menahem's SubsonicHeatWave (U_a = 0 is S-M's heat wave)
  theory_extensions/heat_first_order.py  HeatODE.solve_first_order: the linear first-order ODE, Eqs. (first)
  theory_extensions/target_hydro.py      TargetHydro: the exact target hydro; shock_mass: the shock locator
  menahem_new/piston_shock.py            PistonShock: S-M's shocked region
"""
import sys
import pickle
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "theory_extensions"))
import _paths  # noqa: E402,F401   (sys.path + project3_code alias, as every theory_extensions script)
import numpy as np  # noqa: E402

from config import TESTS, MODEL, SOLVERS  # noqa: E402

NS = 1e-9


@dataclass
class Bench:
    """One benchmark: S-M heat wave h, its first-order ODE, S-M piston shock ps, target (rho0, omega, gamma)."""
    test: str
    h: object
    ode: object
    ps: object
    rho0: float
    omega: float
    gamma_gas: float
    kw: dict


# --------------------------------------------------------------------------- 1. the S-M ingredients
def load_test(test):
    """Rebuild the S-M solution of `test` from the first paper's pickled solver.

    The heat wave is re-solved from its parameters (U_a = 0: a front at rest in the heat frame, i.e. S-M);
    the piston shock is re-shot for p0 = the heat wave's ablation-pressure coefficient.  For Cu (Test 5) the
    bisection of PistonShock hits its origin guard; the pickled shock (same p0 to 1e-4) is used instead.
    """
    from coupled_critical import heat_solve
    from heat_first_order import HeatODE
    from piston_shock import PistonShock

    s = pickle.load(open(SOLVERS / f"solver_{TESTS[test]['label']}.pkl", "rb"))
    hs, sh = s.heat_solver, s.shock_solver
    kw = dict(Tb=hs.Tb, tau=hs.tau, g=hs.g, alpha=hs.alpha, lambdap=hs.lambdap, f=hs.f, beta=hs.beta,
              mu=hs.mu, gamma=hs.gamma)
    h = heat_solve(kw, 0.0)
    p0 = h.Pf * h.A ** h.a3 * h.B ** h.b3                  # p_f(t) = p0 t^a_p  (the S-M drive of the shock)
    try:
        ps = PistonShock(rho0=sh.rho0, omega=sh.omega, p0=p0, tau=h.c3, gamma=hs.gamma)
        ps.find_xsi_s_bisect()
    except AssertionError:
        ps = sh
    return Bench(test, h, HeatODE(h), ps, float(sh.rho0), float(sh.omega), float(hs.gamma), kw)


def m_f(b, t):
    """Heat-front (ablated) mass of the S-M solution [g/cm^2]."""
    return float(b.h.ablated_mass(time=t))


def m_s_patched(b, t):
    """Shock mass of the S-M (patched) solution [g/cm^2]."""
    return float(np.ravel(b.ps.shocked_mass(time=t))[0])


def p_f(b, t):
    """S-M ablation pressure at the front [erg/cm^3]."""
    return b.h.Pf * b.h.p_scale(t)


# --------------------------------------------------------------------------- 2. exponents and first order
def constants(b, t_ns=2.0):
    """The numbers of Paper I Table II (and of the criterion, Sec. VI B) for benchmark b at t_ns.

    a_up  = (a_p + omega)/(2 - omega)       piston (front) velocity exponent; u_f ~ t^a_up      [Eq. (a_up)]
    gamma = a_up - a_u  (= a_m - a_ms)      eps = m_f/m_s ~ t^gamma                              [Eq. (gamma)]
    g(t)  = a_up u_p(t) / u-scale(t)        the front-frame body force in heat units (~ t^gamma)
    dPf/dg                                  first-order shift of the dimensionless ablation pressure per unit g
    Pi - 1 ~ -a_up eps/(1 + a_p)            pressure step of the patched solution at the cut     [Eq. (Pi)]
    criterion = (1-w)/(2-w) |a_up| eps/(1+a_p)   expected relative error of the patched m_s       [Eq. (criterion)]
    """
    h, w = b.h, b.omega
    a_up = (h.c3 + w) / (2 - w)
    gamma = a_up - h.c2
    f1 = b.ode.solve_first_order(gamma)
    t = t_ns * NS
    g = a_up * b.ps.piston_velocity(time=t) / h.u_scale(t)
    eps = m_f(b, t) / m_s_patched(b, t)
    return dict(test=b.test, omega=w, gamma=gamma, a_up=a_up, a_u=h.c2, a_m=-h.c, a_p=h.c3,
                dPf_dg=float(f1["dPf"]), dxif_dg=float(f1["dxi_f"]), Pf=float(h.Pf), xi_f=float(h.xsi_f),
                t_ns=t_ns, g=float(g), eps=eps, dpf_over_pf=float(g * f1["dPf"] / h.Pf),
                Pi_minus_1=-a_up * eps / (1 + h.c3),
                criterion=(1 - w) / (2 - w) * abs(a_up) * eps / (1 + h.c3))


# --------------------------------------------------------------------------- 3. the front drive
def front_drive(b, kind, c=None):
    """p_front(t, V_front, m_front) applied to the target at m_f(t).

    rigid   : p_f(t)                                       (S-M ablation pressure; the old fix-B closure)
    f1      : p_f(t) [1 + g(t) dPf/dg / Pf]                (the ablated region's first-order response)
    f1+jump : p_f(t) [1 + g(t) dPf/dg / Pf] - mdot_f^2 V+  (plus the swallowing-front jump, Paper I model)
    V+ is the target's own specific volume at the front, supplied by TargetHydro at every step;
    mdot_f = a_m m_f / t because m_f ~ t^a_m.
    """
    c = c or constants(b)
    rel = c["dPf_dg"] / c["Pf"]
    g = lambda t: c["a_up"] * b.ps.piston_velocity(time=t) / b.h.u_scale(t)
    pf = lambda t: p_f(b, t)
    if kind == "rigid":
        return lambda t, v, m: pf(t)
    if kind == "f1":
        return lambda t, v, m: pf(t) * (1 + g(t) * rel)
    if kind == "f1+jump":
        return lambda t, v, m: pf(t) * (1 + g(t) * rel) - (c["a_m"] * m / t) ** 2 * v
    raise ValueError(kind)


# --------------------------------------------------------------------------- 4. the target
def model_shock_mass(b, times_ns, kind="f1+jump", n_cells=None, c=None, mesh=None):
    """Shock mass m_s(t) of the target driven at the moving front by `kind` [g/cm^2, one per time].

    mesh="single":   one run through all times, uniform cells up to m_max_factor x m_s(last time)  (the paper)
    mesh="per_time": one run per time, each mesh sized for its own time (converged at every time)
    """
    from target_hydro import TargetHydro, shock_mass

    n_cells = n_cells or MODEL["n_cells"]
    mesh = mesh or MODEL["mesh"]
    times = np.asarray(times_ns, float) * NS

    def one(ts):
        th = TargetHydro(rho0=b.rho0, omega=b.omega, gamma=b.gamma_gas, m_front=lambda t: m_f(b, t),
                         p_front=front_drive(b, kind, c), m_max=MODEL["m_max_factor"] * m_s_patched(b, ts[-1]),
                         n_cells=n_cells, front="massless", cfl=MODEL["cfl"], q_quad=MODEL["q_quad"],
                         q_lin=MODEL["q_lin"])
        snaps, _ = th.run(ts)
        res = []
        for s in snaps:
            rho_init = np.diff(s["M"]) / np.diff(th.initial_position(s["M"]))
            res.append(float(shock_mass(s["M"], s["v"], rho_init)))
        return res

    if mesh == "single":
        return one(times)
    if mesh == "per_time":
        return [one(np.array([t]))[0] for t in times]
    raise ValueError(mesh)
