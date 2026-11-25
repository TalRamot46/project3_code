"""POC-1: the coupled (un-patched) ablation + shock solution on the critical line gamma = 0.

Heat region (0 < m < m_f): Menahem's SubsonicHeatWave in the *lab* frame. The front moves with u_f ~ t^c2,
so the region feels the body force -du_f/dt. In Menahem's differentiated momentum equation the constant
drops out of P'' and survives only in the front initial condition P'(xi_f) -> P'(xi_f) - c2*U_a.

Front (m = m_f, swallowing mass at rate mdot_f): heat side has V = 0 (rigid-wall asymptotics), shock side
V+ finite. Jump conditions (mass, momentum):  u- = u+ + mdot_f V+,   p- = p+ + mdot_f^2 V+.

Shocked region (m_f < m < m_s): adiabatic, globally self-similar; entropy A = p V^gamma = A_s (m/m_s)^kA.
Integrated from the strong-shock Hugoniot at m_s inward to m_f; m_s is shot so that p(m_f-) = p_f(heat).

Fixed point in U_a (u_f in heat units). U_a = 0 and piston at m = 0 is Menahem's patched solution.
"""
import _paths  # noqa
import time as _time
import numpy as np, scipy.integrate, scipy.optimize, logging
logging.getLogger("SubsonicHeatWave").setLevel(logging.WARNING)
logging.getLogger("PistonShock").setLevel(logging.WARNING)
logging.getLogger("AblationSolver").setLevel(logging.WARNING)
from subsonic_heat_wave import SubsonicHeatWave
from critical_line import critical_omega, heat_exponents

NS = 1e-9


class MovingFrontHeatWave(SubsonicHeatWave):
    """SubsonicHeatWave whose front moves with lab velocity U_a * A^a2 B^b2 t^c2."""
    U_a = 0.0

    def get_asymptotic_solution_near_front(self, *, xsi, xsi_f=None, Pf=None):
        V, Vp, P, Pp, U = super().get_asymptotic_solution_near_front(xsi=xsi, xsi_f=xsi_f, Pf=Pf)
        return [V, Vp, P, Pp - self.c2 * self.U_a, U + self.U_a]

    def get_position_self_similar_factor(self, *, xsi, V, U):
        # positions are measured from the front, so they use the velocity relative to it
        return super().get_position_self_similar_factor(xsi=xsi, V=V, U=U - self.U_a)

    def u_scale(self, t): return self.A ** self.a2 * self.B ** self.b2 * t ** self.c2
    def p_scale(self, t): return self.A ** self.a3 * self.B ** self.b3 * t ** self.c3


def heat_solve(kw, U_a, Pf_guess=None):
    import subsonic_heat_wave as shw
    # P(0) never reaches 0 exactly (surface regularisation, fitting finding 2); 1e-2 of the default is too strict
    shw.NumericalParameters.P0_err_fatal = 2e-2
    if Pf_guess is not None:
        shw.NumericalParameters.Pf_initial_guess = Pf_guess
    h = MovingFrontHeatWave(**kw)
    h.U_a = U_a
    h.plot_profiles = lambda *a, **k: None          # the base class plots then sys.exit()s on failure
    try:
        return h.find_xsi_f()
    except SystemExit:
        raise RuntimeError(f"heat solve failed at U_a={U_a}: P0={h.P0}, T0={h.T0}")


class CriticalShock:
    """Adiabatic shocked slab between a front at m_f (moving, swallowing) and a strong shock at m_s."""

    def __init__(self, *, rho0, omega, gamma, ex):
        self.v0, self.omega, self.g = 1. / rho0, omega, gamma
        self.am, self.aV, self.au, self.ap = (float(ex[k]) for k in ("a_m", "a_V", "a_u", "a_p"))
        self.kA = (self.ap + self.g * self.aV) / self.am

    def V0(self, m):  # initial specific volume at Lagrangian mass m (PistonShock convention)
        w = self.omega
        return (self.v0 * ((1 - w) * m) ** w) ** (1 / (1 - w))

    def integrate(self, m_s, m_f, t, dense=False):
        g, am, aV, au, kA = self.g, self.am, self.aV, self.au, self.kA
        j = am * m_s / t
        V0 = self.V0(m_s); V1 = V0 * (g - 1) / (g + 1)
        u1, p1 = j * (V0 - V1), j * j * (V0 - V1)
        A_s = p1 * V1 ** g

        def rhs(m, y):
            u, p = y
            V = (A_s * (m / m_s) ** kA / p) ** (1 / g)
            D = 1 - am * am * m * m * V / (g * p * t * t)
            pp = (-au * u / t + am * m / t ** 2 * (aV * V - am * V * kA / g)) / D
            Vp = V * (kA / m - pp / p) / g
            up = (aV * V - am * m * Vp) / t
            return [up, pp]

        sol = scipy.integrate.solve_ivp(rhs, (m_s, m_f), [u1, p1], method="DOP853", rtol=1e-11, atol=1e-30,
                                        dense_output=dense)
        u, p = sol.y[:, -1]
        V = (A_s * (m_f / m_s) ** kA / p) ** (1 / g)
        return dict(u=u, p=p, V=V, sol=sol, A_s=A_s, V1=V1, u1=u1, p1=p1, ok=sol.success)

    def shoot(self, *, p_heat, m_f, t):
        """m_s such that p(m_f-) = p+ + mdot_f^2 V+ equals the heat-side front pressure."""
        mdf = self.am * m_f / t

        def res(lms):
            r = self.integrate(np.exp(lms), m_f, t)
            return (r["p"] + mdf ** 2 * r["V"]) / p_heat - 1

        lo = np.log(m_f * 1.0001); hi = lo + 0.5
        while res(hi) < 0: hi += 0.5
        lms = scipy.optimize.brentq(res, lo, hi, xtol=1e-14, rtol=1e-13)
        r = self.integrate(np.exp(lms), m_f, t, dense=True)
        r.update(m_s=np.exp(lms), u_heat=r["u"] + mdf * r["V"], p_heat=r["p"] + mdf ** 2 * r["V"], mdot_f=mdf)
        return r


def solve_coupled(kw, *, rho0, gamma, t=NS, tol=1e-5, maxit=12, verbose=True):
    """Fixed point U_a -> heat(U_a) -> shock -> U_a. Returns heat solver, shock result, history."""
    tau = kw["tau"]
    ex = heat_exponents(kw["alpha"], kw["beta"], kw["lambdap"], kw["mu"], tau)
    omega = float(critical_omega(kw["alpha"], kw["beta"], kw["lambdap"], kw["mu"], tau))
    sh = CriticalShock(rho0=rho0, omega=omega, gamma=gamma, ex=ex)
    U_a, hist = 0.0, []
    for it in range(maxit):
        t0 = _time.time()
        h = heat_solve(kw, U_a, Pf_guess=hist[-1]['Pf'] if hist else None)
        m_f = h.ablated_mass(time=t); p_heat = h.Pf * h.p_scale(t)
        r = sh.shoot(p_heat=p_heat, m_f=m_f, t=t)
        U_new = r["u_heat"] / h.u_scale(t)
        hist.append(dict(it=it, U_a=U_a, U_new=U_new, Pf=h.Pf, xsi_f=h.xsi_f, m_f=m_f, m_s=r["m_s"], secs=_time.time() - t0))
        if verbose:
            print(f"  it {it}: U_a={U_a:.8g} -> {U_new:.8g}  Pf={h.Pf:.8g} xsi_f={h.xsi_f:.8g}  eps={m_f / r['m_s']:.5g}  ({hist[-1]['secs']:.1f}s)", flush=True)
        if abs(U_new - U_a) < tol * max(1.0, abs(U_new)):
            break
        U_a = U_new
    return h, r, sh, hist, omega
