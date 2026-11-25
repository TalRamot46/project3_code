"""POC-2, heat side: the O(eps) response of the subsonic heat wave to the front-frame body force, off the critical line.

Menahem's similarity variables (V, U, P, S)(xi), xi = m A^a B^b t^c. With D_a f = a f + c xi f':
  mass    D_c1 V = U'
  momentum D_c2 U = -P' (- g(t) in the front frame)
  energy  (1/r) D_{c1+c3}(P V) + P D_c1 V = -S'
  flux    S = -P^{n-1} V^q (V P' + k P V')
The front moves with u_f(t) = U_p t^{c_u}; in the front frame the plasma feels g(t) = c_u u_f/(t^{c2} u-scale) ~ t^gamma with
gamma = c_u - c2 (= the exponent of eps).  Expanding f = f0(xi) + g(t) f1(xi), every D_a acting on f1 becomes D_{a+gamma}.
f1 = particular (source 1) + dxi_f * h_xi + dPf * h_P, with dxi_f, dPf fixed by P(0) = 0 and T(0) = T_s at first order.
On the critical line (gamma = 0) this must reproduce dPf/dg of the nonlinear POC-1 solver.
"""
import _paths  # noqa
import numpy as np, scipy.integrate, logging
logging.getLogger("SubsonicHeatWave").setLevel(logging.WARNING)
from subsonic_heat_wave import SubsonicHeatWave

EPS_FRONT = 1e-6


class HeatODE:
    def __init__(self, h: SubsonicHeatWave):
        self.h = h
        self.c, self.c1, self.c2, self.c3 = h.c, h.c1, h.c2, h.c3
        self.n, self.k, self.q, self.r, self.mu, self.beta = h.n, h.k, h.q, h.r, h.mu, h.beta
        # Menahem integrates the differentiated momentum equation from front data that leave
        # P' + c2 U + c xi U' = K (~1e-3, a tiny self-similar body force).  Keeping K reproduces his f0 exactly.
        xs, iv = h.get_initial_values(xsi_f=h.xsi_f, Pf=h.Pf)
        V, Vp, P, Pp, U = iv
        self.K = Pp + self.c2 * U + self.c * xs * (self.c * xs * Vp + self.c1 * V)

    # ---------------- zeroth order, first-order system in y = (V, U, P, S)
    def d0(self, xi, y):
        c, c1, c2, c3, n, k, q, r = self.c, self.c1, self.c2, self.c3, self.n, self.k, self.q, self.r
        V, U, P, S = y
        Phi = -S * P ** (1 - n) * V ** (-q)
        Vp = (Phi + V * (c2 * U + c * c1 * xi * V - self.K)) / (k * P - c * c * xi * xi * V)
        Up = c1 * V + c * xi * Vp
        Pp = self.K - c2 * U - c * xi * Up
        Sp = -((c1 + c3) * P * V + c * xi * (Pp * V + P * Vp)) / r - P * (c1 * V + c * xi * Vp)
        return np.array([Vp, Up, Pp, Sp])

    def front_state(self, xi_f, Pf):
        xs = xi_f * (1 - EPS_FRONT)
        V, Vp, P, Pp, U = self.h.get_asymptotic_solution_near_front(xsi=xs, xsi_f=xi_f, Pf=Pf)
        S = self.h.get_S(V=V, Vp=Vp, P=P, Pp=Pp)
        return xs, np.array([V, U, P, S])

    # ---------------- first order
    flux_src = None   # callable xi -> S_src(xi) (hat units, per unit amplitude); used when src is the string "flux"

    def d1(self, xi, y0, y1, gamma, src):
        c, c1, c2, c3, n, k, q, r = self.c, self.c1, self.c2, self.c3, self.n, self.k, self.q, self.r
        V0, U0, P0, S0 = y0; V1, U1, P1, S1 = y1
        V0p, U0p, P0p, S0p = self.d0(xi, y0)
        Phi0 = -S0 * P0 ** (1 - n) * V0 ** (-q)
        dPhi = Phi0 * (S1 / S0 + (1 - n) * P1 / P0 - q * V1 / V0)
        cx = c * xi
        A = np.array([[cx, -1.0, 0.0, 0.0],
                      [0.0, cx, 1.0, 0.0],
                      [k * P0, 0.0, V0, 0.0],
                      [cx * P0 * (1 + 1 / r), 0.0, cx * V0 / r, 1.0]])
        PV1 = P0 * V1 + P1 * V0
        if isinstance(src, str):            # 2T: S = S_1T + S_src  ->  V P' + k P V' = -(S - S_src) P^(1-n) V^(-q)
            mom_src, dPhi = 0.0, dPhi + self.flux_src(xi) * P0 ** (1 - n) * V0 ** (-q)
        else:
            mom_src = src
        b = np.array([-(c1 + gamma) * V1,
                      -mom_src - (c2 + gamma) * U1,
                      dPhi - V1 * P0p - k * P1 * V0p,
                      -((c1 + c3 + gamma) * PV1 + cx * (P0p * V1 + P1 * V0p)) / r - P1 * (c1 * V0 + cx * V0p) - P0 * (c1 + gamma) * V1])
        if getattr(self, "_want_N", False):
            return b[2] - V0 * (b[1] + cx * b[0])
        return np.linalg.solve(A, b)

    def numerator1(self, xi, y0, y1, gamma, src):
        self._want_N = True
        try:
            return self.d1(xi, y0, y1, gamma, src)
        finally:
            self._want_N = False

    def D0(self, xi, y0):
        return self.k * y0[2] - (self.c * xi) ** 2 * y0[0]

    def integrate(self, xi_f, Pf, gamma, xi_min=1e-7, rtol=1e-10, src=1.0, init1=None):
        """f0 and the three first-order pieces: particular (src=1), h_xi (d/dxi_f), h_P (d/dPf)."""
        xs, y0 = self.front_state(xi_f, Pf)
        dx, dp = 1e-7 * xi_f, 1e-7 * Pf
        # derivatives of the front asymptotics w.r.t. (xi_f, Pf), evaluated at the same xi
        def fs(xf, pf):
            V, Vp, P, Pp, U = self.h.get_asymptotic_solution_near_front(xsi=xs, xsi_f=xf, Pf=pf)
            return np.array([V, U, P, self.h.get_S(V=V, Vp=Vp, P=P, Pp=Pp)])
        hx = (fs(xi_f + dx, Pf) - fs(xi_f - dx, Pf)) / (2 * dx)
        hp = (fs(xi_f, Pf + dp) - fs(xi_f, Pf - dp)) / (2 * dp)
        Y0 = np.concatenate([y0, np.zeros(4) if init1 is None else np.asarray(init1, float), hx, hp])

        def rhs(xi, Y):
            y0 = Y[:4]
            out = [self.d0(xi, y0)]
            for j, s_ in ((1, src), (2, 0.0), (3, 0.0)):
                out.append(self.d1(xi, y0, Y[4 * j:4 * j + 4], gamma, s_))
            return np.concatenate(out)

        sol = scipy.integrate.solve_ivp(rhs, (xs, xi_min), Y0, method="LSODA", rtol=rtol, atol=1e-14, dense_output=True)
        return sol

    def T_rel(self, y0, y1):
        """first-order relative change of T = (P V^{1-mu}/(r f))^{1/beta}."""
        V0, _, P0, _ = y0; V1, _, P1, _ = y1
        return (P1 / P0 + (1 - self.mu) * V1 / V0) / self.beta

    def solve_first_order(self, gamma, xi_min=1e-7, src=1.0, T_offset=0.0, init1=None):
        """returns dict with dxi_f, dPf (per unit source amplitude) and the sol object.
        src = 1.0: unit body force;  src = "flux": the 2T flux source self.flux_src.
        T_offset: required first-order relative matter temperature at xi_min (2T: -theta(xi_min) for a Dirichlet T_r)."""
        h = self.h
        sol = self.integrate(h.xsi_f, h.Pf, gamma, xi_min=xi_min, src=src, init1=init1)
        Y = sol.y[:, -1]
        y0, yp, yx, yP = Y[:4], Y[4:8], Y[8:12], Y[12:16]
        # conditions at xi_min: P1 = 0 and T1 = 0
        M = np.array([[yx[2], yP[2]], [self.T_rel(y0, yx), self.T_rel(y0, yP)]])
        rhs = -np.array([yp[2], self.T_rel(y0, yp) - T_offset])
        dxf, dPf = np.linalg.solve(M, rhs)
        return dict(dxi_f=dxf, dPf=dPf, sol=sol, y0_end=y0, P0_end=y0[2], xi_end=sol.t[-1], ok=sol.success)


def _jump(sol_t, sol_y, xi_to):
    """linear extrapolation over the sonic point from the last two stored points (regular solutions only)."""
    x1, x2 = sol_t[-2], sol_t[-1]; y1, y2 = sol_y[:, -2], sol_y[:, -1]
    return y2 + (y2 - y1) / (x2 - x1) * (xi_to - x2)


def solve_first_order_regular(ode, gamma, xi_min=1e-6, delta=2e-4, rtol=1e-10):
    """f1 regular at the sonic point xi_c (replaces P(0) = 0) and with T1(xi_min) = 0 (T(0) = T_s).
    Returns dPf, dxi_f per unit body force g, the sonic point and diagnostics."""
    h = ode.h
    xs, y0 = ode.front_state(h.xsi_f, h.Pf)
    dx, dp = 1e-7 * h.xsi_f, 1e-7 * h.Pf
    def fs(xf, pf):
        V, Vp, P, Pp, U = h.get_asymptotic_solution_near_front(xsi=xs, xsi_f=xf, Pf=pf)
        return np.array([V, U, P, h.get_S(V=V, Vp=Vp, P=P, Pp=Pp)])
    hx = (fs(h.xsi_f + dx, h.Pf) - fs(h.xsi_f - dx, h.Pf)) / (2 * dx)
    hp = (fs(h.xsi_f, h.Pf + dp) - fs(h.xsi_f, h.Pf - dp)) / (2 * dp)

    # f0 alone first: locate the sonic point
    evD = lambda x, y: ode.D0(x, y); evD.terminal = True
    s0 = scipy.integrate.solve_ivp(ode.d0, (xs, xi_min), y0, method="DOP853", rtol=rtol, atol=1e-14, events=evD)
    if not s0.t_events[0].size:
        raise RuntimeError("no sonic point found")
    xc = float(s0.t_events[0][0])

    def rhs(xi, Y, srcs):
        out = [ode.d0(xi, Y[:4])]
        for j, src in enumerate(srcs):
            out.append(ode.d1(xi, Y[:4], Y[4 + 4 * j:8 + 4 * j], gamma, src))
        return np.concatenate(out)

    srcs = (1.0, 0.0, 0.0)
    xa = xc * (1 + delta)
    s1 = scipy.integrate.solve_ivp(rhs, (xs, xa), np.concatenate([y0, np.zeros(4), hx, hp]), args=(srcs,),
                                   method="DOP853", rtol=rtol, atol=1e-14)
    Ya = s1.y[:, -1]
    Np, Nx, NP = (ode.numerator1(xa, Ya[:4], Ya[4 + 4 * j:8 + 4 * j], gamma, src) for j, src in enumerate(srcs))
    # two regular combinations: R1 = part + a1 hx ; R2 = hP + a2 hx
    a1, a2 = -Np / Nx, -NP / Nx
    R1 = Ya[4:8] + a1 * Ya[8:12]; R2 = Ya[12:16] + a2 * Ya[8:12]
    # jump over xi_c: integrate the regular combinations a little further on the upstream side, then extrapolate
    xb = xc * (1 + 3 * delta)
    sb = scipy.integrate.solve_ivp(rhs, (xs, xb), np.concatenate([y0, np.zeros(4), hx, hp]), args=(srcs,),
                                   method="DOP853", rtol=rtol, atol=1e-14)
    Yb = sb.y[:, -1]
    R1b = Yb[4:8] + a1 * Yb[8:12]; R2b = Yb[12:16] + a2 * Yb[8:12]
    xd = xc * (1 - delta)
    lin = lambda yb, ya: ya + (ya - yb) / (xa - xb) * (xd - xa)
    y0d = lin(Yb[:4], Ya[:4]); R1d = lin(R1b, R1); R2d = lin(R2b, R2)
    s2 = scipy.integrate.solve_ivp(rhs, (xd, xi_min), np.concatenate([y0d, R1d, R2d]), args=((1.0, 0.0),),
                                   method="LSODA", rtol=rtol, atol=1e-14)
    Ye = s2.y[:, -1]
    y0e, R1e, R2e = Ye[:4], Ye[4:8], Ye[8:12]
    beta = -ode.T_rel(y0e, R1e) / ode.T_rel(y0e, R2e)
    return dict(dPf=beta, dxi_f=a1 + beta * a2, xi_c=xc, y_c=xc / h.xsi_f, ok=s2.success, xi_end=s2.t[-1],
                P0_end=y0e[2], T0_end=(y0e[2] * y0e[0] ** (1 - ode.mu)) ** (1 / ode.beta), P1_end=R1e[2] + beta * R2e[2])
