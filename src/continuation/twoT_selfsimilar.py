"""Exact self-similar two-temperature (gray, quasi-static radiation) subsonic ablation wave.

Ablated region, Lagrangian, radiation energy and pressure neglected (as in the 1T solution):
    v_t = u_m,  u_t = -p_m,  e_t + p v_t = c kP a (Tr^4 - Tm^4),  s_m = -c kP a (Tr^4 - Tm^4),
    s = -(c / 3 kR) d(a Tr^4)/dm,  1/kR = g Tm^alpha v^lambda,  1/kP = gP Tm^alphaP v^lambdaP.
With the 1T similarity scales of Menahem's SubsonicHeatWave (V, U, P, S of xi; Theta = (P V^k)^(1/beta) = Tm/Ts;
W = Tr^4/Ts^4), the coupling term is Q = L Theta^(-alphaP) V^(-lambdaP) (W - Theta^4) with
    L ~ t^(1 + tau (4 - alphaP - beta) - a_v (lambdaP + mu)),
so the problem is exactly self-similar iff lambdaP = (1 + tau(4 - alphaP - beta))/a_v - mu   (e.g. Au, tau=0: 89/50).

ODEs (c = -a_m, D_a f = a f + c xi f'):
    D_{a_v} V = U',  D_{a_u} U = -P',  (1/r) D_{a_v+a_p}(PV) + P D_{a_v} V = Q,  S' = -Q,  S = -(beta/4) V^lambda Theta^alpha W'.
Singular (sonic) point: Gamma P = c^2 xi^2 V (adiabatic).  Front: V -> 0 with the precursor W ~ w0 V^sW (W >> Theta^4).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory_extensions"))
import _paths  # noqa
import numpy as np
import scipy.integrate as si


class TwoTWave:
    def __init__(self, h, L, lambdaP=None, alphaP=None):
        self.c, self.av, self.au, self.ap = h.c, h.c1, h.c2, h.c3
        self.r, self.k, self.beta, self.mu, self.alpha, self.lam = h.r, h.k, h.beta, h.mu, h.alpha, h.lambdap
        self.G = 1 + self.r
        self.tau = h.tau
        self.alphaP = self.alpha if alphaP is None else alphaP
        self.lamP = (1 + self.tau * (4 - self.alphaP - self.beta)) / self.av - self.mu if lambdaP is None else lambdaP
        self.L = L

    def theta(self, P, V):
        return (np.maximum(P, 1e-300) * V ** self.k) ** (1 / self.beta)

    def Q(self, V, P, W):
        T = self.theta(P, V)
        return self.L * T ** (-self.alphaP) * V ** (-self.lamP) * (W - T ** 4)

    def rhs(self, xi, y):
        V, U, P, S, W = y
        c, av, au, ap, r = self.c, self.av, self.au, self.ap, self.r
        cx = c * xi
        Q = self.Q(V, P, W)
        N = Q - av * P * V - ((av + ap) * P * V - cx * V * (au * U + cx * av * V)) / r
        D = cx / r * (self.G * P - cx * cx * V)
        Vp = N / D
        Up = av * V + cx * Vp
        Pp = -au * U - cx * Up
        Sp = -Q
        T = self.theta(P, V)
        Wp = -4 * S / (self.beta * V ** self.lam * T ** self.alpha)
        return np.array([Vp, Up, Pp, Sp, Wp])

    def ND(self, xi, y):
        V, U, P, S, W = y
        c, av, au, ap, r = self.c, self.av, self.au, self.ap, self.r
        cx = c * xi
        N = self.Q(V, P, W) - av * P * V - ((av + ap) * P * V - cx * V * (au * U + cx * av * V)) / r
        D = cx / r * (self.G * P - cx * cx * V)
        return N, D

    # ------------------------------------------------------------------ front
    def front_state(self, xi_f, Pf, V0=1e-7):
        """Local precursor solution: integrate the front phase plane dW/dV, d xi/dV from V ~ 0 to V0."""
        c, r, lam, lamP, k, beta, a = self.c, self.r, self.lam, self.lamP, self.k, self.beta, self.alphaP
        cxf = c * xi_f
        h_ = (1 + 1 / r) * Pf
        K0 = 4 * cxf ** 2 * h_ ** 2 / (beta * self.L) * Pf ** ((self.alphaP - self.alpha) / beta)
        e = 1 - lam + lamP + k * (self.alphaP - self.alpha) / beta
        sW = (e + 1) / 2
        w0 = np.sqrt(2 * K0 / (e + 1))
        Th = lambda V: (Pf * V ** k) ** (1 / beta)
        # leading order at Vs; then the phase plane to V0
        Vs = V0 * 1e-6
        Ws = w0 * Vs ** sW
        # xi(Vs): d xi/dV = cxf h_/Q, Q ~ L Th^-aP V^-lamP W
        def dxi_dV(V, W):
            return cxf * h_ / (self.L * Th(V) ** (-a) * V ** (-lamP) * (W - Th(V) ** 4))
        ex = -k * a / beta - lamP + sW           # V' ~ V^ex  ->  xi_f - xi = V^(1-ex) / ((1-ex) A)
        Acoef = self.L * Pf ** (-a / beta) * w0 / (cxf * h_)
        dxs = -Vs ** (1 - ex) / ((1 - ex) * Acoef)  # xi_f - xi  (>0 since Acoef<0)
        def f(V, z):
            W, xi = z
            return [K0 * V ** (1 - lam + lamP) * Th(V) ** (a - self.alpha) / (W - Th(V) ** 4), dxi_dV(V, W)]
        sol = si.solve_ivp(f, (Vs, V0), [Ws, xi_f - dxs], method="LSODA", rtol=1e-11, atol=1e-300)
        W0, xi0 = sol.y[:, -1]
        U0 = cxf * V0; P0 = Pf - cxf ** 2 * V0; S0 = -cxf * h_ * V0
        return xi0, np.array([V0, U0, P0, S0, W0])

    def shoot(self, xi_f, Pf, xi_min=1e-8, V0=1e-7, rtol=1e-10, dense=False):
        xi0, y0 = self.front_state(xi_f, Pf, V0)
        def ev_sonic(x, y): return self.G * y[2] - (self.c * x) ** 2 * y[0]
        ev_sonic.terminal = True
        def ev_P(x, y): return y[2]
        ev_P.terminal = True
        sol = si.solve_ivp(self.rhs, (xi0, xi_min), y0, method="LSODA", rtol=rtol, atol=1e-14,
                           events=(ev_sonic, ev_P), dense_output=dense)
        return sol


def integrate(w, xi_f, Pf, xi_min_rel=1e-6, V0=1e-3, rtol=1e-9, dense=False):
    xi0, y0 = w.front_state(xi_f, Pf, V0)
    def ev_sonic(x, y): return w.G * y[2] - (w.c * x) ** 2 * y[0]
    ev_sonic.terminal = True
    def ev_P(x, y): return y[2]
    ev_P.terminal = True
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = si.solve_ivp(w.rhs, (xi0, xi_min_rel * xi_f), y0, method="Radau", rtol=rtol, atol=1e-16,
                         events=(ev_sonic, ev_P), dense_output=dense)
    s.reached = (s.status == 0) and s.t[-1] <= xi_min_rel * xi_f * (1 + 1e-9)
    return s


def bisect_Pf(w, xi_f, Pf_lo, Pf_hi, n=45, **kw):
    """Pf_lo crashes (sonic point), Pf_hi reaches the surface with P(0) > 0. Returns the last supercritical solution."""
    good = None
    for _ in range(n):
        mid = 0.5 * (Pf_lo + Pf_hi)
        s = integrate(w, xi_f, mid, **kw)
        if s.reached and s.y[2, -1] > 0:
            Pf_hi, good = mid, s
        else:
            Pf_lo = mid
        if (Pf_hi - Pf_lo) < 1e-13 * Pf_hi:
            break
    if good is None:
        good = integrate(w, xi_f, Pf_hi, **kw)
    return Pf_hi, good


def bracket_Pf(w, xi_f, Pf_guess, **kw):
    lo, hi = Pf_guess * 0.97, Pf_guess * 1.03
    for _ in range(40):
        s = integrate(w, xi_f, hi, **kw)
        if s.reached and s.y[2, -1] > 0: break
        lo, hi = hi, hi * 1.05
    else:
        raise RuntimeError("no supercritical Pf")
    for _ in range(40):
        s = integrate(w, xi_f, lo, **kw)
        if not (s.reached and s.y[2, -1] > 0): break
        hi, lo = lo, lo * 0.95
    else:
        raise RuntimeError("no subcritical Pf")
    return lo, hi


def solve_wave(w, xi_f_guess, Pf_guess, tol=5e-6, verbose=True, **kw):
    """Outer secant on xi_f so that W(0) = 1 (Dirichlet radiation temperature at the surface)."""
    import time
    def F(xi_f, Pg):
        lo, hi = bracket_Pf(w, xi_f, Pg, **kw)
        Pf, s = bisect_Pf(w, xi_f, lo, hi, **kw)
        return s.y[4, -1] - 1.0, Pf, s
    t0 = time.time()
    x0 = xi_f_guess; f0, P0, s0 = F(x0, Pf_guess)
    x1 = x0 * (1 - 0.3 * f0); f1, P1, s1 = F(x1, P0)
    for it in range(30):
        if verbose:
            print(f"   xi_f={x1:.10g} Pf={P1:.10g} W(0)-1={f1:+.3e} ({time.time()-t0:.0f}s)", flush=True)
        if abs(f1) < tol:
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, P0 = x1, f1, P1
        x1 = x2; f1, P1, s1 = F(x1, P0)
    return dict(xi_f=x1, Pf=P1, sol=s1, W0err=f1)
