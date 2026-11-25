"""1D planar two-temperature gray diffusion on a frozen (static) medium, written
for the Krief-McClarren / Derei et al. (2024) benchmarks.

    dE/dt = d/dx( D dE/dx ) + c k_a (U - E),     D = c / (3 k_t)
    du/dt = c k_a (E - U),                       U = a T^4,  u = F T^beta rho^(1-mu)

k_t = kt T^-alpha rho^(1+lam), k_a = ka T^-alpha' rho^(1+lam') (T = material
temperature, keV), rho = rho0 x^-omega with exact cell-averaged densities.
Units: keV, ns, cm, erg.

Time discretisation: backward Euler with the Fleck-Cummings style
linearisation U^{n+1} = U^n + eta (u^{n+1} - u^n), eta = dU/du at T^n, so the
material equation is eliminated exactly and each step is one tridiagonal
solve for E^{n+1}; opacities are lagged and updated by n_picard outer
iterations (default 2). This is the same discretisation as
rad_hydro_sim.simulation.radiation_step (calculate_abcd / exchange), but with a
separate absorption opacity k_a in the coupling - the thesis code uses one
sigma for both - and with no Lagrangian hydro step, so x stays fixed.

Boundary at x = 0: Dirichlet E = a T_s(t)^4 on the face, or Marshak
F = (c/2)(a T_bath^4 - E_face). Right boundary: zero flux at x_max (cold).
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from scipy.linalg import solve_banded

from km_benchmarks import TESTS, KMTest, C_LIGHT, A_RAD, T_bath, analytic_profiles


@dataclass
class Grid:
    xf: np.ndarray      # faces (N+1)
    xc: np.ndarray
    dx: np.ndarray
    rho: np.ndarray
    ru: np.ndarray = None     # <rho^(1-mu)>   cell average (material energy)
    ra: np.ndarray = None     # <rho^(1+lam')> cell average (absorption)
    Rf: np.ndarray = None     # int x^{omega(1+lam)} ... see make_grid: face resistances / rho0-part


def make_grid(T: KMTest, N: int, x_max: float, geometric: bool | None = None, dx0_rel=1e-4):
    if geometric is None:
        geometric = T.w < 0
    if geometric:
        # geometric cells from dx0 near x = 0 (steep material layer for omega < 0)
        # growing by 5% until they reach the uniform spacing, uniform after that
        dx0 = dx0_rel * x_max
        # find uniform spacing h such that the geometric ramp + uniform part has N cells
        def cells(h):
            k = int(np.ceil(np.log(h / dx0) / np.log(1.05))) if h > dx0 else 0
            ramp = dx0 * 1.05**np.arange(k)
            rest = x_max - ramp.sum()
            return ramp, rest
        h = x_max / N
        for _ in range(200):
            ramp, rest = cells(h)
            n_rest = N - len(ramp)
            h_new = rest / max(n_rest, 1)
            if abs(h_new / h - 1) < 1e-10:
                break
            h = h_new
        xf = np.concatenate([[0.0], np.cumsum(ramp)])
        xf = np.concatenate([xf, xf[-1] + h * np.arange(1, N - len(ramp) + 1)])
        xf[-1] = x_max
    else:
        xf = np.linspace(0, x_max, N + 1)
    w = T.w
    dx = np.diff(xf)
    xc = 0.5 * (xf[1:] + xf[:-1])

    def avg_pow(e):                      # cell average of x^e
        return (xf[1:]**(e + 1) - xf[:-1]**(e + 1)) / ((e + 1) * dx)

    def int_pow(e, x0, x1):              # int_x0^x1 x^e dx
        return (x1**(e + 1) - x0**(e + 1)) / (e + 1)

    rho = T.rho0 * avg_pow(-w)
    ru = T.rho0**(1 - T.mu) * avg_pow(-w * (1 - T.mu))
    ra = T.rho0**(1 + T.lam_p) * avg_pow(-w * (1 + T.lam_p))
    # 1/D = 3 k_t / c = (3 kt T^-alpha rho0^(1+lam) / c) x^{-w(1+lam)}: the x part of the
    # resistance between neighbouring centres (and wall -> first centre) is integrated exactly
    e = -w * (1 + T.lam)
    Rf = np.empty(len(xc) + 1)
    Rf[0] = int_pow(e, 0.0, xc[0])
    Rf[1:-1] = int_pow(e, xc[:-1], xc[1:])
    Rf[-1] = np.inf
    return Grid(xf, xc, dx, rho, ru, ra, Rf)


class KMDiffusion:
    def __init__(self, name: str, N: int, bc: str = "Dirichlet", x_max_rel=1.25,
                 T_floor_rel=1e-4, n_picard=2, dE_max=0.05, geometric=None):
        self.T = TESTS[name]
        self.name = name
        self.bc = bc
        self.g = make_grid(self.T, N, x_max_rel * self.T.xF(1.0), geometric)
        self.n_picard = n_picard
        self.dE_max = dE_max
        T0 = self.T.T0
        self.T_floor = T_floor_rel * T0
        self.E = np.full(N, A_RAD * self.T_floor**4)
        self.Tm = np.full(N, self.T_floor)
        self.t = 0.0
        self.nsteps = 0

    # material model
    def u_of_T(self, Tm):
        T = self.T
        return T.F * Tm**T.beta * self.g.ru

    def T_of_u(self, u):
        T = self.T
        return (u / (T.F * self.g.ru))**(1 / T.beta)

    def kt(self, Tm):
        T = self.T
        return T.kt * Tm**(-T.alpha) * self.g.rho**(1 + T.lam)

    def DT(self, Tm):
        """temperature part of D: D(x,T) = DT(T) x^{w(1+lam)}"""
        T = self.T
        return C_LIGHT / (3 * T.kt * Tm**(-T.alpha) * T.rho0**(1 + T.lam))

    def ka(self, Tm):
        T = self.T
        return T.ka * Tm**(-T.alpha_p) * self.g.ra

    def Ts(self, t):
        return self.T.T0 * t**float(self.T.tau)

    def step(self, dt):
        g = self.g
        N = len(g.xc)
        E_old, T_old = self.E, self.Tm
        u_old = self.u_of_T(T_old)
        U_old = A_RAD * T_old**4
        Tk = T_old.copy()
        t1 = self.t + dt
        for it in range(self.n_picard):
            Tm = np.maximum(Tk, self.T_floor)
            cka = C_LIGHT * self.ka(Tm)
            # eta = dU/du at the iterate (secant would be exact; tangent is enough)
            eta = 4 * A_RAD * Tm**3 / (self.T.beta * self.T.F * Tm**(self.T.beta - 1) * g.ru)
            # exact elimination around the iterate: U = U_k + eta (u - u_k)
            u_k = self.u_of_T(Tm)
            U_k = A_RAD * Tm**4
            # u - u_old = dt cka (E - U_k - eta (u - u_k))
            #  => u = [u_old + dt cka (E - U_k + eta u_k)] / (1 + dt cka eta)
            den = 1 + dt * cka * eta
            # coupling in E eq: -cka (E - U) = -cka (E - U_k - eta(u - u_k))
            #  = -(cka/den) (E - U_k) - cka*eta*(...)  -> collect:
            # E - U = (E - U_k + eta u_k - eta u) ; u from above
            # E - U = [ (E - U_k + eta u_k)(1 + dt cka eta) - eta u_old - eta dt cka (E - U_k + eta u_k) ] / den
            #       = [ E - U_k + eta u_k - eta u_old ] / den
            DT = self.DT(Tm)
            wf = np.zeros(N + 1)
            wf[1:-1] = 0.5 * (DT[1:] + DT[:-1]) / g.Rf[1:-1]   # conductance between centres
            ab = np.zeros((3, N))
            rhs = E_old / dt + (cka / den) * (U_k - eta * u_k + eta * u_old)
            diag = 1 / dt + cka / den + (wf[:-1] + wf[1:]) / g.dx
            up = -wf[1:-1] / g.dx[:-1]
            lo = -wf[1:-1] / g.dx[1:]
            # left boundary
            if self.bc == "Dirichlet":
                Es = A_RAD * self.Ts(t1)**4
                w0 = 0.5 * (self.DT(self.Ts(t1)) + DT[0]) / g.Rf[0]
                diag[0] += w0 / g.dx[0]
                rhs[0] += w0 * Es / g.dx[0]
            else:  # Marshak: F = (E_b - E0) / (2/c + dx0/(2 D0))
                Eb = A_RAD * T_bath(self.name, t1)**4
                w0 = 1.0 / (2 / C_LIGHT + g.Rf[0] / DT[0])
                diag[0] += w0 / g.dx[0]
                rhs[0] += w0 * Eb / g.dx[0]
            ab[0, 1:] = up
            ab[1] = diag
            ab[2, :-1] = lo
            E = solve_banded((1, 1), ab, rhs)
            u = (u_old + dt * cka * (E - U_k + eta * u_k)) / den
            # monotone relaxation limiter: within one step the material cannot overshoot
            # the radiation (U is convex in u for beta < 4, so the tangent eta under-predicts
            # U and the linearised exchange overshoots in cells of small heat capacity).
            # The excess is handed back to E, so the step stays conservative.
            Tu = self.T_of_u(np.maximum(u, 1e-300))
            heat = U_old < E
            U_new = A_RAD * Tu**4
            over = (heat & (U_new > E)) | (~heat & (U_new < E))
            if over.any():
                u_lim = self.u_of_T((np.maximum(E, A_RAD * self.T_floor**4) / A_RAD)**0.25)
                E = np.where(over, E + (u - u_lim), E)
                u = np.where(over, u_lim, u)
            Tk = self.T_of_u(np.maximum(u, self.u_of_T(np.full(N, self.T_floor))))
            # guard against linearisation overshoot in cells of vanishing heat capacity
            # (omega < 0: rho -> 0 at the wall); the drive bounds every physical temperature
            Tcap = 2.0 * (self.Ts(t1) if self.bc == "Dirichlet" else T_bath(self.name, t1))
            Tk = np.minimum(Tk, max(Tcap, self.T_floor))
        self.E = np.maximum(E, A_RAD * self.T_floor**4)
        self.Tm = Tk
        self.t = t1
        self.nsteps += 1
        return E_old

    def Tr(self):
        return (self.E / A_RAD)**0.25

    def run_to(self, t_end, dt0=1e-7, dt_max=None, budget_s=1e9, snapshots=()):
        """adaptive dt: limit max relative change of T_r in the heated region"""
        dt = dt0 if self.t == 0 else self.dt
        dt_max = dt_max or t_end / 400
        snaps = sorted(snapshots)
        out = {}
        t0 = time.time()
        while self.t < t_end * (1 - 1e-12):
            nxt = min([s for s in snaps if s > self.t * (1 + 1e-12)] + [t_end])
            dt = min(dt, nxt - self.t, dt_max)
            Tr_old = self.Tr()
            self.step(dt)
            Tr_new = self.Tr()
            hot = Tr_new > 1e-2 * self.Ts(self.t)
            ch = np.max(np.abs(Tr_new[hot] / Tr_old[hot] - 1)) if hot.any() else 0.0
            if abs(self.t - nxt) < 1e-12 * t_end and nxt in snaps:
                out[nxt] = (self.Tr().copy(), self.Tm.copy())
            fac = 1.2 if ch < 0.5 * self.dE_max else (0.7 if ch > self.dE_max else 1.0)
            dt *= fac
            if time.time() - t0 > budget_s:
                raise TimeoutError(f"budget {budget_s}s exceeded at t={self.t:.3e} ns")
        self.dt = dt
        return out


def compare(name, N, bc="Dirichlet", fracs=(0.2, 0.6, 1.0), budget_s=300, **kw):
    """run to 1 ns; L1 / Linf of T_r and T (normalised by T_s(t)) at the times
    where x_F(t) = frac x_F(1 ns), over 0 < x < 1.02 x_F(t)"""
    T = TESTS[name]
    sim = KMDiffusion(name, N, bc=bc, **kw)
    d = float(T.delta)
    times = [fr**(1 / d) for fr in fracs]
    t0 = time.time()
    snaps = sim.run_to(1.0, snapshots=times, budget_s=budget_s)
    res = dict(name=name, N=N, bc=bc, steps=sim.nsteps, wall_s=time.time() - t0, snaps=[])
    for fr, t in zip(fracs, times):
        Tr, Tm = snaps[t]
        Ts = sim.Ts(t)
        xF = T.xF(t)
        mask = sim.g.xc < 1.02 * xF
        Tr_a, Tm_a = analytic_profiles(name, sim.g.xc, t)
        er = np.abs(Tr - Tr_a)[mask] / Ts
        em = np.abs(Tm - Tm_a)[mask] / Ts
        w = sim.g.dx[mask] / sim.g.dx[mask].sum()
        # simulated front: last cell with T_r > 0.1 T_s, vs analytic position of same level
        lvl = 0.1
        i = np.where(Tr > lvl * Ts)[0]
        xs = sim.g.xc[i[-1]] if len(i) else np.nan
        ia = np.where(Tr_a > lvl * Ts)[0]
        xa = sim.g.xc[ia[-1]] if len(ia) else np.nan
        inner = sim.g.xc < 0.9 * xF
        ei = np.abs(Tr - Tr_a)[inner] / Ts
        res["snaps"].append(dict(frac=fr, t=t, Ts=Ts, xF=xF, Linf_Tr_inner=float(ei.max()),
                                 L1_Tr=float(np.sum(w * er)), Linf_Tr=float(er.max()),
                                 L1_T=float(np.sum(w * em)), Linf_T=float(em.max()),
                                 x10_sim=float(xs), x10_ana=float(xa)))
        res.setdefault("profiles", {})[f"{fr}"] = dict(x=sim.g.xc, Tr=Tr, T=Tm, Tr_a=Tr_a, T_a=Tm_a)
    return res


if __name__ == "__main__":
    import sys
    name = sys.argv[1] if len(sys.argv) > 1 else "test1"
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    bc = sys.argv[3] if len(sys.argv) > 3 else "Dirichlet"
    r = compare(name, N, bc)
    print(name, N, bc, "steps", r["steps"], f"wall {r['wall_s']:.1f}s")
    for s in r["snaps"]:
        print(f"  {s['frac']:.1f}: L1(Tr)={s['L1_Tr']:.2e} Linf(Tr)={s['Linf_Tr']:.2e} "
              f"L1(T)={s['L1_T']:.2e} Linf(T)={s['Linf_T']:.2e} Linf_in(Tr)={s['Linf_Tr_inner']:.2e} "
              f"x10 {s['x10_sim']:.4f}/{s['x10_ana']:.4f}")
