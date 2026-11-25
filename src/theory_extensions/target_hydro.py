"""Target side for POC-2: exact 1-D Lagrangian hydro of the shocked target, driven at the moving ablation front.

Copied from src/menahem_new/legacy/moving_front_shock.py (MovingFrontShock, the "fix B" target, validated there:
it reproduces PistonShock to 0.1-0.2% and the simulated shocks to 0.3-1.8% when given the simulation's front
history).  One change: the front pressure is p_front(t, v_front, m_f), so the swallowing-front jump
p+ = p- - mdot_f^2 V+ can use the target's own specific volume at the front.  Use front="massless": the
ablated layer's response to the front's deceleration is then supplied by the heat side (POC-2 f1), not by a closure.
"""
import numpy as np


class TargetHydro:
    """1-D planar Lagrangian hydro of rho0 x^-omega ideal gas, driven at the mass m_f(t).

    Staggered von Neumann-Richtmyer scheme: node velocities, cell volumes and energies,
    quadratic + linear artificial viscosity, the energy update implicit in p for the
    ideal gas.  Cells with mass coordinate below m_f(t) are removed as the front sweeps
    them; the first remaining node is the front.
    """

    cond = None   # dict(g, alpha, lam, f, beta, mu) in Kelvin units -> 1T radiative conduction in the target (POC-3 / Test 4)

    def conduct(self, e, v, dt, k):
        """Implicit 1T radiative conduction on the active cells k.., zero flux at the front and the far wall.
        F = -(c/(3 kappa)) d(aT^4)/dm,  kappa = rho^lam/(g T^alpha) per mass  ->  F = -D V^lam dTheta/dm, Theta = T^(4+alpha),
        D = 4 a c g / (3 (4+alpha)).  e = f T^beta V^mu.  Linearised backward Euler in Theta, two Picard passes."""
        import scipy.linalg
        c = self.cond; A, C = 7.5646e-15, 2.99792458e10
        n = 4.0 + c["alpha"]; D = 4 * A * C * c["g"] / (3 * n)
        ee, vv, dm = e[k:], v[k:], self.dm[k:]
        T = np.maximum((ee / (c["f"] * vv ** c["mu"])) ** (1 / c["beta"]), 1.0)
        Th0 = T ** n
        Th = Th0.copy()
        for _ in range(2):
            Tc = Th ** (1 / n)
            dedTh = c["beta"] * c["f"] * Tc ** (c["beta"] - 1) * vv ** c["mu"] / (n * Tc ** (n - 1))      # de/dTheta
            Vl = (0.5 * (vv[1:] + vv[:-1])) ** c["lam"]
            K = D * Vl / (0.5 * (dm[1:] + dm[:-1]))                                                      # face conductances
            ab = np.zeros((3, ee.size))
            diag = dedTh * dm / dt
            ab[1] = diag.copy(); ab[1, :-1] += K; ab[1, 1:] += K
            ab[0, 1:] = -K; ab[2, :-1] = -K
            rhs = dedTh * dm / dt * Th0
            Th = np.maximum(scipy.linalg.solve_banded((1, 1), ab, rhs), 1.0)
        # energy change consistent with the linearisation
        e_new = ee + dedTh * (Th - Th0)
        out = e.copy(); out[k:] = np.maximum(e_new, 1e-30)
        return out

    def __init__(self, *, rho0, omega, gamma, m_front, p_front, m_max, n_cells=3000,
                 front="massive", cfl=0.4, q_quad=1.5, q_lin=0.3):
        assert front in ("massive", "massless")
        self.rho0, self.omega, self.gamma = float(rho0), float(omega), float(gamma)
        self.m_front, self.p_front, self.front = m_front, p_front, front
        self.cfl, self.q_quad, self.q_lin = cfl, q_quad, q_lin
        self.M = np.linspace(0.0, m_max, n_cells + 1)               # node mass coordinates
        self.dm = np.diff(self.M)

    def initial_position(self, m):
        w = self.omega
        return ((1.0 - w) * m / self.rho0) ** (1.0 / (1.0 - w))

    def _front_node(self, t):
        return int(np.clip(np.rint(np.interp(self.m_front(t), self.M, np.arange(self.M.size))),
                           0, self.M.size - 3))

    def run(self, times, t_start=None):
        """Integrate to each of ``times``; returns one snapshot dict per time plus the
        front history (t, x_f, u_f, p_f, p_b) of every step."""
        times = np.sort(np.asarray(times, dtype=float))
        # early enough that the impulse missed before it (~ t^(1+c3)) is negligible
        t = t_start if t_start is not None else 1e-6 * times[-1]
        r = self.gamma - 1.0
        x = self.initial_position(self.M)
        u = np.zeros_like(x)
        v = np.diff(x) / self.dm
        e = np.full(self.dm.size, 1e6)                              # ~cold: p << p_f
        p = r * e / v
        k = self._front_node(t)
        massive = self.front == "massive"

        def node_mass(k):
            mn = np.empty_like(x)
            mn[1:-1] = 0.5 * (self.dm[:-1] + self.dm[1:])
            mn[0], mn[-1] = 0.5 * self.dm[0], 0.5 * self.dm[-1]
            mn[k] = 0.5 * self.dm[k] + (self.m_front(t) if massive else 0.0)
            return mn

        hist = {key: [] for key in ("t", "x_f", "u_f", "p_f", "m_f")}
        snaps, dt, i_out = [], None, 0
        while i_out < times.size:
            # removing the cells the front has swept.  "massive": the front's inertia m_f(t)
            # already grows continuously, which adds the swept matter at the front velocity
            # (d(m_f u_f)/dt = F + m_f' u_f); the front takes the swept nodes' mean velocity.
            k_new = self._front_node(t)
            if k_new > k:
                if massive:
                    mn = node_mass(k)[k:k_new + 1]
                    u[k_new] = np.sum(mn * u[k:k_new + 1]) / np.sum(mn)
                k = k_new
            # viscosity from the current velocities
            du = np.diff(u)
            q = np.where(du < 0.0, (self.q_quad * du * du + self.q_lin * np.sqrt(self.gamma * p * v) * -du) / v, 0.0)
            P = p + q
            # momentum: nodes k+1..N-1 interior, k the front, N a rigid wall
            mn = node_mass(k)
            a = np.zeros_like(x)
            a[k + 1:-1] = -(P[k + 1:] - P[k:-1]) / mn[k + 1:-1]
            pf = self.p_front(t, v[k], self.m_front(t))
            a[k] = (pf - P[k]) / mn[k]
            # time step: acoustic CFL over the active cells, and no node moving more than a
            # fraction of its cell from rest in one step (the cold target has ~no sound speed);
            # and the front sweeping at most half a cell, so it tracks m_f(t) and a drive that
            # switches on later (a front pressure of 0 leaves no other limit) is not stepped over
            dx = np.diff(x)[k:]
            c = np.sqrt(self.gamma * p[k:] * v[k:]) + np.abs(du[k:])
            dt_cfl = self.cfl * np.min(dx / np.maximum(c, 1e-30))
            dt_acc = self.cfl * np.sqrt(np.min(dx / np.maximum(np.abs(a[k:-1]), 1e-30)))
            m_dot = max((self.m_front(1.001 * t) - self.m_front(t)) / (0.001 * t), 1e-30)
            dt_front = min(0.5 * self.dm[k] / m_dot, 1e-2 * t)
            dt = min(dt_cfl, dt_acc, dt_front) if dt is None else min(dt_cfl, dt_acc, dt_front, 1.2 * dt)
            dt = min(dt, times[i_out] - t)
            u_new = u + dt * a
            u_new[:k] = u_new[k]
            u_new[-1] = 0.0
            x = x + dt * u_new
            v_new = np.diff(x) / self.dm
            dv = v_new - v
            # ideal gas: e1 = e0 - (0.5 (p0 + p1) + q) dv with p1 = r e1 / v1
            e = np.maximum((e - (0.5 * p + q) * dv) / (1.0 + 0.5 * r * dv / v_new), 1e-30)
            if self.cond is not None:
                e = self.conduct(e, v_new, dt, k)
            v, u = v_new, u_new
            p = r * e / v
            t += dt
            hist["t"].append(t); hist["x_f"].append(x[k]); hist["u_f"].append(u[k])
            hist["p_f"].append(pf); hist["m_f"].append(self.M[k])
            if t >= times[i_out] * (1.0 - 1e-12):
                snaps.append(dict(t=t, k=k, M=self.M.copy(), x=x.copy(), u=u.copy(), v=v.copy(),
                                  e=e.copy(), p=p.copy()))
                i_out += 1
        return snaps, {key: np.asarray(val) for key, val in hist.items()}



def smooth_derivative(t, y, t_eval, width=0.1):
    """dy/dt at t_eval from a local linear fit in log t over +/- width (relative)."""
    out = np.empty(np.size(t_eval))
    for i, te in enumerate(np.atleast_1d(t_eval)):
        sel = np.abs(np.log(t / te)) < width
        out[i] = np.polyfit(t[sel] - te, y[sel], 1)[0]
    return out


def shock_mass(M, v, rho_init_cells):
    """Shock front from the cold side: where rho/rho_init - 1 falls through half its peak."""
    mc = 0.5 * (M[1:] + M[:-1])
    excess = (1.0 / v) / rho_init_cells - 1.0
    half = 0.5 * excess.max()
    j = int(np.flatnonzero(excess >= half)[-1])
    return float(np.interp(half, [excess[j + 1], excess[j]], [mc[j + 1], mc[j]]))


