"""Checks: (1) my zeroth-order integration reproduces Menahem's P(0), T(0); (2) at the Garnier point (gamma = 0),
dPf/dg from f1 equals the slope of the nonlinear POC-1 solver, Pf(U_a), with g = c2 U_a."""
import _paths, sys, time  # noqa
import numpy as np
from fractions import Fraction
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from heat_first_order import HeatODE
tau = float(Fraction(sys.argv[1])) if len(sys.argv) > 1 else 10 / 23
kw = au_heat_kwargs(tau=tau)
h0 = heat_solve(kw, 0.0); ode = HeatODE(h0)
print(f"Menahem: xi_f={h0.xsi_f:.8g} Pf={h0.Pf:.8g} P0={h0.P0:.3g} T0={h0.T0:.6f}")
for xm in (1e-5, 1e-7):
    r = ode.solve_first_order(0.0, xi_min=xm)
    y0 = r["y0_end"]; T0 = (y0[2] * y0[0] ** (1 - h0.mu)) ** (1 / h0.beta)
    print(f"xi_min={xm:g}: my P(xi_min)={y0[2]:.3g} T={T0:.6f} ok={r['ok']} | f1 (gamma=0): dPf/dg={r['dPf']:.6g} dxi_f/dg={r['dxi_f']:.4g}")
# nonlinear slope: Pf(U_a), body force g = c2 * U_a
Us = [0.0, 0.05, 0.1]
Pfs = [heat_solve(kw, U).Pf for U in Us]
print("nonlinear dPf/dU_a:", np.polyfit(Us, Pfs, 1)[0], "-> dPf/dg =", np.polyfit(Us, Pfs, 1)[0] / h0.c2)
