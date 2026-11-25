"""Test 4 heat-front lead: is it the nonlinear (g^2) body-force response?
Quasi-static check (gamma = 0): the nonlinear heat solve with a constant body force g (MovingFrontHeatWave with
U_a = g/c2) against the linear f1 at gamma = 0.  Report the T-level crossing shifts y_L(g)/y_L(0) - 1 for L = 0.3..0.85
at Test 4's g(t) (0.5, 2.5, 4.5 ns), and the second-order part (nonlinear - linear)."""
import _paths, json  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from heat_first_order import HeatODE
H = json.load(open(_paths.RESULTS / "poc2" / "heat_first_order.json")); F = H["test4"]
kw = au_heat_kwargs(tau=0.0); h0 = heat_solve(kw, 0.0)
ys = np.linspace(0.3, 0.99999, 4000)
def levels(h):
    pr = h.get_self_similar_profiles(xsi_vec=ys * h.xsi_f); T = pr["T"]
    return {L: float(np.interp(-L, -T, ys)) * h.xsi_f for L in (0.3, 0.5, 0.7, 0.85)}   # xi of the crossing
lev0 = levels(h0)
ode = HeatODE(h0); r = ode.solve_first_order(0.0, xi_min=1e-6); sol = r["sol"]
for tn in (0.5, 2.5, 4.5):
    g = F["g"][1] * (tn / 2) ** F["gamma"]
    hn = heat_solve(kw, g / h0.c2)
    levn = levels(hn)
    # linear (gamma = 0) level shift: T(xi) = T0 (1 + g Trel) -> crossing shift
    xi = ys * h0.xsi_f; Y = sol.sol(xi); y0 = Y[:4]; y1 = Y[4:8] + r["dxi_f"] * Y[8:12] + r["dPf"] * Y[12:16]
    T0 = (y0[2] * y0[0] ** h0.k) ** (1 / h0.beta); Tl = T0 * (1 + g * (y1[2] / y0[2] + (1 - h0.mu) * y1[0] / y0[0]) / h0.beta)
    lin = {L: float(np.interp(-L, -Tl, xi)) for L in lev0}
    print(f"t={tn} ns g={g:+.4f}: nonlinear " + " ".join(f"{L}:{levn[L]/lev0[L]-1:+.4f}" for L in lev0)
          + " | linear " + " ".join(f"{L}:{lin[L]/lev0[L]-1:+.4f}" for L in lev0) + f" | xi_f {hn.xsi_f/h0.xsi_f-1:+.4f} Pf {hn.Pf/h0.Pf-1:+.4f}", flush=True)
