"""POC-2, second order (global): the heat region's response to swallowing matter of finite specific volume V+.
S-M's front has V -> 0.  With V+ the outer front data become, per unit V+ (hat units):
   V1 = 1,  U1 = c xi_f,  P1 = -(c xi_f)^2,  S1 = 0      (mass, momentum jump with mdot = c xi_f; no extra radiative flux)
and V+(t) ~ t^gamma2 sets the shifted exponent.  The front shift and P_f shift follow from the surface conditions as in POC-2.
Test: the Test 4 heat-front lead (sim m_heat/m_f - 1), with V+ read from the runs just past the front."""
import _paths, glob, sys  # noqa
import numpy as np
import heat_first_order as hfo
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from heat_first_order import HeatODE
h = heat_solve(au_heat_kwargs(tau=0.0), 0.0); ode = HeatODE(h)
S = _paths.RESULTS / "poc2" / "sim" / "v1"
fs = sorted(glob.glob(str(S / "test4_Dirichlet_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
T, VP, LEAD = [], [], []
for fp in fs:
    d = np.load(fp); t = float(d["t"]); m = d["m"]; dm = np.diff(m, prepend=0.0); mc = m - 0.5 * dm
    mh = float(d["m_heat"][-1]); sel = (mc > 1.05 * mh) & (mc < 1.3 * mh)
    Vp = float(np.median(1 / d["rho"][sel])) / (h.A ** h.a1 * h.B ** h.b1 * t ** h.c1)       # hat units
    T.append(t); VP.append(Vp); LEAD.append(mh / h.ablated_mass(time=t) - 1)
T, VP, LEAD = map(np.array, (T, VP, LEAD))
g2 = np.polyfit(np.log(T), np.log(VP), 1)[0]
print(f"V+ (hat) = {VP[0]:.4f} at 0.5 ns ... {VP[-1]:.4f} at 10 ns  ~ t^{g2:.3f}")
cxf = h.c * h.xsi_f
for eps in (1e-4, 1e-3, 1e-2):
    hfo.EPS_FRONT = eps
    r = ode.solve_first_order(g2, xi_min=1e-6, src=0.0, init1=[1.0, cxf, -cxf ** 2, 0.0])
    pred = VP * r["dxi_f"] / h.xsi_f
    print(f"EPS_FRONT={eps:g}: dxi_f/dV+ = {r['dxi_f']:+.4f}, dPf/dV+ = {r['dPf']:+.4f} | predicted lead " +
          " ".join(f"{p:+.4f}" for p in pred[::4]) + " | sim " + " ".join(f"{l:+.4f}" for l in LEAD[::4]), flush=True)
