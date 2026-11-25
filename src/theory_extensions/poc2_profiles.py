"""POC-2: heat-region pressure profiles, sim (chi=1000, Dirichlet) vs solver f0 and f0 + g f1 (body force), Tests 1 and 4."""
import _paths, json, glob  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from heat_first_order import HeatODE
R = _paths.RESULTS / "poc2"; H = json.load(open(R / "heat_first_order.json"))
h = heat_solve(au_heat_kwargs(tau=0.0), 0.0); ode = HeatODE(h)
ys = np.array([0.2, 0.4, 0.6, 0.8, 0.9, 0.97])
res = {}
for test in ("test4", "test1"):
    F = H[test]; f1 = ode.solve_first_order(F["gamma"], xi_min=1e-6); sol = f1["sol"]
    def P_of(xi, g):
        Y = sol.sol(xi); P1 = Y[6] + f1["dxi_f"] * Y[10] + f1["dPf"] * Y[14]
        return Y[2], Y[2] + g * P1
    res[test] = []
    for tn in (1.0, 2.0, 5.0, 10.0):
        fs = R / "sim" / f"{test}_Dirichlet_{tn:.3f}ns.npz"
        if not fs.exists(): continue
        d = np.load(fs); t = float(d["t"]); mc = d["m"] - 0.5 * np.diff(d["m"], prepend=0.0)
        g = F["g"][1] * (t / 2e-9) ** F["gamma"]
        mf = h.ablated_mass(time=t); xi = ys * h.xsi_f
        P0, Pg = np.array([P_of(x, g) for x in xi]).T
        psim = np.interp(ys * mf, mc, d["p"]) / h.p_scale(t)
        r0, r1 = psim / P0, psim / Pg
        res[test].append(dict(t=tn, y=ys.tolist(), sim_over_f0=r0.tolist(), sim_over_f1=r1.tolist(), g=g))
        print(f"{test} t={tn:4.1f} g={g:+.4f} | sim/f0: " + " ".join(f"{v:.3f}" for v in r0) + " | sim/(f0+g f1): " + " ".join(f"{v:.3f}" for v in r1))
json.dump(res, open(R / "profiles_heat.json", "w"), indent=1)
