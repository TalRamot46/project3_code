"""POC-2 heat side: first-order body-force response for any (tau, omega); predictions for Tests 1, 3, 4 and checks on the line.
Usage: python poc2_heat.py   -> results/theory_extensions/poc2/heat_first_order.json"""
import _paths, json  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from heat_first_order import HeatODE
from piston_shock import PistonShock
OUT = _paths.RESULTS / "poc2"; OUT.mkdir(parents=True, exist_ok=True)
NS = 1e-9
CASES = {  # name: (tau, omega, rho0)   (rho0 in g/cm^{3-omega}, x in cm, as the presets)
    "test1": (0.0, 0.0, 19.32), "test3": (0.0, 0.5, 19.32), "test4": (0.0, -0.5, 19.32),
    "line_tau0": (0.0, 100 / 199, 19.32), "garnier": (10 / 23, 0.0, 19.32),
}

def run(name, tau, omega, rho0):
    h = heat_solve(au_heat_kwargs(tau=tau), 0.0); ode = HeatODE(h)
    ps = PistonShock(rho0=rho0, omega=omega, p0=h.Pf * h.A ** h.a3 * h.B ** h.b3, tau=h.c3, gamma=1.25); ps.find_xsi_s_bisect()
    c_u = (h.c3 + omega) / (2 - omega); gamma = c_u - h.c2
    f1 = ode.solve_first_order(gamma)
    out = dict(name=name, tau=tau, omega=omega, rho0=rho0, c_u=c_u, c2=h.c2, gamma=gamma, xi_f=h.xsi_f, Pf=h.Pf,
               dPf_dg=f1["dPf"], dxif_dg=f1["dxi_f"], times_ns=[0.5, 2, 10, 50], g=[], eps=[], dPf_rel=[], dmf_rel=[])
    for tn in out["times_ns"]:
        t = tn * NS
        g = c_u * ps.piston_velocity(time=t) / h.u_scale(t)
        out["g"].append(g); out["eps"].append(h.ablated_mass(time=t) / ps.shocked_mass(time=t))
        out["dPf_rel"].append(g * f1["dPf"] / h.Pf); out["dmf_rel"].append(g * f1["dxi_f"] / h.xsi_f)
    print(f"{name:10s} gamma={gamma:+.4f} c_u={c_u:+.4f} dPf/dg={f1['dPf']:+.5f} dxi_f/dg={f1['dxi_f']:+.5f} | "
          + " ".join(f"[{tn}ns eps={e:.3f} g={g:+.4f} dPf/Pf={dp:+.4f} dm_f/m_f={dm:+.5f}]"
                     for tn, e, g, dp, dm in zip(out['times_ns'], out['eps'], out['g'], out['dPf_rel'], out['dmf_rel'])), flush=True)
    return out

if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or list(CASES)
    res = {}
    p = OUT / "heat_first_order.json"
    if p.exists(): res = json.load(open(p))
    for nm in names:
        res[nm] = run(nm, *CASES[nm])
        json.dump(res, open(p, "w"), indent=1)
