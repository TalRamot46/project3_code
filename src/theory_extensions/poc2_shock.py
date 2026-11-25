"""POC-2 shock side: target hydro driven at the moving front by the (first-order) heat solution; Tests 4 and 1.
Drives:  rigid   p_f (Menahem, massless front)            [legacy fix B]
         f1      p_f (1 + g dPf/Pf)                         [POC-2 heat side]
         f1+jump p_f (1 + g dPf/Pf) - mdot_f^2 V+            [+ swallowing-front jump]
         f1+jump+lead  as above with m_f (1 + 0.65 min(eps,0.5)^2) [sensitivity to the O(eps^2) front lead, empirical]
Usage: python poc2_shock.py test4 [n_cells]"""
import _paths, sys, json, glob, time  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from piston_shock import PistonShock
from target_hydro import TargetHydro, shock_mass
R = _paths.RESULTS / "poc2"; H = json.load(open(R / "heat_first_order.json"))
test = sys.argv[1] if len(sys.argv) > 1 else "test4"; ncell = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
om = {"test4": -0.5, "test1": 0.0}[test]; F = H[test]
h = heat_solve(au_heat_kwargs(tau=0.0), 0.0)
ps = PistonShock(rho0=19.32, omega=om, p0=h.Pf * h.A ** h.a3 * h.B ** h.b3, tau=h.c3, gamma=1.25); ps.find_xsi_s_bisect()
a_mf = -h.c
mf = lambda t: h.ablated_mass(time=t)
pf = lambda t: h.Pf * h.p_scale(t)
g = lambda t: F["g"][1] * (t / 2e-9) ** F["gamma"]
eps = lambda t: mf(t) / ps.shocked_mass(time=t)
dPrel = F["dPf_dg"] / h.Pf
times = np.array([0.5, 1, 2, 5, 10]) * 1e-9
sims = {}
for f in glob.glob(str(R / "sim" / "v1" / f"{test}_Dirichlet_[0-9]*ns.npz")):
    d = np.load(f); sims[round(float(d["t"]) * 1e9, 3)] = float(d["m_shock"][-1])
import os
COND = os.environ.get("COND", "0") == "1"
KPH = 100 * 1.60218e-12 / 1.380649e-16
cond = dict(g=1.0 / (7200 * KPH ** 1.5), alpha=1.5, lam=0.2, f=3.4e13 / KPH ** 1.6, beta=1.6, mu=0.14)
drives = {
    "rigid": (mf, lambda t, v, m: pf(t)),
    "f1": (mf, lambda t, v, m: pf(t) * (1 + g(t) * dPrel)),
    "f1+jump": (mf, lambda t, v, m: pf(t) * (1 + g(t) * dPrel) - (a_mf * m / t) ** 2 * v),
    "f1+jump+lead": (lambda t: mf(t) * (1 + 0.65 * min(eps(t), 0.5) ** 2), lambda t, v, m: pf(t) * (1 + g(t) * dPrel) - (a_mf * m / t) ** 2 * v),
}
out = dict(test=test, n_cells=ncell, times_ns=(times * 1e9).tolist(), sim={str(k): v for k, v in sims.items()}, patched=[ps.shocked_mass(time=t) for t in times])
for name, (mfun, pfun) in drives.items():
    w = time.time()
    th = TargetHydro(rho0=19.32, omega=om, gamma=1.25, m_front=mfun, p_front=pfun, m_max=1.4 * ps.shocked_mass(time=times[-1]), n_cells=ncell, front="massless")
    if COND: th.cond = cond
    snaps, _ = th.run(times)
    ms = []
    for s in snaps:
        rho_init = np.diff(s["M"]) / np.diff(th.initial_position(s["M"]))
        ms.append(shock_mass(s["M"], s["v"], rho_init))
    out[name] = ms
    print(f"{test} {name:14s} ({time.time()-w:4.0f}s): " + "  ".join(
        f"{tn:g}ns sim/model={sims.get(round(tn,3), np.nan)/m:.4f}" for tn, m in zip(times * 1e9, ms)), flush=True)
print(f"{test} patched        : " + "  ".join(f"{tn:g}ns sim/model={sims.get(round(tn,3), np.nan)/m:.4f}" for tn, m in zip(times * 1e9, out['patched'])))
json.dump(out, open(R / f"shock_side_{test}_N{ncell}{'_cond' if COND else ''}.json", "w"), indent=1)
