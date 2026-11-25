"""POC-2: compare the 1T-limit (chi = 1000, Dirichlet) runs of Tests 1 and 4 with the patched solver and with the
first-order body-force prediction for the front pressure, dPf/Pf = g(t) dPf/dg."""
import _paths, json, glob, sys  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from piston_shock import PistonShock
R = _paths.RESULTS / "poc2"
H = json.load(open(R / "heat_first_order.json"))
h = heat_solve(au_heat_kwargs(tau=0.0), 0.0)
out = {}
for test, om in (("test4", -0.5), ("test1", 0.0)):
    ps = PistonShock(rho0=19.32, omega=om, p0=h.Pf * h.A ** h.a3 * h.B ** h.b3, tau=h.c3, gamma=1.25); ps.find_xsi_s_bisect()
    F = H[test]; rows = []
    for f in sorted(glob.glob(str(R / "sim" / f"{test}_Dirichlet_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6])):
        d = np.load(f); t = float(d["t"])
        mc = d["m"] - 0.5 * np.diff(d["m"], prepend=0.0)
        mh = float(d["m_heat"][-1]); p_front = float(np.interp(mh, mc, d["p"]))
        pf0 = h.Pf * h.p_scale(t); mf0 = h.ablated_mass(time=t); ms0 = ps.shocked_mass(time=t)
        g = F["g"][1] * (t / 2e-9) ** F["gamma"]                         # g ~ t^gamma, anchored at 2 ns
        eps = mf0 / ms0
        rows.append(dict(t_ns=t * 1e9, eps=eps, g=g, p_sim=p_front / pf0, p_pred=1 + g * F["dPf_dg"] / h.Pf,
                         mh_sim=mh / mf0, mf_pred=1 + g * F["dxif_dg"] / h.xsi_f, ms_sim=float(d["m_shock"][-1]) / ms0))
    out[test] = rows
    print(test, f"(gamma={F['gamma']:+.4f}, dPf/dg={F['dPf_dg']:+.4f})")
    for r in rows[::max(1, len(rows) // 8)] + [rows[-1]]:
        print(f"  t={r['t_ns']:5.2f} eps={r['eps']:.3f} | p_front sim/patched={r['p_sim']:.4f} first-order pred={r['p_pred']:.4f} | "
              f"heat front sim/solver={r['mh_sim']:.4f} (pred {r['mf_pred']:.4f}; (sim-1)/eps^2={(r['mh_sim']-1)/r['eps']**2:.3f}) | m_s sim/patched={r['ms_sim']:.4f}")
json.dump(out, open(R / "compare_tests.json", "w"), indent=1)
