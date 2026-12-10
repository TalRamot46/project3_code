"""Binary EOS (r1 = 0.25 ablated, r2 shocked): patched S-M and the first-order model of Paper I vs binary-EOS rad-hydro.
    python binary_compare.py -> results/continuation/binary/compare.json"""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory_extensions"))
import _paths  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from heat_first_order import HeatODE
from piston_shock import PistonShock
from target_hydro import TargetHydro, shock_mass
R = _paths.REPO / "results/continuation/binary"
h = heat_solve(au_heat_kwargs(0.0), 0.0); ode = HeatODE(h)
TS = h.Tb; RHO0 = 19.32
OM = {"test1": 0.0, "test4": -0.5}


def sim_fronts(d, omega):
    m = d["m"]; mc = m - 0.5 * np.diff(m, prepend=0.0); Tm = d["T_material"]; rho = d["rho"]
    hot = np.where(Tm > 0.3 * TS)[0]; jh = hot[-1]
    m_heat = float(np.interp(0.3 * TS, [Tm[jh + 1], Tm[jh]], [mc[jh + 1], mc[jh]]))
    x0 = ((1 - omega) * mc / RHO0) ** (1 / (1 - omega)); rho_i = RHO0 * x0 ** (-omega)
    sh = np.where(rho > 1.2 * rho_i)[0]; m_shock = float(mc[sh[-1]])
    return m_heat, m_shock


out = {}
for test in ("test1", "test4"):
    om = OM[test]
    c_u = (h.c3 + om) / (2 - om); gamma = c_u - h.c2
    f1 = ode.solve_first_order(gamma); dPrel = f1["dPf"] / h.Pf
    for r2, suf in ((0.25, ""), (0.8, ""), (2.1, ""), (0.8, "_Tsw30"), (2.1, "_Tsw30")):
        files = sorted(f for f in glob.glob(str(R / "sim" / f"{test}_r{r2:g}{suf}_[0-9]*ns.npz")) if "state" not in f)
        if not files: continue
        G = 1 + r2
        ps = PistonShock(rho0=RHO0, omega=om, p0=h.Pf * h.A ** h.a3 * h.B ** h.b3, tau=h.c3, gamma=G); ps.find_xsi_s_bisect()
        times = np.array([float(np.load(f)["t"]) for f in files])
        mf = lambda t: h.ablated_mass(time=t); pf = lambda t: h.Pf * h.p_scale(t)
        g = lambda t: c_u * ps.piston_velocity(time=t) / h.u_scale(t)
        th = TargetHydro(rho0=RHO0, omega=om, gamma=G, m_front=mf,
                         p_front=lambda t, v, m: pf(t) * (1 + g(t) * dPrel) - (-h.c * m / t) ** 2 * v,
                         m_max=1.4 * ps.shocked_mass(time=times[-1]), n_cells=3000, front="massless")
        snaps, _ = th.run(times)
        gen = [float(shock_mass(s["M"], s["v"], np.diff(s["M"]) / np.diff(th.initial_position(s["M"])))) for s in snaps]
        rows = []
        for f, t, mg in zip(files, times, gen):
            mh, ms = sim_fronts(np.load(f), om); msm = float(np.ravel(ps.shocked_mass(time=t))[0])
            rows.append(dict(t_ns=t * 1e9, eps=mf(t) / msm, m_heat_sim=mh, m_f=mf(t), m_shock_sim=ms, m_shock_SM=msm, m_shock_gen=mg))
            print(f"{test} r2={r2}{suf}: t={t*1e9:.1f} eps={mf(t)/msm:.3f}  heat sim/SM={mh/mf(t):.4f}  shock sim/SM={ms/msm:.4f}  sim/1st={ms/mg:.4f}", flush=True)
        out[f"{test}_r{r2:g}{suf}"] = dict(test=test, r2=r2, Tsw_eV=30 if suf else 10, gamma=gamma, c_u=c_u, rows=rows)
json.dump(out, open(R / "compare.json", "w"), indent=1)
