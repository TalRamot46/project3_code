"""Exact 2T self-similar solution vs rad-hydro (twoT_sim.py runs).  python twoT_compare.py  -> paper2/compare.json"""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from twoT_selfsimilar import TwoTWave, integrate
import _paths  # noqa
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from piston_shock import PistonShock
import numpy as np
R = _paths.REPO / "results/continuation/paper2"
h = heat_solve(au_heat_kwargs(0.0), 0.0)
F = json.load(open(R / "family.json"))


def scales(t):
    M = h.A ** (-h.a) * h.B ** (-h.b) * t ** (-h.c)
    vs = h.A ** h.a1 * h.B ** h.b1 * t ** h.c1
    ps = h.A ** h.a3 * h.B ** h.b3 * t ** h.c3
    return M, vs, ps, h.Tb * t ** h.tau


def model(L, t):
    f = F[f"{L:g}"]; p = f["prof"]
    M, vs, ps, Ts = scales(t)
    xi = np.array(p["xi"]); Th = np.array(p["Theta"])
    out = dict(m=xi * M, rho=1 / (np.array(p["V"]) * vs), p=np.array(p["P"]) * ps, Tm=Th * Ts,
               Tr=np.array(p["W"]) ** 0.25 * Ts, u=None)
    j = np.where(Th >= 0.3)[0][-1]
    out["m_heat"] = float(np.interp(0.3, Th[j:j + 2][::-1], xi[j:j + 2][::-1]) * M)
    out["m_f"] = f["xi_f"] * M
    ps_ = PistonShock(rho0=19.32, omega=0.0, p0=f["Pf"] * h.A ** h.a3 * h.B ** h.b3, tau=h.c3, gamma=1.25)
    ps_.find_xsi_s_bisect()
    out["m_s"] = float(np.ravel(ps_.shocked_mass(time=t))[0]); out["shock"] = ps_
    return out


def sim_fronts(d, Ts):
    m = d["m"]; mc = m - 0.5 * np.diff(m, prepend=0.0)
    Tm = d["T_material"]; rho = d["rho"]
    hot = np.where(Tm > 0.3 * Ts)[0]; jh = hot[-1]
    m_heat = float(np.interp(0.3 * Ts, [Tm[jh + 1], Tm[jh]], [mc[jh + 1], mc[jh]]))
    sh = np.where(rho > 1.5 * 19.32)[0]; m_shock = float(mc[sh[-1]])
    return m_heat, m_shock


res = {}
for L in (100, 1000, 10000):
    for tag in (f"L{L}", f"L{L}_h2"):
        files = sorted(glob.glob(str(R / "sim" / f"{tag}_[0-9]*ns.npz")))
        files = [f for f in files if "state" not in f]
        if not files or f"{L:g}" not in F: continue
        rows = []
        for fn in files:
            d = np.load(fn); t = float(d["t"]); M, vs, ps, Ts = scales(t)
            mh, ms = sim_fronts(d, Ts); mo = model(L, t)
            rows.append(dict(t_ns=t * 1e9, m_heat_sim=mh, m_heat_model=mo["m_heat"], m_shock_sim=ms, m_shock_model=mo["m_s"],
                             m_shock_1T=None, Tm0_sim=float(d["T_material"][0] / Ts), Tm0_model=float(mo["Tm"][0] / Ts)))
            print(f"{tag} t={t*1e9:.2f}ns  heat sim/model={mh/mo['m_heat']:.4f}  shock sim/model={ms/mo['m_s']:.4f}  "
                  f"Tm(0)/Ts sim={rows[-1]['Tm0_sim']:.3f} model={rows[-1]['Tm0_model']:.3f}", flush=True)
        res[tag] = rows
json.dump(res, open(R / "compare.json", "w"), indent=1)
