"""The exact 2T self-similar ablation family (Au EOS and Rosseland opacity, tau = 0, synthetic Planck law
kP ~ rho^(89/50) T^-3/2) for a range of the coupling constant L.  -> results/continuation/paper2/family.json"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from twoT_selfsimilar import TwoTWave, solve_wave, integrate
import _paths  # noqa
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
import numpy as np
OUT = _paths.REPO / "results/continuation/paper2"; OUT.mkdir(parents=True, exist_ok=True)
h = heat_solve(au_heat_kwargs(0.0), 0.0)
Ls = [float(x) for x in sys.argv[1:]] or [1e6, 3e5, 1e5, 3e4, 1e4, 3e3, 1e3, 300, 100, 30, 10]
p = OUT / "family.json"
res = json.load(open(p)) if p.exists() else {}
xg, Pg = h.xsi_f, h.Pf
for L in sorted(Ls, reverse=True):
    key = f"{L:g}"
    if key in res:
        xg, Pg = res[key]["xi_f"], res[key]["Pf"]; continue
    w = TwoTWave(h, L); t0 = time.time()
    print(f"L = {L:g}", flush=True)
    r = solve_wave(w, xg, Pg)
    s = integrate(w, r["xi_f"], r["Pf"], dense=True)
    y = np.linspace(1e-6, 1 - 1e-9, 2000) * r["xi_f"]
    y = y[y >= s.t[-1]]
    Y = s.sol(y)
    Th = w.theta(Y[2], Y[0])
    res[key] = dict(L=L, lamP=w.lamP, xi_f=r["xi_f"], Pf=r["Pf"], xi_f_1T=h.xsi_f, Pf_1T=h.Pf, W0err=r["W0err"],
                    P_surface=float(s.y[2, -1]), secs=time.time() - t0,
                    prof=dict(xi=y.tolist(), V=Y[0].tolist(), U=Y[1].tolist(), P=Y[2].tolist(), S=Y[3].tolist(),
                              W=Y[4].tolist(), Theta=Th.tolist()))
    print(f"  xi_f/1T={r['xi_f']/h.xsi_f:.6f}  Pf/1T={r['Pf']/h.Pf:.6f}  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(res, open(p, "w"))
    xg, Pg = r["xi_f"], r["Pf"]
