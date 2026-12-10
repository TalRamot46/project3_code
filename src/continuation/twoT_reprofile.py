"""Re-store the family profiles on a geometric grid (dense output from the converged xi_f, Pf)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from twoT_selfsimilar import TwoTWave, integrate
import _paths  # noqa
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
import numpy as np
p = _paths.REPO / "results/continuation/paper2/family.json"; F = json.load(open(p))
h = heat_solve(au_heat_kwargs(0.0), 0.0)
for key, f in F.items():
    w = TwoTWave(h, f["L"]); s = integrate(w, f["xi_f"], f["Pf"], dense=True)
    y = np.concatenate([np.geomspace(1e-6, 0.9, 900), 1 - np.geomspace(0.1, 1e-7, 400)]) * f["xi_f"]
    y = y[(y >= s.t[-1]) & (y <= s.t[0])]; Y = s.sol(y)
    f["prof"] = dict(xi=y.tolist(), V=Y[0].tolist(), U=Y[1].tolist(), P=Y[2].tolist(), S=Y[3].tolist(), W=Y[4].tolist(),
                     Theta=w.theta(Y[2], Y[0]).tolist())
    print(key, len(y), flush=True)
json.dump(F, open(p, "w"))
