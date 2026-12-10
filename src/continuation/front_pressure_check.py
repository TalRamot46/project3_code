"""Front-pressure diagnostic: sim dense-side front pressure p_dense(t) vs S-M p_f, first-order p_f(1+g dPf/Pf),
and the target-side value after the swallowing jump, p_f(1+g dPf/Pf) - mdot_f^2 V+ (V+ from the patched piston at m_f)."""
import sys, json, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory_extensions"))
import _paths  # noqa
import numpy as np
from paper1_tests import kwargs_of, SIM, PKL, REPO
from coupled_critical import heat_solve
for test in sys.argv[1:]:
    J = json.load(open(REPO / f"results/continuation/paper1/tests_{test}.json"))
    s = pickle.load(open(REPO / "results/patching_poc" / f"solver_{PKL[test]}.pkl", "rb"))
    ps = s.shock_solver
    kw, tg = kwargs_of(test); h = heat_solve(kw, 0.0)
    d = np.load(SIM[test], allow_pickle=True); st = d["series_t"]
    print(test)
    for tn, g in zip(J["times_ns"], J["g"]):
        t = tn * 1e-9; j = int(np.argmin(abs(st - t)))
        pf = h.Pf * h.p_scale(t); mf = h.ablated_mass(time=t)
        r = ps.solve(mass=np.array([mf * 1.0001]), time=t)
        Vp = 1 / float(np.ravel(r["density"])[0]); md = -h.c * mf / t
        p1 = pf * (1 + g * J["dPf_dg"] / J["Pf"]); pj = p1 - md ** 2 * Vp
        print(f"  {tn:5g} ns  sim p_dense / [S-M p_f, f1, f1-jump] = {d['p_dense'][j]/pf:.4f} {d['p_dense'][j]/p1:.4f} {d['p_dense'][j]/pj:.4f}   jump/p_f={md**2*Vp/pf:.4f}")
