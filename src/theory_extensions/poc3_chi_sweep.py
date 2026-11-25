"""POC-3 step 3a: chi sweep at the Garnier point (rho0 = 2, Dirichlet T_r(0)), t = 0.25 ns.
(1) interior gap (T_r - T_m)/T against the slaved prediction theta = H/(4 chi c a kappa_P T^4) on the 1T profile;
(2) heat-region pressure, heat front and shock vs chi (should be linear in 1/chi when Lambda >> 1)."""
import _paths, json  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from poc3_lambda_map import profile_map
R = _paths.RESULTS / "poc1" / "sim"; OUT = _paths.RESULTS / "poc3"
h = heat_solve(au_heat_kwargs(tau=10 / 23), 0.0)
t = 0.25e-9; mf = h.ablated_mass(time=t)
ys = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95])
ref = np.load(R / "rho2_N300_0.250ns.npz")
mc_ref = ref["m"] - 0.5 * np.diff(ref["m"], prepend=0.0)
res = {}
for chi in (100, 10, 3, 1):
    d = np.load(R / f"rho2_N300_chi{chi:g}_0.250ns.npz"); mc = d["m"] - 0.5 * np.diff(d["m"], prepend=0.0)
    gap = np.interp(ys * mf, mc, (d["T_rad"] - d["T_material"]) / d["T_material"])
    pm = profile_map(h, t, chi=chi, ys=ys)
    p_ratio = np.interp(ys * mf, mc, d["p"]) / np.interp(ys * mf, mc_ref, ref["p"])
    res[chi] = dict(y=ys.tolist(), gap_sim=gap.tolist(), gap_pred=pm["theta"].tolist(), p_ratio=p_ratio.tolist(),
                    mh_ratio=float(d["m_heat"]) / float(ref["m_heat"]), ms_ratio=float(d["m_shock"]) / float(ref["m_shock"]),
                    t_teq_median=float(np.median(profile_map(h, t, chi=chi)["t_teq"])))
    print(f"chi={chi:4g} (t/t_eq median {res[chi]['t_teq_median']:.3g}) | m_heat/1T={res[chi]['mh_ratio']:.4f} m_s/1T={res[chi]['ms_ratio']:.4f}")
    print("   gap sim : " + " ".join(f"{v:+.4f}" for v in gap))
    print("   gap pred: " + " ".join(f"{v:+.4f}" for v in pm["theta"]))
    print("   p/p_1T  : " + " ".join(f"{v:.4f}" for v in p_ratio))
json.dump(res, open(OUT / "chi_sweep_garnier.json", "w"), indent=1)
