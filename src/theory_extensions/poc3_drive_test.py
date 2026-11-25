"""POC-3: does 2T act on the shock only through the drive history?  Garnier point (rho0 = 2).
The exact target hydro (POC-2) is driven by the 1T coupled front pressure times the measured 2T drive factor
Phi(t) = p_chi/p_1T at m = 0.85 m_f (sim series), with the 1T front m_f(t) (2T changes it by < 1%).
Compare m_s(chi)/m_s(1T) from the target with the rad-hydro ratio."""
import _paths, glob, json, sys  # noqa
import numpy as np
from target_hydro import TargetHydro, shock_mass
S = _paths.RESULTS / "poc1" / "sim"; OUT = _paths.RESULTS / "poc3"
js = json.load(open(_paths.RESULTS / "poc1" / "runs" / "tau0.4348_rho0_2.json")); C = js["coupled"]
A_M, A_P = 31 / 23, 16 / 23
mf = lambda t: C["m_f"] * (t / 1e-9) ** A_M
ph = lambda t: C["p_f_heat"] * (t / 1e-9) ** A_P

def series(tag, k=3):
    fs = sorted(glob.glob(str(S / f"rho2_N300{tag}_0.*ns_series.npz")))
    t = np.concatenate([np.load(f)["t"] for f in fs]); p = np.concatenate([np.load(f)["p"][:, k] for f in fs])
    ms = np.concatenate([np.load(f)["m_shock"] for f in fs]); return t, p, ms

KY = int(sys.argv[1]) if len(sys.argv) > 1 else 3   # which y of the series (0.3, 0.5, 0.7, 0.85, 0.95)
tr, pr, msr = series("", KY)
times = np.array([0.05, 0.1, 0.15, 0.2, 0.25]) * 1e-9
out = {}
for chi in sys.argv[2:] or ["1", "3", "10"]:
    t, p, ms = series(f"_chi{chi}", KY)
    ok = t > 3e-12
    phi_t = t[ok]; phi = p[ok] / np.interp(t[ok], tr, pr)
    # smooth over the frame noise (running median in log t)
    phi_s = np.array([np.median(phi[max(0, i - 7):i + 8]) for i in range(phi.size)])
    Phi = lambda tt: float(np.interp(np.log(tt), np.log(phi_t), phi_s))
    a_mf = A_M
    res = {}
    for name, fac in (("1T", lambda tt: 1.0), ("2T", Phi)):
        th = TargetHydro(rho0=2.0, omega=0.0, gamma=1.25, m_front=mf,
                         p_front=lambda tt, v, m, fac=fac: ph(tt) * fac(tt) - (a_mf * m / tt) ** 2 * v,
                         m_max=1.25 * C["m_s"] * 0.25 ** A_M, n_cells=int(__import__("os").environ.get("NCELL", 3000)), front="massless")
        snaps, _ = th.run(times, t_start=1e-14)
        res[name] = [shock_mass(s_["M"], s_["v"], np.full(s_["v"].size, 2.0)) for s_ in snaps]
    model = np.array(res["2T"]) / np.array(res["1T"])
    simr = np.interp(times, t, ms) / np.interp(times, tr, msr)
    out[chi] = dict(t_ns=(times * 1e9).tolist(), model_ratio=model.tolist(), sim_ratio=simr.tolist(), model_1T_vs_coupled=(np.array(res["1T"]) / (C["m_s"] * (times / 1e-9) ** A_M)).tolist())
    print(f"chi={chi}: m_s(2T)/m_s(1T)  target driven by Phi(t): " + " ".join(f"{x:.4f}" for x in model) + " | rad-hydro: " + " ".join(f"{x:.4f}" for x in simr)
          + " | target-1T/coupled: " + " ".join(f"{x:.4f}" for x in out[chi]["model_1T_vs_coupled"]), flush=True)
json.dump(out, open(OUT / f"drive_test_garnier_y{KY}.json", "w"), indent=1)
