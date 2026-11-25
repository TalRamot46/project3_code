"""POC-3 predictive 2T model at the Garnier point.
The adiabatic target starts at the density peak; 2T enters only through its position and pressure, which are
universal functions of Lambda = chi * 112 (t/ns)^{32/23}:
   Psi(Lambda) = m_rhomax / m_rhomax,1T ,   Phi(Lambda) = p_rhomax / p_rhomax,1T.
Tables from the TRAINING runs (default chi = 1 and 10); the model = POC-1 coupled 1T front (m_f, target-side p+)
times (Psi, Phi), driving the exact target hydro.  Predictions for the other chi are out of sample.
Usage: python poc3_universal_drive.py [train chis, comma] [test chis...]"""
import _paths, glob, json, sys  # noqa
import numpy as np
from target_hydro import TargetHydro, shock_mass
S = _paths.RESULTS / "poc1" / "sim"; OUT = _paths.RESULTS / "poc3"
A_M, A_P, L1, EX = 31 / 23, 16 / 23, 112.0, 32 / 23
js = json.load(open(_paths.RESULTS / "poc1" / "runs" / "tau0.4348_rho0_2.json")); C = js["coupled"]
mf_c = lambda t: C["m_f"] * (t / 1e-9) ** A_M
pp_c = lambda t: C["p_plus"] * (t / 1e-9) ** A_P      # 1T coupled target-side front pressure (POC-1, jump included)

def ser(tag):
    d = [np.load(f) for f in sorted(glob.glob(str(S / f"rho2_N300{tag}_0.*ns_series.npz")))]
    return {k: np.concatenate([x[k] for x in d]) for k in ("t", "m_rhomax", "p_rhomax", "m_shock")}

ref = ser("")
def ratios(chi):
    d = ser(f"_chi{chi:g}"); t = d["t"]; ok = t > 3e-13
    if NORM == "analytic":       # relative to the POC-1 coupled 1T front (m_f, p+): no noisy 1T density-peak track
        psi = d["m_rhomax"][ok] / mf_c(t[ok]); phi = d["p_rhomax"][ok] / pp_c(t[ok])
    else:
        o = np.argsort(ref["t"])
        psi = d["m_rhomax"][ok] / np.interp(t[ok], ref["t"][o], ref["m_rhomax"][o])
        phi = d["p_rhomax"][ok] / np.interp(t[ok], ref["t"][o], ref["p_rhomax"][o])
    return chi * L1 * (t[ok] / 1e-9) ** EX, psi, phi, d

import os
NORM = os.environ.get("NORM", "analytic")
train = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["1", "10"])]
test = [float(x) for x in (sys.argv[2:] or ["0.3", "1", "3", "10"])]
L_all, psi_all, phi_all = [], [], []
for chi in train:
    L, psi, phi, _ = ratios(chi); L_all.append(L); psi_all.append(psi); phi_all.append(phi)
L_all, psi_all, phi_all = map(np.concatenate, (L_all, psi_all, phi_all))
edges = np.geomspace(L_all.min(), L_all.max(), 70); Lc, PSI, PHI = [], [], []
for a, b in zip(edges[:-1], edges[1:]):
    s = (L_all >= a) & (L_all < b)
    if s.sum() >= 3:
        Lc.append(np.sqrt(a * b)); PSI.append(np.median(psi_all[s])); PHI.append(np.median(phi_all[s]))
Lc, PSI, PHI = map(np.array, (Lc, PSI, PHI))
tab = lambda L, Y: float(np.interp(np.log(L), np.log(Lc), Y, left=Y[0], right=1.0 + (Y[-1] - 1.0) * Lc[-1] / max(L, Lc[-1])))
times = np.array([0.05, 0.1, 0.15, 0.2, 0.25]) * 1e-9

def run_model(chi):
    Lam = lambda t: max(chi * L1 * (t / 1e-9) ** EX, 1e-12) if chi else np.inf
    psi = (lambda t: 1.0) if not chi else (lambda t: tab(Lam(t), PSI))
    phi = (lambda t: 1.0) if not chi else (lambda t: tab(Lam(t), PHI))
    mb = lambda t: mf_c(t) * psi(t)
    th = TargetHydro(rho0=2.0, omega=0.0, gamma=1.25, m_front=mb,
                     p_front=lambda t, v, m: pp_c(t) * phi(t),     # Phi is a target-side (density-peak) ratio
                     m_max=1.25 * C["m_s"] * 0.25 ** A_M, n_cells=3000, front="massless")
    snaps, _ = th.run(times, t_start=1e-14)
    return np.array([shock_mass(s_["M"], s_["v"], np.full(s_["v"].size, 2.0)) for s_ in snaps])

m1T = run_model(0)
sim1T = np.interp(times, *[a[np.argsort(ref["t"])] for a in (ref["t"], ref["m_shock"])])
out = dict(train=train, table=dict(Lambda=Lc.tolist(), Psi=PSI.tolist(), Phi=PHI.tolist()), model_1T=m1T.tolist(), sim_1T=sim1T.tolist())
print("1T model/sim: " + " ".join(f"{a/b:.4f}" for a, b in zip(m1T, sim1T)))
for chi in test:
    m2 = run_model(chi); d = ser(f"_chi{chi:g}"); o = np.argsort(d["t"])
    s2 = np.interp(times, d["t"][o], d["m_shock"][o])
    tag = "train" if chi in train else "TEST "
    out[f"{chi:g}"] = dict(model=m2.tolist(), sim=s2.tolist())
    print(f"chi={chi:<4g} [{tag}] m_s 2T/1T  model " + " ".join(f"{x:.4f}" for x in m2 / m1T) + " | sim " + " ".join(f"{x:.4f}" for x in s2 / sim1T)
          + " | model/sim absolute " + " ".join(f"{a/b:.4f}" for a, b in zip(m2, s2)), flush=True)
json.dump(out, open(OUT / "universal_drive_garnier.json", "w"), indent=1)
