"""Consolidated benchmark: Shussman-Menahem (patched, 1T) vs the extended model, against rad-hydro (Dirichlet T_s),
shock position m_s, sim/model.
  Tests 1, 4 (tau = 0): extended = POC-2 (first-order heat side + target driven at the moving front, swallowing jump)
                        x 2T boundary tables Psi, Phi(Lambda) built on Test 1 (flux marker; transferred to Test 4).
  Garnier point (rho0 = 2): extended = POC-1 coupled x universal 2T tables (from poc3_universal_drive.json).
Writes results/theory_extensions/benchmark.json and prints the table."""
import _paths, glob, json, os, sys  # noqa
import numpy as np
os.environ.setdefault("MARKER", "fmarker")
src = open(_paths.SRC / "theory_extensions" / "poc3_tau0_tables.py").read().split("out = dict(table")[0]
exec(compile(src, "poc3_tau0_tables", "exec"))          # tables PSI, PHI(Lambda), heat solver h, mf, pf, track()
from piston_shock import PistonShock
from target_hydro import TargetHydro, shock_mass
H = json.load(open(_paths.RESULTS / "poc2" / "heat_first_order.json"))
times = np.array([0.5, 1.0, 2.0]) * 1e-9
rows = []

def sim_ms(test, chi):
    tag = ("" if chi == 1000 else f"_chi{chi:g}") + "_h2"
    fs = sorted(glob.glob(str(S / f"{test}_Dirichlet{tag}_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
    t = np.concatenate([np.load(f)["series_t"] for f in fs]); m = np.concatenate([np.load(f)["m_shock"] for f in fs])
    ok = np.isfinite(m); o = np.argsort(t[ok]); return np.interp(times, t[ok][o], m[ok][o])

for test, om in (("test1", 0.0), ("test4", -0.5)):
    ps = PistonShock(rho0=19.32, omega=om, p0=h.Pf * h.A ** h.a3 * h.B ** h.b3, tau=h.c3, gamma=1.25); ps.find_xsi_s_bisect()
    sm = np.array([ps.shocked_mass(time=t) for t in times])
    F = H[test]; dP = F["dPf_dg"] / h.Pf; g = lambda t: F["g"][1] * (t / 2e-9) ** F["gamma"]; a_m = -h.c
    def ext(chi):
        psi = (lambda t: tab(chi * L1 * (t / 1e-9) ** EX, PSI)) if chi < 1000 else (lambda t: 1.0)
        phi = (lambda t: tab(chi * L1 * (t / 1e-9) ** EX, PHI)) if chi < 1000 else (lambda t: 1.0)
        th = TargetHydro(rho0=19.32, omega=om, gamma=1.25, m_front=lambda t: mf(t) * psi(t),
                         p_front=lambda t, v, m: phi(t) * (pf(t) * (1 + g(t) * dP) - (a_m * m / t) ** 2 * v),
                         m_max=1.3 * sm[-1] * 1.05, n_cells=3000, front="massless")
        snaps, _ = th.run(times)
        return np.array([shock_mass(s["M"], s["v"], np.diff(s["M"]) / np.diff(th.initial_position(s["M"]))) for s in snaps])
    for chi in (1000, 3, 1, 0.3):
        sim = sim_ms(test, chi); e = ext(chi)
        rows.append(dict(case=test, chi=chi, t_ns=(times * 1e9).tolist(), SM=(sim / sm).tolist(), extended=(sim / e).tolist()))
        print(f"{test:6s} chi={chi:<5g} sim/S-M " + " ".join(f"{x:.3f}" for x in sim / sm) + " | sim/extended " + " ".join(f"{x:.3f}" for x in sim / e), flush=True)

# Garnier point (from the POC-3 universal-drive run; S-M = patched PistonShock at the same rho0)
U = json.load(open(_paths.RESULTS / "poc3" / "universal_drive_garnier.json"))
js = json.load(open(_paths.RESULTS / "poc1" / "runs" / "tau0.4348_rho0_2.json"))
tg = np.array([0.05, 0.1, 0.15, 0.2, 0.25]); smg = js["patched"]["m_s"] * tg ** (31 / 23)
rows.append(dict(case="garnier", chi=1000, t_ns=tg.tolist(), SM=(np.array(U["sim_1T"]) / smg).tolist(), extended=(np.array(U["sim_1T"]) / np.array(U["model_1T"])).tolist()))
print(f"garnier chi=1000  sim/S-M " + " ".join(f"{x:.3f}" for x in rows[-1]["SM"][2:]) + " | sim/extended " + " ".join(f"{x:.3f}" for x in rows[-1]["extended"][2:]))
for chi in ("0.3", "1", "3", "10"):
    if chi in U:
        sim = np.array(U[chi]["sim"]); mod = np.array(U[chi]["model"])
        rows.append(dict(case="garnier", chi=float(chi), t_ns=tg.tolist(), SM=(sim / smg).tolist(), extended=(sim / mod).tolist()))
        print(f"garnier chi={chi:<5s} sim/S-M " + " ".join(f"{x:.3f}" for x in (sim / smg)[2:]) + " | sim/extended " + " ".join(f"{x:.3f}" for x in (sim / mod)[2:]))
json.dump(rows, open(_paths.RESULTS / "benchmark.json", "w"), indent=1)
