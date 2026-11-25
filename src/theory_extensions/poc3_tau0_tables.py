"""POC-3 at tau = 0: universal 2T boundary functions from the well-resolved Test 1 chi sweep (h/2, Dirichlet, chi = 0.3, 1, 3),
at the heating-cutoff marker (Q < 0.01), each track normalised to the analytic S-M front (m_f(t), P_f(t)) and divided by the
chi = 1000 track (smoothed).  Applied (a) in-sample to Test 1 and (b) to Test 3 (omega = +1/2), whose existing cold-start runs
(misalignment/test3_on_the_solver: 1T, 2T chi = 1, 10, 100, 1000; Marshak paper bath) give the shock and the adiabat.
Usage: python poc3_tau0_tables.py"""
import _paths, glob, json  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from target_hydro import TargetHydro, shock_mass
S = _paths.RESULTS / "poc2" / "sim"; OUT = _paths.RESULTS / "poc3"; T3 = _paths.REPO / "results" / "misalignment" / "test3_on_the_solver" / "runs"
import os
L1, EX, KQ = 101.0, 79 / 96, 1
MK = os.environ.get("MARKER", "fmarker")      # fmarker (flux, robust) | marker (local Q)
h = heat_solve(au_heat_kwargs(tau=0.0), 0.0)
mf = lambda t: h.ablated_mass(time=t); pf = lambda t: h.Pf * h.p_scale(t)

def track(test, chi):
    tag = ("" if chi == 1000 else f"_chi{chi:g}") + "_h2"
    fs = sorted(glob.glob(str(S / f"{test}_Dirichlet{tag}_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
    d = [np.load(f) for f in fs]
    t = np.concatenate([x["series_t"] for x in d]); mk = np.concatenate([x[MK] for x in d])[:, KQ]
    ms = np.concatenate([x["m_shock"] for x in d])
    ok = np.isfinite(mk[:, 0]) & (t > 1e-12); o = np.argsort(t[ok])
    t, nm, npp = t[ok][o], (mk[ok, 0] / mf(t[ok]))[o], (mk[ok, 1] / pf(t[ok]))[o]
    sm = lambda y, w=6: np.array([np.median(y[max(0, i - w):i + w + 1]) for i in range(y.size)])
    return t, sm(nm), sm(npp), ms

t0, nm0, np0, _ = track("test1", 1000)
L_all, PSI_all, PHI_all = [], [], []
for chi in (0.3, 1, 3):
    t, nm, npp, _ = track("test1", chi)
    L_all.append(chi * L1 * (t / 1e-9) ** EX); PSI_all.append(nm / np.interp(t, t0, nm0)); PHI_all.append(npp / np.interp(t, t0, np0))
L_all, PSI_all, PHI_all = map(np.concatenate, (L_all, PSI_all, PHI_all))
edges = np.geomspace(L_all.min(), L_all.max(), 40); Lc, PSI, PHI = [], [], []
for a, b in zip(edges[:-1], edges[1:]):
    s = (L_all >= a) & (L_all < b)
    if s.sum() >= 3: Lc.append(np.sqrt(a * b)); PSI.append(np.median(PSI_all[s])); PHI.append(np.median(PHI_all[s]))
Lc, PSI, PHI = map(np.array, (Lc, PSI, PHI))
tab = lambda L, Y: float(np.interp(np.log(max(L, 1e-30)), np.log(Lc), Y, left=Y[0], right=1.0 + (Y[-1] - 1.0) * Lc[-1] / max(L, Lc[-1])))
print("table: " + "  ".join(f"L={L:.3g}: psi={a:.3f} phi={b:.3f}" for L, a, b in list(zip(Lc, PSI, PHI))[::5]))
# 1T boundary of the model = the chi = 1000 marker track itself, as a smooth function of t (normalised -> scale back)
n1m = lambda t: float(np.interp(np.log(t), np.log(t0), nm0)); n1p = lambda t: float(np.interp(np.log(t), np.log(t0), np0))

def model(omega, chi, times, m_max, n_cells=4000):
    psi = (lambda t: tab(chi * L1 * (t / 1e-9) ** EX, PSI)) if chi else (lambda t: 1.0)
    phi = (lambda t: tab(chi * L1 * (t / 1e-9) ** EX, PHI)) if chi else (lambda t: 1.0)
    th = TargetHydro(rho0=19.32, omega=omega, gamma=1.25, m_front=lambda t: mf(t) * n1m(t) * psi(t),
                     p_front=lambda t, v, m: pf(t) * n1p(t) * phi(t), m_max=m_max, n_cells=n_cells, front="massless")
    snaps, _ = th.run(times)
    return th, snaps

out = dict(table=dict(Lambda=Lc.tolist(), Psi=PSI.tolist(), Phi=PHI.tolist()))
# (a) Test 1 in sample
times = np.array([0.25, 0.5, 1.0, 2.0]) * 1e-9
th, s1 = model(0.0, 0, times, 1.3 * 2.05e-2)
ms1 = np.array([shock_mass(s["M"], s["v"], np.diff(s["M"]) / np.diff(th.initial_position(s["M"]))) for s in s1])
_, _, _, _ = track("test1", 1000)
for chi in (0.3, 1, 3):
    th, s2 = model(0.0, chi, times, 1.3 * 2.05e-2)
    ms2 = np.array([shock_mass(s["M"], s["v"], np.diff(s["M"]) / np.diff(th.initial_position(s["M"]))) for s in s2])
    tag = "_chi%g_h2" % chi
    def simr(tag):
        fs = sorted(glob.glob(str(S / f"test1_Dirichlet{tag}_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
        t = np.concatenate([np.load(f)["series_t"] for f in fs]); m = np.concatenate([np.load(f)["m_shock"] for f in fs]); o = np.argsort(t)
        return np.interp(times, t[o], m[o])
    r_sim = simr(tag) / simr("_h2")
    print(f"test1 chi={chi:<4g} 2T/1T m_s model " + " ".join(f"{x:.4f}" for x in ms2 / ms1) + " | sim " + " ".join(f"{x:.4f}" for x in r_sim), flush=True)
    out[f"test1_{chi:g}"] = dict(model=(ms2 / ms1).tolist(), sim=r_sim.tolist())
json.dump(out, open(OUT / f"tau0_tables_{MK}.json", "w"), indent=1)
