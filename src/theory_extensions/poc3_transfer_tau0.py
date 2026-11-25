"""POC-3 at tau = 0: the 2T drive functions Psi(Lambda), Phi(Lambda) at the start of the adiabatic target (density peak)
are measured on Test 1 (omega = 0) and transferred to Test 4 (omega = -1/2): the heat region does not see the target,
so the functions should carry over, and the exact target hydro supplies the target-dependent response.
Lambda = chi * 101 (t/ns)^{79/96}.  1T drive of each test = POC-2 (S-M heat front + body force f1 + swallowing jump)."""
import _paths, glob, json, sys  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from piston_shock import PistonShock
from target_hydro import TargetHydro, shock_mass
S = _paths.RESULTS / "poc2" / "sim"; OUT = _paths.RESULTS / "poc3"
H = json.load(open(_paths.RESULTS / "poc2" / "heat_first_order.json"))
L1, EX = 101.0, 79 / 96

def ser(test, chi):
    tag = "" if chi == 1000 else f"_chi{chi:g}"
    fs = sorted(glob.glob(str(S / f"{test}_Dirichlet{tag}_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
    d = [np.load(f) for f in fs]
    return {k: np.concatenate([x[k] for x in d]) for k in ("series_t", "m_rhomax", "p_rhomax", "m_shock")}

def smooth_track(t, y, w=9):
    o = np.argsort(t); t, y = t[o], y[o]; ok = np.isfinite(y) & (t > 0)
    t, y = t[ok], y[ok]
    return t, np.array([np.median(y[max(0, i - w):i + w + 1]) for i in range(y.size)])

train_chis = [0.3, 1, 3]
r1 = ser("test1", 1000); tr, mr = smooth_track(r1["series_t"], r1["m_rhomax"]); _, pr = smooth_track(r1["series_t"], r1["p_rhomax"])
L_all, PSI_all, PHI_all = [], [], []
for chi in train_chis:
    d = ser("test1", chi); t, m = smooth_track(d["series_t"], d["m_rhomax"]); _, p = smooth_track(d["series_t"], d["p_rhomax"])
    ok = t > 1e-12
    L_all.append(chi * L1 * (t[ok] / 1e-9) ** EX); PSI_all.append(m[ok] / np.interp(t[ok], tr, mr)); PHI_all.append(p[ok] / np.interp(t[ok], tr, pr))
L_all, PSI_all, PHI_all = map(np.concatenate, (L_all, PSI_all, PHI_all))
edges = np.geomspace(L_all.min(), L_all.max(), 50); Lc, PSI, PHI = [], [], []
for a, b in zip(edges[:-1], edges[1:]):
    s = (L_all >= a) & (L_all < b)
    if s.sum() >= 3: Lc.append(np.sqrt(a * b)); PSI.append(np.median(PSI_all[s])); PHI.append(np.median(PHI_all[s]))
Lc, PSI, PHI = map(np.array, (Lc, PSI, PHI))
tab = lambda L, Y: float(np.interp(np.log(max(L, 1e-30)), np.log(Lc), Y, left=Y[0], right=1.0 + (Y[-1] - 1.0) * Lc[-1] / max(L, Lc[-1])))
print("table: " + " ".join(f"L={L:.3g}:psi={a:.3f},phi={b:.3f}" for L, a, b in list(zip(Lc, PSI, PHI))[::6]))

h = heat_solve(au_heat_kwargs(tau=0.0), 0.0)
times = np.array([0.25, 0.5, 1.0, 2.0]) * 1e-9
out = dict(table=dict(Lambda=Lc.tolist(), Psi=PSI.tolist(), Phi=PHI.tolist()))
for test, om in (("test1", 0.0), ("test4", -0.5)):
    F = H[test]; dP = F["dPf_dg"] / h.Pf
    ps = PistonShock(rho0=19.32, omega=om, p0=h.Pf * h.A ** h.a3 * h.B ** h.b3, tau=h.c3, gamma=1.25); ps.find_xsi_s_bisect()
    g = lambda t: F["g"][1] * (t / 2e-9) ** F["gamma"]
    def model(chi):
        Lam = (lambda t: chi * L1 * (t / 1e-9) ** EX) if chi else None
        psi = (lambda t: tab(Lam(t), PSI)) if chi else (lambda t: 1.0)
        phi = (lambda t: tab(Lam(t), PHI)) if chi else (lambda t: 1.0)
        mb = lambda t: h.ablated_mass(time=t) * psi(t)
        a_m = -h.c
        th = TargetHydro(rho0=19.32, omega=om, gamma=1.25, m_front=mb,
                         p_front=lambda t, v, m: phi(t) * (h.Pf * h.p_scale(t) * (1 + g(t) * dP) - (a_m * m / t) ** 2 * v),
                         m_max=1.3 * ps.shocked_mass(time=times[-1]), n_cells=3000, front="massless")
        snaps, _ = th.run(times)
        rho_i = lambda s_: np.diff(s_["M"]) / np.diff(th.initial_position(s_["M"]))
        return np.array([shock_mass(s_["M"], s_["v"], rho_i(s_)) for s_ in snaps])
    m1 = model(0); r = ser(test, 1000); o = np.argsort(r["series_t"]); s1 = np.interp(times, r["series_t"][o], r["m_shock"][o])
    out[test] = dict(model_1T=m1.tolist(), sim_1T=s1.tolist())
    print(f"{test} 1T (POC-2) model/sim: " + " ".join(f"{a/b:.4f}" for a, b in zip(m1, s1)), flush=True)
    for chi in (0.3, 1, 3):
        m2 = model(chi); d = ser(test, chi); o = np.argsort(d["series_t"]); s2 = np.interp(times, d["series_t"][o], d["m_shock"][o])
        out[test][f"{chi:g}"] = dict(model=m2.tolist(), sim=s2.tolist())
        tag = "train" if test == "test1" else "TRANSFER"
        print(f"  {test} chi={chi:<4g}[{tag}] 2T/1T model " + " ".join(f"{x:.4f}" for x in m2 / m1) + " | sim " + " ".join(f"{x:.4f}" for x in s2 / s1), flush=True)
json.dump(out, open(OUT / "transfer_tau0.json", "w"), indent=1)
