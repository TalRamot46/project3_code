"""Ingest dense-output sim_test runs (Test 3: chi = 1000 and chi = 1, Dirichlet, --store_every 200) and test POC-3:
 (1) own-boundary reduction: exact target hydro (fine uniform-mass mesh) driven by the run's own adiabatic-boundary history
     (flux marker if stored, else local-Q marker, else density peak) -> shock and adiabat A = p V^gamma by mass band;
 (2) like-for-like table prediction: tau = 0 tables (Test 1 chi sweep, Dirichlet) x the run's own 1T boundary history.
Usage: python poc3_dense_ingest.py test3 [chi_2T=1] [n_cells=20000]"""
import _paths, glob, json, sys, os  # noqa
import numpy as np
from target_hydro import TargetHydro, shock_mass
test = sys.argv[1] if len(sys.argv) > 1 else "test3"; chi2 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
ncell = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
OMEGA = {"test1": 0.0, "test3": 0.5, "test4": -0.5}[test]; G = 1.25
S = _paths.RESULTS / "poc2" / "sim"; H2 = os.environ.get("H2", "")

def load(chi):
    tag = ("" if chi == 1000 else f"_chi{chi:g}") + H2
    fs = sorted(glob.glob(str(S / f"{test}_Dirichlet{tag}_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
    if not fs:
        raise SystemExit(f"no runs {test}_Dirichlet{tag}_*ns.npz in {S}")
    d = [np.load(f) for f in fs]
    t = np.concatenate([x["series_t"] for x in d])
    for key in ("fmarker", "marker"):
        if key in d[0].files:
            mk = np.concatenate([x[key] for x in d])[:, 1]; kind = key; break
    else:
        mk = np.stack([np.concatenate([x["m_rhomax"] for x in d]), np.concatenate([x["p_rhomax"] for x in d])], 1); kind = "rhomax"
    ms = np.concatenate([x["m_shock"] for x in d]); last = d[-1]
    return dict(t=t, mb=mk[:, 0], pb=mk[:, 1], ms=ms, last=last, kind=kind, t_first=float(t[t > 0][0]))

def history(t, y, w=4):
    o = np.argsort(t); t, y = t[o], y[o]; ok = np.isfinite(y) & (t > 0) & (y > 0); t, y = t[ok], y[ok]
    ys = np.array([np.median(y[max(0, i - w):i + w + 1]) for i in range(y.size)]); lt, ly = np.log(t), np.log(ys)
    s0 = np.polyfit(lt[:10], ly[:10], 1)
    return lambda x: float(np.exp(np.interp(np.log(x), lt, ly) if np.log(x) >= lt[0] else np.polyval(s0, np.log(x))))

runs = {c: load(c) for c in (1000, chi2)}
t_end = float(runs[1000]["last"]["t"]); times = np.array([0.25, 0.5, 1.0, t_end * 1e9]) * 1e-9
m_max = 1.1 * float(np.nanmax(runs[1000]["ms"]))
res = {}
for c, R in runs.items():
    mb, pb = history(R["t"], R["mb"]), history(R["t"], R["pb"])
    th = TargetHydro(rho0=19.32, omega=OMEGA, gamma=G, m_front=mb, p_front=lambda t, v, m, pb=pb: pb(t), m_max=m_max, n_cells=ncell, front="massless")
    snaps, _ = th.run(times)
    ms_t = np.array([shock_mass(s["M"], s["v"], np.diff(s["M"]) / np.diff(th.initial_position(s["M"]))) for s in snaps])
    o = np.argsort(R["t"]); ms_s = np.interp(times, R["t"][o], R["ms"][o])
    mcm = 0.5 * (snaps[-1]["M"][1:] + snaps[-1]["M"][:-1]); Am = snaps[-1]["p"] * snaps[-1]["v"] ** G
    L = R["last"]; mcs = L["m"] - 0.5 * np.diff(L["m"], prepend=0.0); As = L["p"] * L["rho"] ** (-G)
    res[c] = dict(ms_t=ms_t, ms_s=ms_s, mcm=mcm, Am=Am, mcs=mcs, As=As)
    print(f"{test} chi={c:<5g} [{R['kind']}, frames from {R['t_first']:.2e} s] target/sim m_s: " + " ".join(f"{a/b:.4f}" for a, b in zip(ms_t, ms_s)), flush=True)
bands = [(0.5, 2), (2, 6), (6, 12), (12, 20), (20, 40), (40, 80), (80, 160)]
band = lambda mc, A, a, b: np.median(A[(mc >= a * 1e-3) & (mc < b * 1e-3)]) if np.any((mc >= a * 1e-3) & (mc < b * 1e-3)) else np.nan
for c in runs:
    r = res[c]
    print(f"  chi={c:<5g} adiabat target/sim by band (mg/cm2) " + " ".join(f"{a}-{b}:{band(r['mcm'], r['Am'], a, b) / band(r['mcs'], r['As'], a, b):.3f}" for a, b in bands))
r, r0 = res[chi2], res[1000]
print(f"  2T/1T adiabat: target " + " ".join(f"{band(r['mcm'], r['Am'], a, b) / band(r0['mcm'], r0['Am'], a, b):.3f}" for a, b in bands)
      + " | sim " + " ".join(f"{band(r['mcs'], r['As'], a, b) / band(r0['mcs'], r0['As'], a, b):.3f}" for a, b in bands))
json.dump({str(c): dict(ms_target=res[c]["ms_t"].tolist(), ms_sim=res[c]["ms_s"].tolist()) for c in res},
          open(_paths.RESULTS / "poc3" / f"dense_ingest_{test}.json", "w"), indent=1)
