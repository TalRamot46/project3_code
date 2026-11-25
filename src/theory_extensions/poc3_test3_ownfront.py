"""POC-3, Test 3: target hydro driven by each misalignment run's OWN density-peak history (frames), chi = 1, 10, 1000.
Checks the reduction for Test 3 (shock and adiabat), independently of the tau = 0 tables."""
import _paths, json  # noqa
import numpy as np
from target_hydro import TargetHydro, shock_mass
T3 = _paths.REPO / "results" / "misalignment" / "test3_on_the_solver" / "runs"; G = 1.25
times = np.array([0.5, 1.0, 1.5, 2.0]) * 1e-9
def peak_track(d):
    ft = d["frames_t"]; rho = d["frames_rho"]; p = d["frames_p"]
    m = d["m"][0] if d["m"].ndim > 1 else d["m"]; mc = m - 0.5 * np.diff(m, prepend=0.0)
    mh = np.interp(ft, d["series_t"], d["m_heat"])
    mk, pk = [], []
    for q in range(ft.size):
        if not np.isfinite(mh[q]) or ft[q] <= 0: mk.append(np.nan); pk.append(np.nan); continue
        j = int(np.searchsorted(mc, 0.8 * mh[q])); k = j + int(np.argmax(rho[q][j:j + 60])); mk.append(mc[k]); pk.append(p[q][k])
    t, mk, pk = ft, np.array(mk), np.array(pk); ok = np.isfinite(mk) & (t > 0); t, mk, pk = t[ok], mk[ok], pk[ok]
    sm = lambda y, w=3: np.array([np.median(y[max(0, i - w):i + w + 1]) for i in range(y.size)])
    lt, lm, lp = np.log(t), np.log(sm(mk)), np.log(sm(pk)); s0m = np.polyfit(lt[:8], lm[:8], 1); s0p = np.polyfit(lt[:8], lp[:8], 1)
    f = lambda x, ly, s0: float(np.exp(np.interp(np.log(x), lt, ly) if np.log(x) >= lt[0] else np.polyval(s0, np.log(x))))
    return (lambda x: f(x, lm, s0m)), (lambda x: f(x, lp, s0p)), t
res = {}
for chi, f in ((1000, "cold_2T_30K_chi1000.npz"), (10, "cold_2T_30K_chi10.npz"), (1, "cold_2T_30K.npz")):
    d = np.load(T3 / f); mfun, pfun, ft = peak_track(d)
    th = TargetHydro(rho0=19.32, omega=0.5, gamma=G, m_front=mfun, p_front=lambda t, v, m: pfun(t), m_max=0.32, n_cells=6000, front="massless")
    snaps, _ = th.run(times)
    ms = np.array([shock_mass(s["M"], s["v"], np.diff(s["M"]) / np.diff(th.initial_position(s["M"]))) for s in snaps])
    mcm = 0.5 * (snaps[-1]["M"][1:] + snaps[-1]["M"][:-1]); Am = snaps[-1]["p"] * snaps[-1]["v"] ** G
    m = d["m"][-1] if d["m"].ndim > 1 else d["m"]; mcs = m - 0.5 * np.diff(m, prepend=0.0)
    As = (d["p"][-1] if d["p"].ndim > 1 else d["p"]) * (d["rho"][-1] if d["rho"].ndim > 1 else d["rho"]) ** (-G)
    t = d["series_t"]; o = np.argsort(t); ms_sim = np.interp(times, t[o], d["m_shock"][o])
    res[chi] = dict(ms=ms, ms_sim=ms_sim, mcm=mcm, Am=Am, mcs=mcs, As=As)
    print(f"chi={chi:<5g} frames={ft.size} first frame t={ft[ft>0][0]:.2e}: target/sim m_s " + " ".join(f"{a/b:.4f}" for a, b in zip(ms, ms_sim)), flush=True)
bands = [(2, 6), (6, 12), (12, 20), (20, 40), (40, 80), (80, 160)]
band = lambda mc, A, a, b: np.median(A[(mc >= a * 1e-3) & (mc < b * 1e-3)])
for chi in (10, 1):
    r, r0 = res[chi], res[1000]
    print(f"chi={chi}: adiabat 2T/1T at 2 ns  target " + " ".join(f"{band(r['mcm'], r['Am'], a, b) / band(r0['mcm'], r0['Am'], a, b):.3f}" for a, b in bands)
          + " | sim " + " ".join(f"{band(r['mcs'], r['As'], a, b) / band(r0['mcs'], r0['As'], a, b):.3f}" for a, b in bands))
for chi in (10, 1):
    r = res[chi]
    print(f"chi={chi}: adiabat target/sim (absolute) at 2 ns " + " ".join(f"{band(r['mcm'], r['Am'], a, b) / band(r['mcs'], r['As'], a, b):.3f}" for a, b in bands))
