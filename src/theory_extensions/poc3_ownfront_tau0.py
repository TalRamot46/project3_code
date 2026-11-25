"""POC-3, tau = 0: does the density-peak reduction hold?  Exact target hydro driven by the run's own density-peak
position and pressure, for Tests 1 and 4 at chi = 1000, 1, 0.3."""
import _paths, glob, json  # noqa
import numpy as np
from target_hydro import TargetHydro, shock_mass
from piston_shock import PistonShock
S = _paths.RESULTS / "poc2" / "sim"
import sys
WHICH = sys.argv[1] if len(sys.argv) > 1 else "rhomax"     # rhomax | marker0/1/2
H2 = "_h2"
def ser(test, chi):
    tag = ("" if chi == 1000 else f"_chi{chi:g}") + H2
    fs = sorted(glob.glob(str(S / f"{test}_Dirichlet{tag}_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
    d = [np.load(f) for f in fs]
    out = {k: np.concatenate([x[k] for x in d]) for k in ("series_t", "m_rhomax", "p_rhomax", "m_shock")}
    if WHICH.startswith("fmarker"):
        mk = np.concatenate([x["fmarker"] for x in d]); kq = int(WHICH[7:])
        out["m_rhomax"], out["p_rhomax"] = mk[:, kq, 0], mk[:, kq, 1]
    elif WHICH.startswith("marker"):
        mk = np.concatenate([x["marker"] for x in d]); kq = int(WHICH[6:])
        out["m_rhomax"], out["p_rhomax"] = mk[:, kq, 0], mk[:, kq, 1]
    return out
def track(t, y, w=7):
    o = np.argsort(t); t, y = t[o], y[o]; ok = np.isfinite(y) & (t > 0) & (y > 0); t, y = t[ok], y[ok]
    ys = np.array([np.median(y[max(0, i - w):i + w + 1]) for i in range(y.size)]); lt, ly = np.log(t), np.log(ys)
    s0 = np.polyfit(lt[:15], ly[:15], 1)
    return lambda x: float(np.exp(np.interp(np.log(x), lt, ly) if np.log(x) >= lt[0] else np.polyval(s0, np.log(x))))
times = np.array([0.25, 0.5, 1.0, 2.0]) * 1e-9; res = {}
for test, om in (("test1", 0.0), ("test4", -0.5)):
    ms_max = None
    for chi in (1000, 1, 0.3):
        d = ser(test, chi); mf, pf = track(d["series_t"], d["m_rhomax"]), track(d["series_t"], d["p_rhomax"])
        o = np.argsort(d["series_t"]); simv = np.interp(times, d["series_t"][o], d["m_shock"][o])
        ms_max = ms_max or 1.3 * simv[-1]
        th = TargetHydro(rho0=19.32, omega=om, gamma=1.25, m_front=mf, p_front=lambda t, v, m: pf(t), m_max=ms_max, n_cells=3000, front="massless")
        snaps, _ = th.run(times)
        mod = np.array([shock_mass(s_["M"], s_["v"], np.diff(s_["M"]) / np.diff(th.initial_position(s_["M"]))) for s_ in snaps])
        res[(test, chi)] = (mod, simv)
        print(f"{test} [{WHICH}] chi={chi:<5g} target/sim: " + " ".join(f"{a/b:.4f}" for a, b in zip(mod, simv)), flush=True)
    for chi in (1, 0.3):
        m2, s2 = res[(test, chi)]; m1, s1 = res[(test, 1000)]
        print(f"   {test} chi={chi}: 2T/1T target " + " ".join(f"{x:.4f}" for x in m2 / m1) + " | sim " + " ".join(f"{x:.4f}" for x in s2 / s1))
