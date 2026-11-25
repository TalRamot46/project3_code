"""POC-3: is the 2T shock fully set by the front history?  Drive the exact target hydro with the rad-hydro run's
OWN heat-front mass m_heat(t) and dense-side front pressure p_dense(t) (fix-B test), for chi = 1000 (1T) and 2T runs.
Usage: python poc3_ownfront.py [which=p_dense|p_heatfront] chi..."""
import _paths, glob, json, sys  # noqa
import numpy as np
from target_hydro import TargetHydro, shock_mass
S = _paths.RESULTS / "poc1" / "sim"; OUT = _paths.RESULTS / "poc3"
A_M = 31 / 23
def series(tag):
    fs = sorted(glob.glob(str(S / f"rho2_N300{tag}_0.*ns_series.npz")))
    d = [np.load(f) for f in fs]
    cat = lambda k: np.concatenate([x[k] for x in d]) if k in d[0].files else np.full(sum(x["t"].size for x in d), np.nan)
    return dict(t=cat("t"), m_heat=cat("m_heat"), m_shock=cat("m_shock"), p_dense=cat("p_dense"), p_heatfront=cat("p_heatfront"),
                m_rhomax=cat("m_rhomax"), p_rhomax=cat("p_rhomax"),
                marker=np.concatenate([x["marker"] for x in d]) if "marker" in d[0].files else None)

def history(t, y, smooth=7):
    ok = np.isfinite(y) & (t > 0) & (y > 0)
    tt, yy = t[ok], y[ok]
    o = np.argsort(tt); tt, yy = tt[o], yy[o]
    ys = np.array([np.median(yy[max(0, i - smooth):i + smooth + 1]) for i in range(yy.size)])
    lt, ly = np.log(tt), np.log(ys)
    s0 = np.polyfit(lt[:20], ly[:20], 1)            # power-law extrapolation before the first valid frame
    def f(x):
        lx = np.log(x)
        return float(np.exp(np.interp(lx, lt, ly) if lx >= lt[0] else np.polyval(s0, lx)))
    return f

which = sys.argv[1] if len(sys.argv) > 1 else "p_dense"      # p_dense | p_heatfront (front = m_heat) | rhomax (front = density peak)
chis = sys.argv[2:] or ["1000", "10", "3", "1"]
times = np.array([0.05, 0.1, 0.15, 0.2, 0.25]) * 1e-9
js = json.load(open(_paths.RESULTS / "poc1" / "runs" / "tau0.4348_rho0_2.json")); C = js["coupled"]
out = {}
for chi in chis:
    tag = "" if chi == "1000" else f"_chi{chi}"
    d = series(tag); t, ms = d["t"], d["m_shock"]
    if which.startswith("marker"):
        kq = int(which[6:]); mfun = history(t, d["marker"][:, kq, 0]); pfun = history(t, d["marker"][:, kq, 1])
    elif which == "rhomax":
        mfun = history(t, d["m_rhomax"]); pfun = history(t, d["p_rhomax"])
    else:
        mfun = history(t, d["m_heat"]); pfun = history(t, d[which])
    th = TargetHydro(rho0=2.0, omega=0.0, gamma=1.25, m_front=mfun, p_front=lambda tt, v, m: pfun(tt),
                     m_max=1.25 * C["m_s"] * 0.25 ** A_M, n_cells=3000, front="massless")
    snaps, _ = th.run(times, t_start=1e-14)
    model = np.array([shock_mass(s_["M"], s_["v"], np.full(s_["v"].size, 2.0)) for s_ in snaps])
    simv = np.interp(times, t[np.isfinite(ms)], ms[np.isfinite(ms)])
    out[chi] = dict(model=model.tolist(), sim=simv.tolist())
    print(f"chi={chi:>5s} ({which}): target/sim m_s = " + " ".join(f"{a/b:.4f}" for a, b in zip(model, simv)), flush=True)
for chi in chis:
    if chi != "1000" and "1000" in out:
        r_model = np.array(out[chi]["model"]) / np.array(out["1000"]["model"]); r_sim = np.array(out[chi]["sim"]) / np.array(out["1000"]["sim"])
        print(f"chi={chi:>5s}: 2T/1T ratio  target " + " ".join(f"{x:.4f}" for x in r_model) + " | sim " + " ".join(f"{x:.4f}" for x in r_sim))
json.dump(out, open(OUT / f"ownfront_{which}.json", "w"), indent=1)
