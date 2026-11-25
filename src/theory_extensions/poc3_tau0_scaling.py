"""POC-3: the 2T shock deficit at tau = 0 (Test 1) vs Lambda.  Prediction from the impulse integral:
delta I / I ~ int t^{c_p} Lambda^-1 dt / t^{1+c_p}: converges at late times iff c_p + gamma_L > -1.
Garnier: c_p + gamma_L = 16/23 - 32/23 > -1 -> local, deficit ~ 1/Lambda.
tau = 0: c_p + gamma_L = -43/96 - 79/96 < -1 -> early-time memory, deficit ~ Lambda^{-(1+c_p)/|gamma_L|} = Lambda^{-53/79}."""
import _paths, glob, json  # noqa
import numpy as np
S = _paths.RESULTS / "poc2" / "sim"; L1 = 101.0; EX = 79 / 96
def series(tag):
    fs = sorted(glob.glob(str(S / f"test1_Dirichlet{tag}_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
    t = np.concatenate([np.load(f)["series_t"] for f in fs]); ms = np.concatenate([np.load(f)["m_shock"] for f in fs])
    return t, ms
tr, mr = series("")
rows = []
for chi in (10, 3, 1, 0.3):
    t, ms = series(f"_chi{chi:g}")
    for tq in (0.25e-9, 0.5e-9, 1e-9, 2e-9):
        i = np.argmin(abs(t - tq)); d = 1 - ms[i] / np.interp(t[i], tr, mr)
        rows.append((chi, t[i] * 1e9, chi * L1 * (t[i] / 1e-9) ** EX, d))
rows = np.array(rows)
for r in rows: print(f"chi={r[0]:5g} t={r[1]:.2f} ns Lambda={r[2]:8.1f} deficit={r[3]:+.4f}")
L, d = rows[:, 2], rows[:, 3]; sel = d > 0.003
p = np.polyfit(np.log(L[sel]), np.log(d[sel]), 1)
print(f"single power fit: deficit ~ Lambda^{p[0]:.3f}  (memory prediction -53/79 = {-53/79:.3f}; local -1)")
# two-term fit A/L + B L^{-53/79}
M = np.vstack([1 / L[sel], L[sel] ** (-53 / 79)]).T; A, B = np.linalg.lstsq(M / d[sel, None], np.ones(sel.sum()), rcond=None)[0]
print(f"two-term fit: A={A:.3f} (local), B={B:.3f} (memory); rms rel err={np.sqrt(np.mean(((M@[A,B])/d[sel]-1)**2)):.3f}")
json.dump(dict(rows=rows.tolist(), single_power=float(p[0]), A=float(A), B=float(B)), open(_paths.RESULTS / "poc3" / "tau0_scaling.json", "w"))
