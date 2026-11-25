"""POC-3 on Test 3 (Au, omega = +1/2, tau = 0) from the existing cold-start 2T runs of the misalignment study
(results/misalignment/test3_on_the_solver, 30 K target, chi = 10, 100, 1000).  2T shock deficit vs Lambda = chi*101*(t/ns)^{79/96},
compared with Tests 1 and 4 (theory_extensions chi sweeps)."""
import _paths, glob, json  # noqa
import numpy as np
L1, EX = 101.0, 79 / 96
R = _paths.REPO / "results" / "misalignment" / "test3_on_the_solver" / "runs"
def tr(f):
    d = np.load(f); t = d["series_t"]; ms = d["m_shock"]; ok = np.isfinite(ms) & (t > 0); o = np.argsort(t[ok])
    return t[ok][o], ms[ok][o]
t0, m0 = tr(R / "cold_2T_30K_chi1000.npz")
rows = []
for chi in (10, 100):
    t, ms = tr(R / f"cold_2T_30K_chi{chi}.npz")
    for tq in (0.05e-9, 0.1e-9, 0.25e-9, 0.5e-9, 1e-9, 2e-9):
        d = 1 - np.interp(tq, t, ms) / np.interp(tq, t0, m0)
        rows.append(("test3", chi, tq * 1e9, chi * L1 * (tq / 1e-9) ** EX, d))
S = _paths.RESULTS / "poc2" / "sim"
def tr2(test, chi):
    tag = ("" if chi == 1000 else f"_chi{chi:g}") + "_h2"
    fs = sorted(glob.glob(str(S / f"{test}_Dirichlet{tag}_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
    t = np.concatenate([np.load(f)["series_t"] for f in fs]); ms = np.concatenate([np.load(f)["m_shock"] for f in fs])
    ok = np.isfinite(ms) & (t > 0); o = np.argsort(t[ok]); return t[ok][o], ms[ok][o]
for test in ("test1", "test4"):
    a0, b0 = tr2(test, 1000)
    for chi in (3, 1, 0.3):
        a, b = tr2(test, chi)
        for tq in (0.25e-9, 0.5e-9, 1e-9, 2e-9):
            rows.append((test, chi, tq * 1e9, chi * L1 * (tq / 1e-9) ** EX, 1 - np.interp(tq, a, b) / np.interp(tq, a0, b0)))
for r in sorted(rows, key=lambda r: (r[0], r[3])):
    print(f"{r[0]} chi={r[1]:<5g} t={r[2]:5.2f} ns Lambda={r[3]:8.1f} deficit={r[4]:+.4f}")
# Test 3 vs Test 1 at equal Lambda (interpolated in log-log)
t1 = np.array([(r[3], r[4]) for r in rows if r[0] == "test1" and r[4] > 0]); o = np.argsort(t1[:, 0]); t1 = t1[o]
for r in rows:
    if r[0] == "test3" and t1[0, 0] <= r[3] <= t1[-1, 0] and r[4] > 0:
        d1 = np.exp(np.interp(np.log(r[3]), np.log(t1[:, 0]), np.log(t1[:, 1])))
        print(f"  test3/test1 deficit at Lambda={r[3]:.0f}: {r[4]/d1:.2f}")
json.dump([list(map(lambda x: x if isinstance(x, str) else float(x), r)) for r in rows], open(_paths.RESULTS / "poc3" / "test3_lambda.json", "w"))
