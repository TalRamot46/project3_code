"""POC-3: predict Test 3's 2T shock and adiabat (entropy) deficit from the Test 1 tau = 0 tables (poc3_tau0_tables.py)
and the exact target hydro with omega = +1/2; compare with the misalignment study's cold-start runs (Marshak paper bath,
30 K; 2T chi = 1 'cold_2T_30K', chi = 10, 100 against chi = 1000)."""
import _paths, json, sys  # noqa
import numpy as np
sys.argv = [sys.argv[0]]
import importlib.util
spec = importlib.util.spec_from_file_location("tabs", str(_paths.SRC / "theory_extensions" / "poc3_tau0_tables.py"))
T3 = _paths.REPO / "results" / "misalignment" / "test3_on_the_solver" / "runs"
src = open(spec.origin).read().split("out = dict(table")[0]          # reuse the table construction only
exec(compile(src, spec.origin, "exec"))
from target_hydro import shock_mass
G = 1.25
times = np.array([0.5, 1.0, 1.5, 2.0]) * 1e-9
ref = np.load(T3 / "cold_2T_30K_chi1000.npz"); m_max = 1.15 * float(np.nanmax(ref["m_shock"]))
th0, s0 = model(0.5, 0, times, m_max, n_cells=6000)
def adiabat_model(th, s):
    mc = 0.5 * (s["M"][1:] + s["M"][:-1]); return mc, s["p"] * s["v"] ** G
def ms_model(th, s):
    return shock_mass(s["M"], s["v"], np.diff(s["M"]) / np.diff(th.initial_position(s["M"])))
def sim_series(f):
    d = np.load(f); t = d["series_t"]; m = d["m_shock"]; ok = np.isfinite(m) & (t > 0); o = np.argsort(t[ok])
    return np.interp(times, t[ok][o], m[ok][o]), d
ms_ref, dref = sim_series(T3 / "cold_2T_30K_chi1000.npz")
res = {}
for chi, f in ((1, "cold_2T_30K.npz"), (10, "cold_2T_30K_chi10.npz"), (100, "cold_2T_30K_chi100.npz")):
    th, s = model(0.5, chi, times, m_max, n_cells=6000)
    r_model = np.array([ms_model(th, a) / ms_model(th0, b) for a, b in zip(s, s0)])
    ms_sim, d = sim_series(T3 / f)
    # adiabat ratio at 2 ns on mass bands (mg/cm^2)
    mcm, Am = adiabat_model(th, s[-1]); _, A0 = adiabat_model(th0, s0[-1])
    def sim_A(dd):
        mm = dd["m"][-1] if dd["m"].ndim > 1 else dd["m"]; mc = mm - 0.5 * np.diff(mm, prepend=0.0)
        p = dd["p"][-1] if dd["p"].ndim > 1 else dd["p"]; rho = dd["rho"][-1] if dd["rho"].ndim > 1 else dd["rho"]
        return mc, p * rho ** (-G)
    mcs, As = sim_A(d); mcs0, As0 = sim_A(dref)
    bands = [(2, 6), (6, 12), (12, 20), (20, 40), (40, 80), (80, 160)]
    band = lambda mc, A, a, b: np.median(A[(mc >= a * 1e-3) & (mc < b * 1e-3)])
    Am_r = [band(mcm, Am, a, b) / band(mcm, A0, a, b) for a, b in bands]
    As_r = [band(mcs, As, a, b) / band(mcs0, As0, a, b) for a, b in bands]
    res[chi] = dict(ms_model=r_model.tolist(), ms_sim=(ms_sim / ms_ref).tolist(), bands_mg=bands, A_model=Am_r, A_sim=As_r)
    print(f"Test 3 chi={chi:<4g} m_s 2T/1T (0.5,1,1.5,2 ns) model " + " ".join(f"{x:.4f}" for x in r_model) + " | sim " + " ".join(f"{x:.4f}" for x in ms_sim / ms_ref), flush=True)
    print("     adiabat 2T/1T at 2 ns, bands " + " ".join(f"{a}-{b}" for a, b in bands) + " mg/cm2: model " + " ".join(f"{x:.3f}" for x in Am_r) + " | sim " + " ".join(f"{x:.3f}" for x in As_r), flush=True)
json.dump(res, open(OUT / "test3_prediction.json", "w"), indent=1)
