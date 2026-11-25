"""POC-3 step 1: the 2T coupling map.  Local t/t_eq = 4 a c chi kappa_P T^3 t / (de/dT) on the 1T profile, with
kappa_P = rho^lambda_P / (g_P T^alpha_P) per unit mass (the rad-hydro code uses the Rosseland law for both, g_P = g).
Also the slaved interior gap theta = (T_r - T_m)/T = H / (4 chi c a kappa_P T^4), H = -dF/dm (1T heating per mass).
Usage: python poc3_lambda_map.py   -> results/theory_extensions/poc3/lambda_map.json"""
import _paths, json  # noqa
import numpy as np
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
A_RAD, C = 7.5646e-15, 2.99792458e10
OUT = _paths.RESULTS / "poc3"; OUT.mkdir(parents=True, exist_ok=True)

def profile_map(h, t, chi=1.0, aP=None, lP=None, gP=None, ys=None):
    aP = h.alpha if aP is None else aP; lP = h.lambdap if lP is None else lP; gP = h.g if gP is None else gP
    ys = np.linspace(0.02, 0.995, 400) if ys is None else ys
    mf = h.ablated_mass(time=t); m = ys * mf
    r = h.solve(mass=m, time=t)
    T, rho = r["temperature"], r["density"]
    kP = rho ** lP / (gP * T ** aP)
    dedT = h.beta * h.f * T ** (h.beta - 1) * rho ** (-h.mu)
    t_teq = 4 * A_RAD * C * chi * kP * T ** 3 * t / dedT
    F = r["radiation_energy_flux"]; H = -np.gradient(F, m)
    theta = H / (4 * chi * C * A_RAD * kP * T ** 4)
    return dict(y=ys, t_teq=t_teq, theta=theta, T=T, rho=rho)

if __name__ == "__main__":
    res = {}
    for name, tau in (("tau0 (Tests 1,3,4)", 0.0), ("Garnier tau=10/23", 10 / 23)):
        h = heat_solve(au_heat_kwargs(tau=tau), 0.0); res[name] = {}
        for tn in (0.1, 0.25, 1.0, 2.0, 10.0):
            d = profile_map(h, tn * 1e-9)
            med = float(np.median(d["t_teq"])); srf = float(d["t_teq"][0])
            th_med = float(np.median(np.abs(d["theta"]))); th_max = float(np.max(np.abs(d["theta"][d["y"] > 0.05])))
            res[name][tn] = dict(median_t_teq=med, surface_t_teq=srf, theta_median=th_med, theta_max_y_gt_0p05=th_max)
            print(f"{name:20s} t={tn:5.2f} ns chi=1: t/t_eq median={med:9.3g} surface(y=0.02)={srf:9.3g} | |T_r-T_m|/T median={th_med:.2e} max(y>0.05)={th_max:.2e}")
        ts = np.array([0.1, 10.0]); meds = [res[name][x]["median_t_teq"] for x in ts]
        print(f"   -> median t/t_eq ~ t^{np.log(meds[1]/meds[0])/np.log(ts[1]/ts[0]):.4f}")
    json.dump(res, open(OUT / "lambda_map.json", "w"), indent=1)
