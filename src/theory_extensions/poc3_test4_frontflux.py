"""Test 4 (chi = 1000, Dirichlet, v1 runs): the radiative flux that crosses into the shocked target at the heat front,
F_b(t) = F at m = 1.1 m_heat, and its energy relative to the shocked layer, int F_b dt / E_shocked."""
import _paths, glob, json  # noqa
import numpy as np
A, C = 7.5646e-15, 2.99792458e10
KPH = 100 * 1.60218e-12 / 1.380649e-16; g, al, lam, f, be, mu = 1.0 / (7200 * KPH ** 1.5), 1.5, 0.2, 3.4e13 / KPH ** 1.6, 1.6, 0.14
S = _paths.RESULTS / "poc2" / "sim" / "v1"
rows = []
for test in ("test4", "test1"):
    fs = sorted(glob.glob(str(S / f"{test}_Dirichlet_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
    for fpath in fs:
        d = np.load(fpath); t = float(d["t"]); m = d["m"]; dm = np.diff(m, prepend=0.0); rho = d["rho"]; Tm = d["T_material"]; Tr = d["T_rad"]
        dx = dm / rho; xc = np.cumsum(dx) - 0.5 * dx; E = A * Tr ** 4
        sig = rho ** (1 + lam) / (g * np.maximum(Tm, 1.0) ** al); sf = 0.5 * (sig[1:] + sig[:-1])
        F = -(C / 3) / sf * np.diff(E) / np.diff(xc); mface = m[:-1]
        mh = float(d["m_heat"][-1]); ms = float(d["m_shock"][-1])
        Fb = [float(np.interp(y * mh, mface, F)) for y in (1.05, 1.1, 1.2)]
        sh = (m > 1.1 * mh) & (m < ms); e = f * np.maximum(Tm, 1) ** be * rho ** (-mu)
        Esh = float(np.sum(e[sh] * dm[sh]))
        F0 = float(F[0])
        rows.append((test, t * 1e9, Fb, F0, Esh))
        print(f"{test} t={t*1e9:5.2f} ns  F(1.05,1.1,1.2 m_heat)={Fb[0]:.3e},{Fb[1]:.3e},{Fb[2]:.3e}  F_surface={F0:.3e}  F_b t/E_shocked={Fb[1]*t/Esh:.3f}")
json.dump(rows, open(_paths.RESULTS / "poc3" / "test4_frontflux.json", "w"))
