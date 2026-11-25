"""POC-2, second order: the 1T inner structure of the heat front when the swallowed matter is shock-heated
(finite T+, V+), against S-M's cold, infinitely dense swallowed matter.
Steady through-flow at mass flux j, P ~ P_f; energy: F = -j (h - h+); 1T diffusion: d(aT^4)/dm = 3 kappa j (h - h+)/c.
Mass distance from the point where T = T+ (S-M: T = 0) to the level T_L:
   Delta(T_L) = int c 4 a T^3 dT / (3 kappa(T, V) j (h - h+)),   kappa = V^-lambda / (g T^alpha) per mass.
Local shift of the T_L crossing:  Delta_SM - Delta_+  (positive = front ahead).  Compared with the measured lead in Test 4."""
import _paths, glob  # noqa
import numpy as np, scipy.integrate
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
A, C = 7.5646e-15, 2.99792458e10
KPH = 100 * 1.60218e-12 / 1.380649e-16
g, al, lam, f, be, mu, r = 1.0 / (7200 * KPH ** 1.5), 1.5, 0.2, 3.4e13 / KPH ** 1.6, 1.6, 0.14, 0.25
V_of = lambda T, P: (r * f * T ** be / P) ** (1 / (1 - mu))
h = heat_solve(au_heat_kwargs(tau=0.0), 0.0)

def delta(TL, T0, h0, j, P):
    def integrand(T):
        V = V_of(T, P); hh = (1 + 1 / r) * P * V
        return C * 4 * A * T ** 3 / (3 * (V ** (-lam) / (g * T ** al)) * j * max(hh - h0, 1e-300))
    lo = max(T0, 1e-6 * TL) * (1 + 1e-9)
    return scipy.integrate.quad(integrand, lo, TL, limit=200, points=[min(TL, 1.01 * lo)])[0]

S = _paths.RESULTS / "poc2" / "sim" / "v1"
fs = sorted(glob.glob(str(S / "test4_Dirichlet_[0-9]*ns.npz")), key=lambda s: float(s.split("_")[-1][:-6]))
for fp in fs[::2] + [fs[-1]]:
    d = np.load(fp); t = float(d["t"]); m = d["m"]; dm = np.diff(m, prepend=0.0); mc = m - 0.5 * dm
    mh = float(d["m_heat"][-1]); Ts = float(d["T_material"][0])
    sel = (mc > 1.05 * mh) & (mc < 1.3 * mh)
    Tp = float(np.median(d["T_material"][sel])); Vp = float(np.median(1 / d["rho"][sel])); P = float(np.median(d["p"][sel]))
    hp = (1 + 1 / r) * P * Vp
    mf0 = h.ablated_mass(time=t); j = (-h.c) * mf0 / t
    TL = 0.3 * Ts
    dSM = delta(TL, 0.0, 0.0, j, P); dP = delta(TL, Tp, hp, j, P) if TL > Tp else 0.0
    lead = mh / mf0 - 1
    print(f"t={t*1e9:5.2f} ns: T+/T_s={Tp/Ts:.3f}  lead(sim)={lead:+.4f}  inner shift (Delta_SM - Delta_+)/m_f={(dSM - dP)/mf0:+.4f}  Delta_SM/m_f={dSM/mf0:.4f}")
