"""Krief-McClarren (Derei et al. 2024, Phys. Fluids 36, 127149) non-equilibrium
gray Marshak-wave benchmarks with a power-law density rho = rho0 x^-omega.

Model (Eqs. 9-16):
    k_t = (1/G)  T^-alpha  rho^(1+lam)        (total, diffusion)
    k_a = (1/G') T^-alpha' rho^(1+lam')       (absorption, coupling)
    u   = F T^beta rho^(1-mu)                 (material energy per volume)
Similarity (Eqs. 21-30): E = E0 t^{4 tau} f(xi), U = E0 t^{4 tau} g(xi),
    xi = x / (t^delta (K E0^{alpha/4})^{1/(2-omega(1+lam))})
ODEs (27)-(28):
    4 tau f - delta xi f' = (xi^{w(1+lam)} g^{a/4} f')' - A xi^{-w(1+lam')} g^{-a'/4} (f-g)
    4 tau g - delta xi g' =  B xi^{-w(lam'+mu)} g^{1-(a'+beta)/4} (f-g)
with f(0)=1 and a finite front xi0 where f=g=0.

Units: T in keV, t in ns, x in cm, rho in g/cc, energy in erg.
Solution method: shooting from xi0 inward with the local front power laws
(derived in md/validation_suite/01_krief_mcclarren_2t.md), Radau integration
of the first-order system (f, g, S) with S = -xi^{w(1+lam)} g^{a/4} f' the
similarity flux, brentq on f(0;xi0) = 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from fractions import Fraction as Fr
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

C_LIGHT = 29.9792458                     # cm / ns
A_RAD_K = 7.5657e-15                     # erg cm^-3 K^-4
KELVIN_PER_KEV = 1.160451812e7
A_RAD = A_RAD_K * KELVIN_PER_KEV**4      # erg cm^-3 keV^-4


@dataclass
class KMTest:
    name: str
    alpha: float
    alpha_p: float
    lam: float
    lam_p: float
    beta: float
    mu: float
    kt: float          # 1/G
    ka: float          # 1/G'
    F: float           # erg/cc/keV^beta
    tau: Fr
    omega: Fr
    delta: Fr
    xi0_paper: float
    A_user: float = np.nan
    B_user: float = np.nan
    xF_user: float = np.nan   # x_F(1 ns) in cm
    rho0: float = 1.0
    T0: float = 1.0           # keV at t = 1 ns

    # --- dimensional constants (Eqs. 14-16), time in ns
    @property
    def G(self):
        return 1.0 / self.kt

    @property
    def Gp(self):
        return 1.0 / self.ka

    @property
    def K(self):
        return C_LIGHT * self.G / 3 * self.rho0**(-1 - self.lam) * A_RAD**(-self.alpha / 4)

    @property
    def M(self):
        return C_LIGHT / self.Gp * self.rho0**(1 + self.lam_p) * A_RAD**(self.alpha_p / 4)

    @property
    def P(self):
        return (4 * C_LIGHT * A_RAD**((self.alpha_p + self.beta) / 4)
                * self.rho0**(self.lam_p + self.mu) / (self.beta * self.Gp * self.F))

    @property
    def E0(self):
        return A_RAD * self.T0**4

    @property
    def w(self):
        return float(self.omega)

    @property
    def X0(self):
        """length scale: x = xi * t^delta * X0"""
        return (self.K * self.E0**(self.alpha / 4))**(1.0 / (2 - self.w * (1 + self.lam)))

    @property
    def A(self):
        return self.M * self.E0**(-self.alpha_p / 4) * self.X0**(-self.w * (1 + self.lam_p))

    @property
    def B(self):
        return (self.P * self.E0**(1 - (self.alpha_p + self.beta) / 4)
                * self.X0**(-self.w * (self.lam_p + self.mu)))

    def check_exponents(self):
        t, w, d = self.tau, self.omega, self.delta
        a, ap = Fr(self.alpha).limit_denominator(100), Fr(self.alpha_p).limit_denominator(100)
        l, lp = Fr(self.lam).limit_denominator(100), Fr(self.lam_p).limit_denominator(100)
        b, m = Fr(self.beta).limit_denominator(100), Fr(self.mu).limit_denominator(100)
        c1 = t * a + d * (w * (1 + l) - 2)
        c2 = ap * t + d * w * (1 + lp)
        c3 = t * (b - 4 + ap) + d * w * (lp + m)
        return (c1, c2, c3) == (-1, 1, 1)

    def xF(self, t_ns):
        return solve_test(self.name).xi0 * np.asarray(t_ns)**float(self.delta) * self.X0


TESTS = {
    "test1": KMTest("test1", 1.5, 1.5, 0.2, 0.2, 3.4, 0.14, 40, 0.1, 1e14,
                    Fr(86, 57), Fr(-20, 19), Fr(1), 1.274605, 1.7525, 4.1562, 0.83326),
    "test2": KMTest("test2", 3, 2, 0.2, 0.1, 3.0, 0.4, 1e3, 0.1, 1e14,
                    Fr(6), Fr(-20, 7), Fr(7, 2), 0.615503, 0.2083, 1.6320, 0.26348),
    "test3": KMTest("test3", 4.5, 4.5, 0.9, 0.9, 6.0, 0.3, 2, 1e-3, 1e14,
                    Fr(14, 139), Fr(40, 139), Fr(1), 0.314115, 0.0164, 0.0187, 0.95029),
    "test4": KMTest("test4", 3, 2, 0.2, 0.1, 6.5, 0.4, 2, 1e-2, 1e14,
                    Fr(12, 79), Fr(4, 7), Fr(175, 158), 0.484638, 0.1389, 0.1784, 1.64822),
    "test5": KMTest("test5", 3, 2, 0.35, 0.35, 5.5, 0.2, 5, 5, 2e14,
                    Fr(32, 145), Fr(60, 161), Fr(161, 145), 0.530730, 118.77, 68.02, 0.84290),
    "test6": KMTest("test6", 3.5, 3.5, 1, 1, 2.5, 0.0, 2000, 100, 1e14,
                    Fr(2), Fr(-3), Fr(1), 1.198678, 56.34, 902.20, 0.61807),
}

# Table II reference points (xi/xi0, f^1/4, g^1/4) used for the < 1e-4 check
TABLE_II = {
    # xi/xi0: [ (f,g) test1 ... test6 ]
    0.1:  [(0.99298, 0.73924), (0.99983, 0.27272), (0.93334, 0.74045),
           (0.85459, 0.75214), (0.87876, 0.87737), (1.0, 0.74168)],
    0.3:  [(0.93389, 0.73185), (0.99286, 0.36838), (0.85207, 0.66761),
           (0.73788, 0.64642), (0.75633, 0.755), (0.99977, 0.96171)],
    0.5:  [(0.81706, 0.65054), (0.96271, 0.40745), (0.76751, 0.60515),
           (0.63196, 0.55784), (0.64383, 0.64274), (0.99452, 0.9848)],
    0.7:  [(0.63614, 0.50588), (0.88956, 0.40178), (0.66178, 0.53243),
           (0.51236, 0.45982), (0.51839, 0.5176), (0.95799, 0.95434)],
    0.9:  [(0.34949, 0.2665), (0.72362, 0.31631), (0.4891, 0.4142),
           (0.33844, 0.31453), (0.33999, 0.33961), (0.79256, 0.79086)],
    0.99: [(0.095194, 0.06148), (0.48037, 0.15471), (0.27093, 0.25003),
           (0.15048, 0.14639), (0.15078, 0.15068), (0.46451, 0.46284)],
}
TEST_ORDER = ["test1", "test2", "test3", "test4", "test5", "test6"]


@dataclass
class KMSolution:
    name: str
    xi0: float
    xi: np.ndarray = field(repr=False)
    f: np.ndarray = field(repr=False)
    g: np.ndarray = field(repr=False)
    S: np.ndarray = field(repr=False)
    regime: str = ""

    def profiles(self, r):
        """f^1/4, g^1/4 at xi/xi0 = r (array)"""
        r = np.asarray(r, float)
        x = self.xi / self.xi0
        o = np.argsort(x)
        f = np.interp(r, x[o], self.f[o], right=0.0)
        g = np.interp(r, x[o], self.g[o], right=0.0)
        return np.clip(f, 0, None)**0.25, np.clip(g, 0, None)**0.25

    @property
    def S0(self):
        """similarity flux at the surface S(0) (Eq. 47)"""
        return float(self.S[0])


class KMODE:
    def __init__(self, T: KMTest):
        self.T = T
        self.a, self.ap = T.alpha, T.alpha_p
        self.w = T.w
        self.wl = self.w * (1 + T.lam)          # diffusion exponent
        self.wa = self.w * (1 + T.lam_p)        # coupling exponent (E eq)
        self.wb = self.w * (T.lam_p + T.mu)     # coupling exponent (U eq)
        self.tau, self.delta = float(T.tau), float(T.delta)
        self.A, self.B = T.A, T.B
        self.cb = (T.alpha_p + T.beta) / 4
        self.s_rel = None   # auto: 1e-13 (non-eq front), 1e-9 (eq front)
        self.method = "Radau"
        self.rtol = 1e-10
        self.atol = 1e-60

    # first-order system in y = (f, g, S), independent variable xi (decreasing)
    def rhs(self, xi, y):
        f, g, S = (np.float64(v) for v in y)
        g = max(g, np.float64(1e-280))
        f = max(f, np.float64(0.0))
        W = xi**self.wl
        fp = -S / (W * g**(self.a / 4))
        coup = self.A * xi**(-self.wa) * g**(-self.ap / 4) * (f - g)
        Sp = -4 * self.tau * f + self.delta * xi * fp - coup
        gp = (4 * self.tau * g - self.B * xi**(-self.wb) * g**(1 - self.cb) * (f - g)) / (self.delta * xi)
        return [fp, gp, Sp]

    def front_state(self, xi0, s_rel=None):
        """leading-order power laws at s = xi0 - xi -> 0"""
        a, ap = self.a, self.ap
        W0 = xi0**self.wl
        Bp = self.B * xi0**(-self.wb)
        Ap = self.A * xi0**(-self.wa)
        q = 4 / a
        p = q * self.cb - 1                     # f exponent if g << f
        d = self.delta * xi0
        if s_rel is None:
            s_rel = self.s_rel if self.s_rel else (1e-13 if (4 / a) * self.cb - 1 < 4 / a else 1e-9)
        s = s_rel * xi0
        if p < q:                               # non-equilibrium front: g << f
            Aeff = Ap if abs(ap - a) < 1e-12 else 0.0
            Gc = (d * p + np.sqrt((d * p)**2 + 4 * p**2 * Aeff)) / (2 * p**2)
            Cg = (Gc / W0)**(4 / a)
            Cf = d * q * Cg**self.cb / Bp
            f, g = Cf * s**p, Cg * s**q
            dfds = p * f / s
            regime = "noneq"
        else:                                   # equilibrium front: f ~ g
            r = q
            Gc = d / r
            Cg = (Gc / W0)**(4 / a)
            g = Cg * s**r
            h = d * r * Cg**self.cb / Bp * s**(r * self.cb - 1)
            f = g + h
            dfds = r * g / s + (r * self.cb - 1) * h / s
            regime = "eq"
        S = W0 * g**(a / 4) * dfds              # S = -W g^{a/4} f',  f' = -df/ds
        return xi0 - s, np.array([f, g, S]), regime

    def shoot(self, xi0, xi_min_rel=None, dense=False, s_rel=None):
        if xi_min_rel is None:
            xi_min_rel = 1e-12 if self.wl > 0 else 1e-8
        if s_rel is None:
            a = self.a
            s_rel = self.s_rel if self.s_rel else (1e-13 if (4 / a) * self.cb - 1 < 4 / a else 1e-9)
        out = self._shoot(xi0, xi_min_rel, s_rel)
        while not np.isfinite(out[0]) and s_rel < 1e-6:
            s_rel *= 1e2
            out = self._shoot(xi0, xi_min_rel, s_rel)
        return out

    def _shoot(self, xi0, xi_min_rel, s_rel):
        xs, y0, regime = self.front_state(xi0, s_rel)
        # integrate in u = ln(xi) for the inner decades
        def rhs_u(u, y):
            xi = np.exp(u)
            return np.array(self.rhs(xi, y)) * xi
        u0, u1 = np.log(xs), np.log(xi_min_rel * xi0)
        sol = solve_ivp(rhs_u, (u0, u1), y0, method=self.method, rtol=self.rtol, atol=self.atol,
                        dense_output=False, max_step=0.05)
        if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
            return np.nan, None, regime
        xi = np.exp(sol.t)
        f, g, S = sol.y
        # analytic tail to xi = 0: f(0) = f(xm) + S g^{-a/4} xm^{1-wl}/(1-wl)
        xm = xi[-1]
        f0 = f[-1]
        if self.wl > 0 and self.wl < 1:
            f0 = f[-1] + S[-1] * max(g[-1], 1e-300)**(-self.a / 4) * xm**(1 - self.wl) / (1 - self.wl)
        return f0, (xi, f, g, S), regime

    def solve(self, guess, span=0.03):
        fun = lambda x0: self.shoot(x0)[0] - 1.0
        lo, hi = guess * (1 - span), guess * (1 + span)
        flo, fhi = fun(lo), fun(hi)
        k = 0
        while (not np.isfinite(flo) or not np.isfinite(fhi) or flo * fhi > 0) and k < 20:
            lo, hi = lo * 0.8, hi * 1.25
            flo, fhi = fun(lo), fun(hi)
            k += 1
        xi0 = brentq(fun, lo, hi, xtol=1e-10, rtol=1e-10)
        f0, (xi, f, g, S), regime = self.shoot(xi0)
        return KMSolution(self.T.name, xi0, xi[::-1], f[::-1], g[::-1], S[::-1], regime)


SOLUTIONS: dict[str, KMSolution] = {}


import os
from pathlib import Path
CACHE_DIR = Path(os.environ.get("KM_CACHE", Path(__file__).resolve().parent / ".km_cache"))


def solve_test(name: str, use_cache: bool = True) -> KMSolution:
    """similarity profiles; cached on disk (npz) since a solve takes ~10 s"""
    if name in SOLUTIONS:
        return SOLUTIONS[name]
    fn = CACHE_DIR / f"{name}.npz"
    if use_cache and fn.exists():
        d = np.load(fn)
        sol = KMSolution(name, float(d["xi0"]), d["xi"], d["f"], d["g"], d["S"], str(d["regime"]))
    else:
        T = TESTS[name]
        sol = KMODE(T).solve(T.xi0_paper)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(fn, xi0=sol.xi0, xi=sol.xi, f=sol.f, g=sol.g, S=sol.S, regime=sol.regime)
    SOLUTIONS[name] = sol
    return sol


# ---------------------------------------------------------- Marshak bath
def marshak_bath_coeff(name: str) -> float:
    """frak-B of Eq. (49): T_bath = (1 + frakB t^{delta-1})^{1/4} T0 t^tau  (t in ns)"""
    T = TESTS[name]
    sol = solve_test(name)
    return (2 / C_LIGHT) * T.X0 * sol.S0   # (2/c) (K E0^{a/4})^{1/(2-w(1+l))} S(0)


def T_bath(name: str, t_ns):
    T = TESTS[name]
    t = np.asarray(t_ns, float)
    return (1 + marshak_bath_coeff(name) * t**(float(T.delta) - 1))**0.25 * T.T0 * t**float(T.tau)


def analytic_profiles(name: str, x_cm, t_ns):
    """T_r, T (keV) at positions x (cm), time t (ns)"""
    T = TESTS[name]
    sol = solve_test(name)
    r = np.asarray(x_cm) / T.xF(t_ns)
    fr, gr = sol.profiles(r)
    Ts = T.T0 * t_ns**float(T.tau)
    return Ts * fr, Ts * gr


def verify_one(name):
    i = TEST_ORDER.index(name)
    T = TESTS[name]
    sol = solve_test(name)
    errs = []
    for r, row in TABLE_II.items():
        fr, gr = sol.profiles([r])
        errs.append(max(abs(fr[0] - row[i][0]), abs(gr[0] - row[i][1])))
    return dict(
        exponents_ok=bool(T.check_exponents()),
        A=T.A, B=T.B, A_user=T.A_user, B_user=T.B_user,
        xi0=sol.xi0, xi0_paper=T.xi0_paper,
        xi0_relerr=abs(sol.xi0 / T.xi0_paper - 1),
        xF_1ns=float(T.xF(1.0)), xF_user=T.xF_user,
        tableII_maxerr=float(max(errs)), regime=sol.regime,
        frakB=marshak_bath_coeff(name), S0=sol.S0)


def verify(verbose=True):
    out = {}
    for name in TEST_ORDER:
        T = TESTS[name]
        sol = solve_test(name)
        out[name] = verify_one(name)
        if verbose:
            o = out[name]
            print(f"{name}: A={o['A']:.4g} ({T.A_user}) B={o['B']:.4g} ({T.B_user}) "
                  f"xi0={o['xi0']:.6f} ({T.xi0_paper}) xF={o['xF_1ns']:.5f} ({T.xF_user}) "
                  f"TabII maxerr={o['tableII_maxerr']:.1e} [{sol.regime}] frakB={o['frakB']:.4g}")
    return out


if __name__ == "__main__":
    verify()
