"""Exponents of the subsonic ablation problem and the critical line gamma = d ln(m_f/m_s)/d ln t = 0.

On the critical line the heat region (Menahem's SubsonicHeatWave, independent of the target) and the
piston-driven shocked region share all time exponents, so the *coupled* problem is globally self-similar
(Garnier et al. 2006, Sec. IV, is the point omega = 0, tau = 1/(4+alpha-2beta)).
"""
from fractions import Fraction as F


def heat_exponents(alpha, beta, lam, mu, tau):
    """Time exponents of the heat region (Menahem's c, c1, c2, c3): m_f ~ t^a_m, V ~ t^a_V, u ~ t^a_u, p ~ t^a_p."""
    d = 1 / (4 + 2 * lam - 4 * mu)
    c = (3 * mu - 2 * lam - 2 + tau * (2 * (beta - alpha - 4) - beta * lam + mu * (4 + alpha))) * d
    c1 = -2 * d * (tau * (4 + alpha - 2 * beta) - 1)
    c2 = -d * (tau * (mu * (4 + alpha) - beta * (2 + lam)) - mu)
    c3 = -2 * d * (tau * (mu * (4 + alpha) - beta * lam - 4 - alpha) + 1 - mu)
    return dict(a_m=-c, a_V=c1, a_u=c2, a_p=c3)


def shock_exponents(a_p, omega):
    """PistonShock driven by p ~ t^a_p into rho0 x^-omega: m_s, u_p exponents."""
    return dict(a_ms=(a_p + 2) * (1 - omega) / (2 - omega), a_up=(a_p + omega) / (2 - omega))


def gamma_eps(alpha, beta, lam, mu, tau, omega):
    h = heat_exponents(alpha, beta, lam, mu, tau)
    return h["a_m"] - shock_exponents(h["a_p"], omega)["a_ms"]


def critical_omega(alpha, beta, lam, mu, tau):
    """omega*(tau) with gamma = 0: a_m (2-w) = (a_p+2)(1-w)."""
    h = heat_exponents(alpha, beta, lam, mu, tau)
    c, P = h["a_m"], h["a_p"] + 2
    return (2 * c - P) / (c - P)


AU = dict(alpha=F(3, 2), beta=F(8, 5), lam=F(1, 5), mu=F(7, 50))

if __name__ == "__main__":
    for tau in (F(0), F(158, 1285), 1 / (4 + AU["alpha"] - 2 * AU["beta"])):
        w = critical_omega(**AU, tau=tau)
        h = heat_exponents(**AU, tau=tau)
        print(f"tau={tau} omega*={w} ({float(w):.4f})  exps={ {k: str(v) for k, v in h.items()} }  "
              f"a_V check={h['a_m'] * w / (1 - w)}  gamma={gamma_eps(**AU, tau=tau, omega=w)}")
