"""Gatekeeper (Gemini review, Part 2 item 1): is tau* = -158/251 inside the 1T subsonic domain, and does the 1T solver converge there?
Also: Lambda exponent with separate Planck/Rosseland exponents."""
import _paths, sys  # noqa
from fractions import Fraction as F
from critical_line import heat_exponents, AU
from au_kwargs import au_heat_kwargs
from coupled_critical import MovingFrontHeatWave
import subsonic_heat_wave as shw

def lambda_exponent(tau, aR=F(3, 2), lR=F(1, 5), aP=F(3, 2), lP=F(1, 5), **mat):
    """Lambda = kP kR m_f^2 ~ t^this, kX = gX T^-aX rho^lX, rho ~ t^-a_V, T ~ t^tau."""
    h = heat_exponents(**mat, tau=tau)
    return -tau * (aP + aR) - h["a_V"] * (lP + lR) + 2 * h["a_m"]

def tau_star(**kw):
    l0 = lambda_exponent(F(0), **kw); l1 = lambda_exponent(F(1), **kw)
    return -l0 / (l1 - l0)

if __name__ == "__main__":
    ts = tau_star(**AU)
    h = heat_exponents(**AU, tau=ts)
    print(f"tau* = {ts} = {float(ts):.4f}; a_m (m_f exponent) = {h['a_m']} = {float(h['a_m']):.4f}; a_p = {h['a_p']} = {float(h['a_p']):.4f}")
    print(f"  Lambda exponent at tau=0: {lambda_exponent(F(0), **AU)} = {float(lambda_exponent(F(0), **AU)):.4f}")
    shw.NumericalParameters.P0_err_fatal = 2e-2
    for tau in (float(ts), -0.3, -0.1):
        try:
            hw = None
            hw = MovingFrontHeatWave(**au_heat_kwargs(tau=tau)); hw.plot_profiles = lambda *a, **k: None
            hw.find_xsi_f(); print(f"  1T solver at tau={tau:.4f}: OK xsi_f={hw.xsi_f:.5g} Pf={hw.Pf:.5g} P0={hw.P0:.3g} T0={hw.T0:.5f}")
        except BaseException as e:
            print(f"  1T solver at tau={tau:.4f}: FAILED ({type(e).__name__}: {e}) P0={getattr(hw, 'P0', None)}")
