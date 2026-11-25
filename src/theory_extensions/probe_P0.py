import _paths, sys  # noqa
from fractions import Fraction
from au_kwargs import au_heat_kwargs
from coupled_critical import MovingFrontHeatWave
import subsonic_heat_wave as shw
shw.NumericalParameters.P0_err_fatal = 1.0
kw = au_heat_kwargs(tau=float(Fraction(sys.argv[1])))
for U_a in map(float, sys.argv[2:]):
    h = MovingFrontHeatWave(**kw); h.U_a = U_a; h.plot_profiles = lambda *a, **k: None
    try:
        h.find_xsi_f(); print(f"U_a={U_a}: xsi_f={h.xsi_f:.6g} Pf={h.Pf:.6g} P0={h.P0:.4g} T0={h.T0:.6f} U0={h.U0:.4g}", flush=True)
    except SystemExit:
        print(f"U_a={U_a}: FAILED P0={h.P0} T0={h.T0}", flush=True)
