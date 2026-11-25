"""Check: CriticalShock with the front at m_f -> 0 and no jump reproduces Menahem's PistonShock."""
import _paths, time, numpy as np  # noqa
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve, CriticalShock, NS
from critical_line import heat_exponents, critical_omega
from piston_shock import PistonShock
kw = au_heat_kwargs(); t0 = time.time()
h = heat_solve(kw, 0.0); print(f"heat solve {time.time()-t0:.1f}s  xsi_f={h.xsi_f:.8g} Pf={h.Pf:.8g}")
ex = heat_exponents(kw["alpha"], kw["beta"], kw["lambdap"], kw["mu"], 0.0)
w = float(critical_omega(kw["alpha"], kw["beta"], kw["lambdap"], kw["mu"], 0.0))
for rho0 in (19.32, 1.0):
    ps = PistonShock(rho0=rho0, omega=w, p0=h.Pf * h.A**h.a3 * h.B**h.b3, tau=h.c3, gamma=1.25); ps.find_xsi_s_bisect()
    sh = CriticalShock(rho0=rho0, omega=w, gamma=1.25, ex=ex)
    r = sh.shoot(p_heat=h.Pf * h.p_scale(NS), m_f=1e-12 * h.ablated_mass(time=NS), t=NS)
    print(rho0, "mine m_s", r["m_s"], " PistonShock m_s", ps.shocked_mass(time=NS) if ps else None, " u_p mine", r["u"], " PS", ps.piston_velocity(time=NS) if ps else None, " m_f", h.ablated_mass(time=NS))
