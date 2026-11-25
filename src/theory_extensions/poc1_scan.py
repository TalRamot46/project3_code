"""POC-1 scan: coupled vs patched on the critical line (Au, tau=0, omega*=100/199), varying rho0 (i.e. eps).
Usage: python poc1_scan.py [--tau 10/23] rho0 [rho0 ...]   -> results/theory_extensions/poc1/runs/rho0_<v>.json
"""
import _paths, sys, json, time, numpy as np  # noqa
from au_kwargs import au_heat_kwargs
from coupled_critical import solve_coupled, heat_solve, NS
from piston_shock import PistonShock
OUT = _paths.RESULTS / "poc1" / "runs"; OUT.mkdir(parents=True, exist_ok=True)
G = 1.25

def patched(kw, rho0, omega, t=NS):
    h = heat_solve(kw, 0.0)
    ps = PistonShock(rho0=rho0, omega=omega, p0=h.Pf * h.A**h.a3 * h.B**h.b3, tau=h.c3, gamma=G); ps.find_xsi_s_bisect()
    m_f = h.ablated_mass(time=t)
    r = ps.solve(mass=np.array([m_f, 0.5 * (m_f + ps.shocked_mass(time=t))]), time=t)
    mm = np.concatenate([np.linspace(m_f * 1e-3, m_f * (1 - 1e-9), 200), np.linspace(m_f, ps.shocked_mass(time=t) * (1 - 1e-9), 200)])
    hp = h.solve(mass=mm[:200], time=t); sp = ps.solve(mass=mm[200:], time=t)
    prof = dict(m=mm.tolist(), p=np.concatenate([hp["pressure"], sp["pressure"]]).tolist(),
                u=np.concatenate([hp["velocity"], sp["velocity"]]).tolist(), rho=np.concatenate([hp["density"], sp["density"]]).tolist())
    return dict(profile=prof, m_f=m_f, m_s=ps.shocked_mass(time=t), p_f=h.Pf * h.p_scale(t), u_piston=ps.piston_velocity(time=t),
                x_s=ps.shock_position(time=t), p_at_mf=float(r["pressure"][0]), u_at_mf=float(r["velocity"][0]), xsi_f=h.xsi_f)

if __name__ == "__main__":
    from fractions import Fraction
    args = sys.argv[1:]; tau = 0.0
    if args and args[0] == "--tau": tau = float(Fraction(args[1])); args = args[2:]
    kw = au_heat_kwargs(tau=tau)
    tag = "" if tau == 0 else f"tau{tau:.4f}_"
    for rho0 in map(float, args):
        t0 = time.time(); print(f"rho0={rho0}", flush=True)
        h, r, sh, hist, omega = solve_coupled(kw, rho0=rho0, gamma=G)
        P = patched(kw, rho0, omega)
        sol = r["sol"]; m_grid = np.linspace(r["m_s"], h.ablated_mass(time=NS), 200)
        prof = sol.sol(m_grid)
        mh = np.linspace(h.ablated_mass(time=NS) * 1e-3, h.ablated_mass(time=NS) * (1 - 1e-9), 200)
        hp = h.solve(mass=mh, time=NS)
        Vsh = (r["A_s"] * (m_grid / r["m_s"]) ** sh.kA / prof[1]) ** (1 / sh.g)
        res = dict(tau=tau, rho0=rho0, omega=omega, t=NS, gamma=G,
                   coupled=dict(m_f=h.ablated_mass(time=NS), m_s=r["m_s"], p_f_heat=r["p_heat"], p_plus=r["p"], V_plus=r["V"],
                                u_front=r["u_heat"], u_plus=r["u"], mdot_f=r["mdot_f"], U_a=hist[-1]["U_new"], Pf_hat=h.Pf, xsi_f=h.xsi_f,
                                shock_u=r["u1"], shock_p=r["p1"]),
                   patched=P, history=hist,
                   shock_profile=dict(m=m_grid.tolist(), u=prof[0].tolist(), p=prof[1].tolist(), rho=(1 / Vsh).tolist()),
                   heat_profile=dict(m=mh.tolist(), u=hp["velocity"].tolist(), p=hp["pressure"].tolist(), rho=hp["density"].tolist()), secs=time.time() - t0)
        c = res["coupled"]
        print(f"  eps coupled={c['m_f']/c['m_s']:.5f} patched={P['m_f']/P['m_s']:.5f} | m_s coupled/patched={c['m_s']/P['m_s']:.5f} "
              f"| p_f coupled/patched={c['p_f_heat']/P['p_f']:.5f} | patched step Pi={P['p_at_mf']/P['p_f']:.5f} | u_front/u_piston={c['u_front']/P['u_piston']:.4f} ({res['secs']:.0f}s)", flush=True)
        json.dump(res, open(OUT / f"{tag}rho0_{rho0:g}.json", "w"), indent=1)
