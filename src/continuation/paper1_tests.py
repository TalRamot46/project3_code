"""Paper I: S-M (patched) vs the first-order generalized model (POC-2: body force f1 + moving front + swallowing jump)
for the paper's Tests 1, 2, 4, 5, 6, against the 1T-limit (chi = 1000) cold-start rad-hydro runs.

    python paper1_tests.py test4 [ncell]   -> results/continuation/paper1/tests_<test>.json
"""
import sys, json, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory_extensions"))
import _paths  # noqa
import numpy as np
from coupled_critical import heat_solve
from heat_first_order import HeatODE
from piston_shock import PistonShock
from target_hydro import TargetHydro, shock_mass

REPO = _paths.REPO
OUT = REPO / "results" / "continuation" / "paper1"; OUT.mkdir(parents=True, exist_ok=True)
PKL = {"test1": "test1_full", "test2": "test2_full", "test3": "test3_smooth", "test4": "test4_full",
       "test5": "test5_full", "test6": "test6_full"}
SIM = {"test1": REPO / "results/final/test1/runs/cold_chi1000.npz",
       "test4": REPO / "results/final/test4/runs/cold_chi1000.npz",
       "test5": REPO / "results/misalignment/cu_long/runs/cold_chi1000.npz",
       "test6": REPO / "results/misalignment/al_long/runs/cold_chi1000.npz"}
TIMES = {"test1": [0.5, 1, 2, 5, 10, 20], "test2": [0.5, 1, 1.5, 2], "test4": [0.5, 1, 2, 5, 10, 20, 50],
         "test5": [0.5, 1, 2, 5, 10, 20, 50], "test6": [0.5, 1, 2, 5, 10, 20, 50]}


def sim_series(test):
    if test == "test2":
        out = {}
        for tn in TIMES[test]:
            d = np.load(REPO / f"results/theory_extensions/poc2/sim/test2_Dirichlet_h2_{tn:.3f}ns.npz")
            out[tn] = (float(d["m_heat"][-1]), float(d["m_shock"][-1]))
        return out, "Dirichlet T_s, chi=1000, h/2 mesh"
    d = np.load(SIM[test], allow_pickle=True)
    st = d["series_t"]; out = {}
    for tn in TIMES[test]:
        j = int(np.argmin(abs(st - tn * 1e-9)))
        if abs(st[j] - tn * 1e-9) < 0.02 * tn * 1e-9:
            out[tn] = (float(d["m_heat"][j]), float(d["m_shock"][j]))
    return out, "Marshak paper bath, chi=1000, 30 K cold start"


def kwargs_of(test):
    s = pickle.load(open(REPO / "results/patching_poc" / f"solver_{PKL[test]}.pkl", "rb"))
    h, p = s.heat_solver, s.shock_solver
    kw = dict(Tb=h.Tb, tau=h.tau, g=h.g, alpha=h.alpha, lambdap=h.lambdap, f=h.f, beta=h.beta, mu=h.mu, gamma=h.gamma)
    return kw, dict(rho0=p.rho0, omega=p.omega, gamma=h.gamma)


def run(test, ncell=3000):
    kw, tg = kwargs_of(test)
    h = heat_solve(kw, 0.0); ode = HeatODE(h)
    om, G = tg["omega"], tg["gamma"]
    try:
        ps = PistonShock(rho0=tg["rho0"], omega=om, p0=h.Pf * h.A ** h.a3 * h.B ** h.b3, tau=h.c3, gamma=G)
        ps.find_xsi_s_bisect()
    except AssertionError:      # Cu: the bisection hits the origin guard; use the paper solver's own shock (same p0 to 1e-4)
        ps = pickle.load(open(REPO / "results/patching_poc" / f"solver_{PKL[test]}.pkl", "rb")).shock_solver
        print("  using the pickled PistonShock", ps.p0 / (h.Pf * h.A ** h.a3 * h.B ** h.b3))
    c_u = (h.c3 + om) / (2 - om); gamma = c_u - h.c2
    f1 = ode.solve_first_order(gamma)
    dPrel = f1["dPf"] / h.Pf
    a_mf = -h.c
    mf = lambda t: h.ablated_mass(time=t)
    pf = lambda t: h.Pf * h.p_scale(t)
    g = lambda t: c_u * ps.piston_velocity(time=t) / h.u_scale(t)
    times = np.array(TIMES[test]) * 1e-9
    sims, simnote = sim_series(test)
    out = dict(test=test, kw={k: float(v) for k, v in kw.items()}, target=tg, n_cells=ncell, c_u=c_u, gamma=gamma,
               a_m=a_mf, a_p=h.c3, dPf_dg=f1["dPf"], dxif_dg=f1["dxi_f"], Pf=h.Pf, xi_f=h.xsi_f,
               times_ns=TIMES[test], sim_note=simnote,
               sim_m_heat=[sims.get(tn, (np.nan, np.nan))[0] for tn in TIMES[test]],
               sim_m_shock=[sims.get(tn, (np.nan, np.nan))[1] for tn in TIMES[test]],
               m_f=[mf(t) for t in times], patched=[float(ps.shocked_mass(time=t)) for t in times],
               g=[g(t) for t in times])
    out["eps"] = [a / b for a, b in zip(out["m_f"], out["patched"])]
    drives = {"f1": lambda t, v, m: pf(t) * (1 + g(t) * dPrel),
              "f1+jump": lambda t, v, m: pf(t) * (1 + g(t) * dPrel) - (a_mf * m / t) ** 2 * v}
    for name, pfun in drives.items():
        w = time.time()
        th = TargetHydro(rho0=tg["rho0"], omega=om, gamma=G, m_front=mf, p_front=pfun,
                         m_max=1.4 * ps.shocked_mass(time=times[-1]), n_cells=ncell, front="massless")
        snaps, _ = th.run(times)
        ms = []
        for s in snaps:
            rho_init = np.diff(s["M"]) / np.diff(th.initial_position(s["M"]))
            ms.append(float(shock_mass(s["M"], s["v"], rho_init)))
        out[name] = ms
        out[name + "_secs"] = time.time() - w
    print(f"{test}: gamma={gamma:+.4f} c_u={c_u:+.4f} dPf/dg={f1['dPf']:+.4f} ({simnote})")
    for k, tn in enumerate(TIMES[test]):
        s = out["sim_m_shock"][k]
        print(f"  {tn:5g} ns eps={out['eps'][k]:.3f}  sim/SM={s / out['patched'][k]:.4f}  sim/f1={s / out['f1'][k]:.4f}"
              f"  sim/gen={s / out['f1+jump'][k]:.4f}   heat sim/SM={out['sim_m_heat'][k] / out['m_f'][k]:.4f}", flush=True)
    json.dump(out, open(OUT / f"tests_{test}.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    test = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    run(test, n)
