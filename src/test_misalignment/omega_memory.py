"""omega_memory: does the early two-temperature deficit depend on omega through t_eq, or only through
how much mass the shock processes while the coupling is poor?  (md/misalignment/09_omega_memory.md)

Gold, T_s = 1 HeV (tau = 0), paper bath, rho0 x^-omega: omega = +0.5 (Test 3), 0 (Test 1), -0.5 (Test 4),
plus +-0.25 for the sweep.

  Part 1  the solver: t/t_eq, optical depth, m_f, m_s on each omega's own self-similar solution
  Part 2  the runs: chi = 1 against chi = 1000 (coupling) and chi = 1000 against the solver (patch)
  Part 3  hydro-only linear response of the shocked entropy to the drive pressure (the kernel)

    uv run python -m test_misalignment.omega_memory --solver
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import replace

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")

from rad_hydro_sim.verification import imc_vs_diffusion as ivd
from test_misalignment import final_results as F

OUT = ivd.REPO / "results" / "misalignment" / "omega_memory"
TEST_OF = {0.5: "test3", 0.0: "test1", -0.5: "test4"}
OMEGAS = (0.5, 0.25, 0.0, -0.25, -0.5)
PS = 1e-12


def tag(w):
    return ("p" if w >= 0 else "m") + f"{abs(w):.2f}".replace(".", "")


def base_case(w):
    """Test 1's case (gold, T_s = 1 HeV, tau = 0) with rho0 x^-omega."""
    hc = ivd.HYDRO_CASES[F.SPECS["test1"].label]
    c = ivd._hydro_case(replace(hc, x_max_mass=None), 2e-9)
    return replace(c, omega=float(w), T_initial_Kelvin=F.T_TARGET)


def solver(w):
    from menahem_new.ablation_solver_og import AblationSolver
    from rad_hydro_sim.verification.menahem_comparison import _ablation_kwargs_from_case
    p = OUT / "solvers" / f"solver_{tag(w)}.pkl"
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    s = AblationSolver(**_ablation_kwargs_from_case(base_case(w)))
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(s, f)
    return s


def heat_profile(s, t, n=400):
    hs = s.heat_solver
    mf = float(hs.ablated_mass(time=t))
    m = np.geomspace(2e-3 * mf, 0.9999 * mf, n)
    r = hs.solve(mass=m, time=t)
    return m, np.asarray(r["density"]), np.asarray(r["temperature"]), np.asarray(r["pressure"]), mf


def coupling(s, case, t):
    """median / surface t/t_eq over T > T_s/2, optical depth of that plasma, on the solution."""
    from rad_hydro_sim.simulation.radiation_step import a_Kelvin, c as c_light
    m, rho, T, p, mf = heat_profile(s, t)
    hot = T > 0.5 * T[0]
    cv = case.beta_Rosen * case.f_Kelvin * T**(case.beta_Rosen - 1) * rho**(-case.mu)
    sig = rho**(1 + case.lambda_) / (case.g_Kelvin * T**case.alpha)
    teq = rho * cv / (4 * a_Kelvin * T**3 * c_light * sig)
    tau = float(np.trapz((sig / rho)[hot], m[hot]))
    return dict(t_teq_median=float(np.median(t / teq[hot])), t_teq_surface=float(t / teq[0]), tau=tau, m_f=mf,
                rho_median=float(np.median(rho[hot])), T_median=float(np.median(T[hot])), p_f=float(p[-1]))


def shocked_mass(s, t):
    return float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])


def part1():
    times = np.array([0.3, 1, 3, 10, 30, 100, 300, 1000, 2000]) * PS
    res = {}
    for w in OMEGAS:
        s, case = solver(w), base_case(w)
        rows = []
        for t in times:
            c = coupling(s, case, t)
            c.update(t=float(t), m_s=shocked_mass(s, t))
            rows.append(c)
        ms = np.array([r["m_s"] for r in rows])
        a = np.polyfit(np.log(times[-4:]), np.log(ms[-4:]), 1)[0]
        hs = s.heat_solver
        res[tag(w)] = dict(omega=w, rows=rows, a_shock=float(a),
                           heat_params={k: float(getattr(hs, k)) for k in ("alpha", "beta", "mu", "lambdap", "f", "g")
                                        if hasattr(hs, k)})
        print(f"omega={w:+.2f}  m_s ~ t^{a:.4f}")
        for r in rows:
            print(f"   t={r['t']/PS:7.1f} ps  t/t_eq med={r['t_teq_median']:8.3f} srf={r['t_teq_surface']:8.3f}  "
                  f"tau={r['tau']:6.3f}  m_f={r['m_f']:.4e}  m_s={r['m_s']:.4e}  m_f/m_s={r['m_f']/r['m_s']:.3f}  "
                  f"rho_med={r['rho_median']:.3g}  p_f={r['p_f']:.4e}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "part1_solver.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    import logging
    logging.disable(logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", action="store_true")
    ap.add_argument("--runs", action="store_true")
    a = ap.parse_args(argv)
    if a.solver:
        part1()
    if a.runs:
        part2()



# --------------------------------------------------------------------------- Part 3: the kernel
EPS_STEP = 0.10
T_KERNEL = float(os.environ.get("OMEGA_MEMORY_TKERNEL", 30.0))


def step_run(t1: float, eps: float = EPS_STEP, t_end: float = 1e-9, test: str = "test3"):
    """Hydro only (test3_hydro_only's machinery: cold 300 K target, the test's fine mesh), driven at
    m = 0 by the solver's p_f(t) times (1 - eps) for t < t1 and exactly after: the step response of the
    shocked entropy.  eps = 0 is the baseline; step / baseline is the linear response."""
    from test_misalignment import test3_hydro_only as h
    w = OMEGA_OF[test]
    name = f"{test}_step_t{t1 / PS:g}ps_eps{eps:g}" if eps else f"{test}_base"
    if test == "test3" and eps:
        name = f"step_t{t1 / PS:g}ps_eps{eps:g}"          # the first two runs' names (300 K target)
    if test == "test3" and T_KERNEL == 30.0:
        # 30 K, as the rad-hydro runs: at 300 K the gold ahead of Test 3's shock (rho0 ~ 1e3-1e5 g/cm^3)
        # holds p0/p1 ~ 7e-3, enough to lower d ln A / d ln p1 by ~7% (finite-strength Hugoniot)
        name += "_30K"
        h.T_INITIAL[name] = 30.0
    h.OUT = OUT / "kernel_runs"
    h.SNAP_NS = (0.5, 1.0)
    if test != "test3":
        # a graded mesh fine enough for the matter shocked at t1/10 (a few x 1e-5 g/cm^2 in Test 4)
        from rad_hydro_sim.verification.imc_vs_diffusion import HydroCase
        preset = {"test1": "PRESET_PAPER_TEST1", "test4": "CONSTANT_TEMPERATURE_OMEGA_MINUS_0_5_FULL"}[test]
        m_dom = 1.2 * shocked_mass(solver(w), t_end)
        x_max = ((1.0 - w) * m_dom / 19.32) ** (1.0 / (1.0 - w))
        label = f"kernel_{test}"
        ivd.HYDRO_CASES[label] = HydroCase(preset, f"{test} kernel", N=25, case_items=(("x_max", x_max),),
                                           config=(("mesh", "log_mass"), ("log_mass_first", 1e-6),
                                                   ("log_mass_segments", ((1.03, 5e-6, 1.5e-3),
                                                                          (1.01, 1e-4, float("inf"))))))
        h.LABEL = label
        h.solver = lambda: solver(w)
    h.RUNS[name] = ("cold", "p_step")
    orig = h.make_drive

    def make_drive(start, drive, s):
        if drive != "p_step":
            return orig(start, drive, s)
        p0, c3 = h.solver_pressure_law(s)
        return ("pressure", lambda t: p0 * t**c3 * ((1.0 - eps) if t < t1 else 1.0))
    h.make_drive = make_drive
    h.run(name, t_end=t_end)




# --------------------------------------------------------------------------- Part 2: the runs
GAMMA = 1.25
RUNFILES = {
    "test3": {"chi1": "misalignment/test3_on_the_solver/runs/cold_2T_30K.npz",
              "chi1000": "misalignment/test3_on_the_solver/runs/cold_2T_30K_chi1000.npz"},
    "test1": {"chi1": "final/test1/runs/cold_2T.npz", "chi1000": "final/test1/runs/cold_chi1000.npz"},
    "test4": {"chi1": "final/test4/runs/cold_2T.npz", "chi1000": "final/test4/runs/cold_chi1000.npz"},
}
for _w, _n in ((0.25, "wp025"), (-0.25, "wm025")):
    RUNFILES[_n] = {"chi1": f"misalignment/omega_memory/runs/cold_chi1_omega{tag(_w)}.npz",
                    "chi1000": f"misalignment/omega_memory/runs/cold_chi1000_omega{tag(_w)}.npz"}
OMEGA_OF = {v: k for k, v in TEST_OF.items()}
OMEGA_OF.update(wp025=0.25, wm025=-0.25)
CASES = ("test3", "wp025", "test1", "wm025", "test4")


def load_run(test, which):
    return np.load(ivd.REPO / "results" / RUNFILES[test][which])


def frame(d, t):
    k = int(np.argmin(np.abs(d["t"] - t)))
    m = d["m"][k] if d["m"].ndim == 2 else d["m"]
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    return float(d["t"][k]), mc, d["rho"][k].astype(float), d["p"][k].astype(float)


def series_at(d, key, t):
    st, v = d["series_t"], d[key]
    ok = np.isfinite(v) & (st > 0)
    return float(np.interp(np.log(t), np.log(st[ok]), v[ok]))


def shock_time(s, m, t):
    """When the solver's shock reached mass m (m_s ~ t^a exactly)."""
    t_grid = np.geomspace(1e-16, t, 4000)
    ms = np.array([shocked_mass(s, x) for x in t_grid[::100]])
    a = np.polyfit(np.log(t_grid[::100]), np.log(ms), 1)
    return np.exp((np.log(m) - a[1]) / a[0]), a[0]


def part2(t=2e-9):
    res = {}
    for test in CASES:
        if not (ivd.REPO / "results" / RUNFILES[test]["chi1000"]).exists():
            continue
        w = OMEGA_OF[test]
        s = solver(w)
        d1, dk = load_run(test, "chi1"), load_run(test, "chi1000")
        t1, mc, rho1, p1 = frame(d1, t)
        tk, mck, rhok, pk = frame(dk, t)
        assert np.allclose(mc, mck)
        mf_sim = max(series_at(d1, "m_heat", t1), series_at(dk, "m_heat", tk))
        ms_sim = min(series_at(d1, "m_shock", t1), series_at(dk, "m_shock", tk))
        mf_sol, ms_sol = float(s.heat_solver.ablated_mass(time=t)), shocked_mass(s, t)
        sel = (mc > 1.5 * mf_sim) & (mc < 0.97 * ms_sim)
        sol = s.solve(mass=mc[sel], time=t)
        rs, ps_ = np.asarray(sol["density"]), np.asarray(sol["pressure"])
        e1, ek, es = p1[sel] / rho1[sel]**GAMMA, pk[sel] / rhok[sel]**GAMMA, ps_ / rs**GAMMA
        C, P = e1 / ek, ek / es
        ts, a = shock_time(s, mc[sel], t)
        dm = np.diff(np.concatenate(([0.0], mc)))[sel]
        wmean = lambda x: float(np.sum(x * dm) / np.sum(dm))
        oldest = float(shock_time(s, np.array([mf_sim]), t)[0][0])
        res[test] = dict(
            omega=w, t=t, a=a, m_f_sim=mf_sim, m_s_sim=ms_sim, m_f_sol=mf_sol, m_s_sol=ms_sol,
            oldest_surviving_ts=oldest,
            coupling_entropy_mean_deficit=wmean(1 - C), coupling_entropy_min=float(C.min()),
            patch_entropy_mean_dev=wmean(P - 1), total_entropy_mean_dev=wmean(e1 / es - 1),
            coupling_rho_rms=float(np.sqrt(wmean((rho1[sel] / rhok[sel] - 1)**2))),
            patch_rho_rms=float(np.sqrt(wmean((rhok[sel] / rs - 1)**2))),
            total_rho_rms=float(np.sqrt(wmean((rho1[sel] / rs - 1)**2))),
            shock_ratio_chi1=ms_sim / ms_sol,
            profile=dict(m=mc[sel].tolist(), ts=ts.tolist(), C=C.tolist(), P=P.tolist(),
                         rho1=(rho1[sel] / rs).tolist(), rhok=(rhok[sel] / rs).tolist()))
        r = res[test]
        print(f"{test} omega={w:+.1f}: m_f={mf_sim:.3e} (sol {mf_sol:.3e})  m_s={ms_sim:.3e} (sol {ms_sol:.3e})  "
              f"oldest surviving t_s = {oldest / PS:.3g} ps")
        print(f"   entropy, chi1/chi1000 (coupling): mean deficit {r['coupling_entropy_mean_deficit']:.4f}, "
              f"min {r['coupling_entropy_min']:.3f}; chi1000/solver (patch): mean {r['patch_entropy_mean_dev']:+.4f}; "
              f"chi1/solver: {r['total_entropy_mean_dev']:+.4f}")
        print(f"   density rms: coupling {r['coupling_rho_rms']:.4f}  patch {r['patch_rho_rms']:.4f}  "
              f"total {r['total_rho_rms']:.4f}")
    # the layer against time: surface matter temperature, chi = 1, and the front pressure chi1/chi1000
    tt = np.array([0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]) * PS
    T_s = base_case(0.0).T0_Kelvin
    layer = {}
    for test in [c for c in CASES if c in res]:
        d1, dk = load_run(test, "chi1"), load_run(test, "chi1000")
        Tm = [series_at(d1, "T_surface", x) / T_s for x in tt]
        pr = [series_at(d1, "p_dense", x) / series_at(dk, "p_dense", x) for x in tt]
        layer[test] = dict(t=tt.tolist(), Tm_surface=Tm, p_dense_chi1_over_chi1000=pr)
        print(f"{test}: T_m(0)/T_s  " + " ".join(f"{v:.3f}" for v in Tm))
        print(f"{test}: p_f chi1/chi1000 " + " ".join(f"{v:.3f}" for v in pr))
    res["layer"] = layer
    (OUT / "part2_runs.json").write_text(json.dumps(res))
    return res


if __name__ == "__main__" and not os.environ.get("OMEGA_MEMORY_STEP"):
    main()


def kernel_curve(test, t1, eps=EPS_STEP):
    """R(x), x = t_s/t1: ln(A_step/A_base)/ln(1 - eps) per shocked element, at the 0.5 and 1 ns snapshots."""
    from test_misalignment import test3_hydro_only as h
    kr = OUT / "kernel_runs"
    if test == "test3" and T_KERNEL == 30.0:
        step, base = kr / f"step_t{t1 / PS:g}ps_eps{eps:g}_30K.npz", kr / "test3_base_30K.npz"
    elif test == "test3":
        step = kr / f"step_t{t1 / PS:g}ps_eps{eps:g}.npz"
        base = ivd.REPO / "results" / "misalignment" / "test3_hydro_only" / "runs" / "cold_p_solver.npz"
    else:
        step, base = kr / f"{test}_step_t{t1 / PS:g}ps_eps{eps:g}.npz", kr / f"{test}_base.npz"
    ds, db = np.load(step), np.load(base)
    s = solver(OMEGA_OF[test])
    out = []
    for tsnap in (0.5e-9, 1e-9):
        ks, kb = int(np.argmin(np.abs(ds["t"] - tsnap))), int(np.argmin(np.abs(db["t"] - tsnap)))
        m = ds["m"][ks]
        mc = m - 0.5 * np.diff(m, prepend=0.0)
        As = ds["p"][ks] / ds["rho"][ks]**GAMMA
        Ab = db["p"][kb] / db["rho"][kb]**GAMMA
        m_sh = min(np.interp(tsnap, ds["series_t"], ds["m_shock"]), np.interp(tsnap, db["series_t"], db["m_shock"]))
        sel = (mc < 0.93 * m_sh) & (np.arange(mc.size) >= 3)
        ts, _ = shock_time(s, mc[sel], tsnap)
        out.append((ts / t1, np.log(As[sel] / Ab[sel]) / np.log(1.0 - eps), tsnap))
    return out


def part3(show=True):
    res = {}
    for test in ("test3", "test1", "test4"):
        for t1 in KERNEL_T1[test]:
            try:
                cur = kernel_curve(test, t1)
            except FileNotFoundError as e:
                print("missing", e)
                continue
            key = f"{test}_t{t1 / PS:g}ps"
            res[key] = [dict(x=c[0].tolist(), R=c[1].tolist(), tsnap=c[2]) for c in cur]
            if show:
                x, R = cur[-1][0], cur[-1][1]
                x5, R5 = cur[0][0], cur[0][1]
                xs = (0.03, 0.1, 0.3, 0.6, 1, 2, 3, 10, 30)
                f = lambda xx, RR, v: np.interp(np.log(v), np.log(np.sort(xx)), RR[np.argsort(xx)], left=np.nan, right=np.nan)
                print(f"{key}: R(x) at 1 ns / 0.5 ns  " + "  ".join(f"x={v:g}: {f(x, R, v):.3f}/{f(x5, R5, v):.3f}" for v in xs))
    (OUT / "part3_kernel.json").write_text(json.dumps(res))
    return res


KERNEL_T1 = {"test3": (3e-12,) if T_KERNEL == 30.0 else (3e-12, 3e-11), "test1": (3e-12, 3e-11), "test4": (3e-11, 1e-10)}


def kernel(test):
    """The step response R(x) of one omega, both t1 runs and both snapshots merged on a log-x grid,
    with a power-law tail fitted to the last decade."""
    xs, Rs = [], []
    for t1 in KERNEL_T1[test]:
        for c in kernel_curve(test, t1):
            xs.append(c[0]); Rs.append(c[1])
    x, R = np.concatenate(xs), np.concatenate(Rs)
    ok = np.isfinite(R) & (x > 0)
    x, R = x[ok], R[ok]
    grid = np.geomspace(1e-2, x.max() * 0.98, 300)
    edges = np.sqrt(grid[1:] * grid[:-1])
    edges = np.concatenate(([grid[0] / 1.03], edges, [grid[-1] * 1.03]))
    Rg = np.array([np.median(R[(x >= a) & (x < b)]) if np.any((x >= a) & (x < b)) else np.nan
                   for a, b in zip(edges[:-1], edges[1:])])
    good = np.isfinite(Rg)
    grid, Rg = grid[good], Rg[good]
    tail = grid > grid[-1] / 10
    pw = np.polyfit(np.log(grid[tail]), np.log(np.maximum(Rg[tail], 1e-6)), 1)
    return grid, Rg, pw


def predict_lnA(test, phi_t, phi_v, ts):
    """delta ln A(t_s) = int_0^inf phi(t_s/x) (-dR/dx) dx, phi = delta ln p_drive(t) (a log-t table;
    phi = 0 after the table).  R is flat below x = 0.01 (causality), so the sum starts there."""
    grid, Rg, pw = kernel(test)
    xt = grid[-1] * np.geomspace(1.05, 1e4, 120)
    xg = np.concatenate((grid, xt))
    Rx = np.concatenate((Rg, np.exp(np.polyval(pw, np.log(xt))), [0.0]))
    dR = Rx[:-1] - Rx[1:]
    xmid = np.concatenate((np.sqrt(xg[1:] * xg[:-1]), [xg[-1] * 1.5]))
    lt = np.log(phi_t)
    return np.array([float(np.sum(np.interp(np.log(t / xmid), lt, phi_v, left=phi_v[0], right=0.0) * dR))
                     for t in np.atleast_1d(ts)])


def run_extra(w: float, chi: float, t_end: float = 2e-9):
    """The cold start of Tests 1/4 (final_results 'cold_2T' / 'cold_chi1000' rules) at another omega."""
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    path = OUT / "runs" / f"cold_chi{chi:g}_omega{tag(w)}.npz"
    if path.exists():
        return path
    case, cfg = F.case_and_config("test1", "cold_2T" if chi == 1 else "cold_chi1000", t_end)
    s = solver(w)
    m_dom = 1.15 * shocked_mass(s, t_end)
    x_max = ((1.0 - w) * m_dom / case.rho0) ** (1.0 / (1.0 - w))
    case = replace(case, omega=float(w), x_max=x_max, chi=float(chi), t_sec_end=t_end, bath_correction=None)
    segs = ((1.03, 2.16e-5, 0.0085), (1.003, max(2e-4, m_dom / 1500), float("inf")))
    cfg.update(log_mass_segments=segs)
    _, _, meta, hist = simulate_rad_hydro(case, SimulationConfig(**cfg))
    m = hist.m[0]
    rho_init = ivd._initial_density(m, case)
    fr = np.array([F.fronts(m, hist.T_material[k], hist.rho[k], hist.p[k], rho_init) for k in range(hist.t.size)])
    keep = np.unique(np.concatenate(([int(np.argmin(np.abs(hist.t - x))) for x in
                                      np.geomspace(max(hist.t[1], 1e-15), t_end, 300)], [hist.t.size - 1])))
    path.parent.mkdir(parents=True, exist_ok=True)
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    np.savez(path, t=hist.t[keep], m=m, x=f32(hist.x[keep]), rho=f32(hist.rho[keep]), p=f32(hist.p[keep]),
             T_material=f32(hist.T_material[keep]), T_rad=f32(hist.T[keep]), series_t=hist.t, m_heat=fr[:, 0],
             m_shock=fr[:, 1], p_dense=fr[:, 2], T_surface=hist.T_material[:, 0], chi=chi)
    print(f"  ran {path.name}", flush=True)
    return path


if __name__ == "__main__" and os.environ.get("OMEGA_MEMORY_STEP"):
    import logging
    logging.disable(logging.INFO)
    step_run(float(os.environ["OMEGA_MEMORY_STEP"]), eps=float(os.environ.get("OMEGA_MEMORY_EPS", EPS_STEP)),
             test=os.environ.get("OMEGA_MEMORY_TEST", "test3"))
