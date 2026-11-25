"""Test 3: from the early non-equilibrium front to the frozen entropy deficit of the shocked region.

Study test3_photon_leakage (md/misalignment/08_photon_leakage.md § 4).  main(): the chain below; derivation(): the
link-by-link derivation of § 4 (front T_m -> P_a -> shock speed D_s -> strong-shock Hugoniot adiabat -> rho, T).
The chain:
  1. Early on (t ~< t_eq) the matter at the heat front lags the radiation, T_m < T_r, and radiation leaks past
     the front (q(m_f+) != 0; the solver has q(m_f) = 0 and T_m = T_r).
  2. The front (ablation) pressure is the matter's, P_f = r f rho_f^(1-mu) T_m^beta, so it falls short of the
     solver's: Pi_f(t) = P_f,sim / P_f,sol.
  3. The subsonic piston drives the shock with that pressure; the post-shock pressure P_sh(t) follows P_f(t).
  4. Strong shock: A = P/rho^gamma = P_sh(t_s) / [rho0(m) (gamma+1)/(gamma-1)]^gamma is set when the shock passes
     the element (t_s), so A_sim/A_sol(m) = P_sh,sim(t_s)/P_sh,sol(t_s) =: Pi_sh(t_s).
  5. Afterwards the element is adiabatic (H ~ 1e-12): A_sim/A_sol(m) is frozen in Lagrangian mass.
  6. The pressure re-equilibrates to the solver's (P/P_sol ~ 1), hence rho/rho_sol = (A/A_sol)^(-1/gamma) and
     T/T_sol = (rho/rho_sol)^((mu-1)/beta).
  7. With m_s ~ t^a (a = 0.517) the element at y = m/m_s(t) was shocked at t_s = t y^(1/a): the deficit occupies
     y < (t_neq/t)^a and A_sim/A_sol(y, t) = Pi_sh(t y^(1/a)) at every t: all times collapse on one curve.

    uv run python -m test_misalignment.test3_photon_leakage_figures --only entropy
"""
from __future__ import annotations

import json
import logging

import numpy as np

logging.disable(logging.INFO)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rad_hydro_sim.verification import imc_vs_diffusion as ivd
from test_misalignment import final_figures as FF
from test_misalignment import test3_photon_leakage as L
from test_misalignment import test3_photon_leakage_figures as G

TEST = "test3"
FIG = G.FIG
A_EXP = 0.517
C_LIGHT, A_RAD = 2.99792458e10, 7.5657e-15


def solver_at(m, t):
    """Solver rho, p, T at masses m [g/cm^2] (NaN outside (0, m_s))."""
    res, mf, ms = FF.solver_on_grid(TEST, t, np.asarray(m, float))
    return res, mf, ms


def series(d, case):
    """Per frame: t, fronts (sim), front and post-shock pressures, T_m/T_r and fluxes at the front."""
    g = FF.gamma(TEST)
    out = []
    for k in range(d["t"].size):
        t = float(d["t"][k])
        if t < 2e-12:
            continue
        n = int(d["ncell"][k])
        m = d["m"][k][:n].astype(float)
        mc = m - 0.5 * np.diff(m, prepend=0.0)
        T, R, rho, p = (np.asarray(d[q][k][:n], float) for q in ("T_material", "T_rad", "rho", "p"))
        mh, msh, pf = ivd.fronts_of_profile(m, T, rho, p, ivd._initial_density(m, case))
        if not (np.isfinite(mh) and np.isfinite(msh)):
            continue
        # solver fronts and pressures
        s = FF.solver(TEST)
        mf_s = float(s.heat_solver.ablated_mass(time=t))
        ms_s = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
        mm = np.concatenate((np.linspace(0.01, 0.999, 400) * mf_s, [1.02 * mf_s, 1.05 * mf_s, 0.3 * ms_s, 0.99 * ms_s, 0.995 * ms_s]))
        res, _, _ = solver_at(mm, t)
        pf_sol, psh_sol = res["p"][400], res["p"][-1]
        Ts, rs = res["T"][:400], res["rho"][:400]
        qs = -C_LIGHT * A_RAD * case.g_Kelvin * np.sqrt(Ts[1:] * Ts[:-1])**case.alpha * np.sqrt(rs[1:] * rs[:-1])**(-case.lambda_) \
            / 3.0 * np.diff(Ts**4) / np.diff(mm[:400])
        mq = 0.5 * (mm[1:400] + mm[:399])
        qsol_in = float(np.interp(0.3 * mf_s, mq, qs))
        qsol_f = float(qs[-1])
        # simulation: front pressure just past the heat front (max over 15 cells, as final_results.fronts),
        # post-shock pressure: max p in [0.9, 1.0] of the simulated shock mass
        j = int(np.searchsorted(mc, mh))
        pf_sim = float(np.nanmax(p[j:j + 15]))
        win = (mc > 0.9 * msh) & (mc < 1.0 * msh)
        psh_sim = float(np.nanmax(p[win])) if win.any() else np.nan
        # matter/radiation at the front: mass-averaged over the last 30% of the ablated layer before m_f
        lay = (mc > 0.7 * mh) & (mc < mh)
        tm_tr = float(np.average(T[lay] / R[lay], weights=np.diff(m, prepend=0.0)[lay])) if lay.any() else np.nan
        # Rosseland flux at faces: q = -(c a g T^alpha / 3 rho^lambda) dT_r^4/dm
        Tf = np.sqrt(T[1:] * T[:-1])
        rf = np.sqrt(rho[1:] * rho[:-1])
        q = -C_LIGHT * A_RAD * case.g_Kelvin * Tf**case.alpha * rf**(-case.lambda_) / 3.0 * np.diff(R**4) / np.diff(mc)
        mfc = 0.5 * (mc[1:] + mc[:-1])
        q_in = float(np.interp(0.3 * mh, mfc, q))
        q_f = float(np.interp(mh, mfc, q))
        q_past = float(np.interp(1.05 * mh, mfc, q))
        # decay length past the front: where |q| falls to 1e-3 of q(m_f)
        beyond = (mfc > mh) & (np.abs(q) < 1e-3 * abs(q_f))
        l_dec = float((mfc[beyond][0] - mh) / mh) if beyond.any() else np.nan
        # entropy just created: A_sim/A_sol over [0.85, 0.97] of the simulated shock mass (solver at the same m)
        post = (mc > 0.85 * msh) & (mc < 0.97 * msh) & (mc < 0.99 * ms_s)
        if post.sum() >= 2:
            rp, _, _ = solver_at(np.concatenate(([1.02 * mf_s, 1.05 * mf_s, 0.3 * ms_s], mc[post])), t)
            Apost = float(np.median((p[post] / rho[post]**g) / (rp["p"][3:] / rp["rho"][3:]**g)))
        else:
            Apost = np.nan
        out.append(dict(t=t, mh=mh, A_post=Apost, msh=msh, mf_sol=mf_s, ms_sol=ms_s, pf_sim=pf_sim, pf_sol=pf_sol,
                        psh_sim=psh_sim, psh_sol=psh_sol, tm_tr=tm_tr, q_in=q_in, q_f=q_f, q_past=q_past, l_dec=l_dec,
                        qsol_in=qsol_in, qsol_f=qsol_f))
    # shock speed ratio (dm_sh/dt)_sim / (dm_s/dt)_sol; strong shock: A ~ D^2 rho0^(1-gamma) -> A ratio = (D ratio)^2
    t = np.array([x["t"] for x in out])
    if t.size > 5:
        lm = np.log([x["msh"] for x in out]); ls_ = np.log([x["ms_sol"] for x in out]); lt = np.log(t)
        a_sim = np.gradient(lm, lt); a_sol = np.gradient(ls_, lt)
        # D ratio = (m_sim a_sim)/(m_sol a_sol) ; smooth the log-derivative over ~9 frames
        ker = np.ones(9) / 9
        a_sim = np.convolve(a_sim, ker, mode="same")
        for x, r1, r2 in zip(out, a_sim, a_sol):
            x["D_ratio"] = (x["msh"] * r1) / (x["ms_sol"] * r2)
    return out


def entropy_profile(d, t, case):
    """Measured A_sim/A_sol on the run's Lagrangian cells at the frame nearest t (shocked region only)."""
    g = FF.gamma(TEST)
    k = int(np.argmin(np.abs(np.log(np.maximum(d["t"], 1e-30) / t))))
    n = int(d["ncell"][k])
    m = d["m"][k][:n].astype(float)
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    rho, p, T = (np.asarray(d[q][k][:n], float) for q in ("rho", "p", "T_material"))
    t = float(d["t"][k])
    s = FF.solver(TEST)
    mf_s = float(s.heat_solver.ablated_mass(time=t))
    ms_s = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    ok = (mc > 1.5 * mf_s) & (mc < 0.95 * ms_s)
    res, _, _ = solver_at(mc[ok], t)
    A = (p[ok] / rho[ok]**g) / (res["p"] / res["rho"]**g)
    return dict(t=t, m=mc[ok], y=mc[ok] / ms_s, A=A, rho=rho[ok] / res["rho"], p=p[ok] / res["p"], T=T[ok] / res["T"],
                ts=t * (mc[ok] / ms_s) ** (1 / A_EXP))


def main():
    case = FF.case_of(TEST)
    g = FF.gamma(TEST)
    runs = G.load()
    keys = [k for k in ("cold_2T", "relay_2T", "cold_imc1", "relay_imc1") if k in runs]
    names = {"cold_2T": "2T χ=1, cold", "relay_2T": "2T χ=1, relay", "cold_imc1": "IMC, cold", "relay_imc1": "IMC, relay"}
    cols = {"cold_2T": FF.BLUE, "relay_2T": FF.GREEN, "cold_imc1": FF.ORANGE, "relay_imc1": FF.PURPLE}
    ser = {k: series(runs[k], case) for k in keys}
    prof_times = (2e-9, 1e-8, 5e-8)
    prof = {k: [entropy_profile(runs[k], t, case) for t in prof_times if runs[k]["t"][-1] >= 0.97 * t] for k in keys}

    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))
    # (a) front: T_m/T_r and leak fraction
    for k in keys:
        S = ser[k]
        t = np.array([x["t"] for x in S]) * 1e9
        ax[0, 0].plot(t, [x["tm_tr"] for x in S], color=cols[k], label=names[k] + r": $T_m/T_r$ (front layer)")
        if "imc" in k:      # the IMC T_r tally is noisy/zero in cells: the Rosseland flux formula does not apply
            continue
        ax[0, 0].plot(t, [x["q_past"] / x["q_in"] for x in S], color=cols[k], ls="--",
                      label=names[k] + r": $q(1.05\,m_f)/q_{in}$")
        ax[0, 0].plot(t, [x["q_f"] / x["q_in"] for x in S], color=cols[k], ls="-.", lw=1,
                      label=names[k] + r": $q(m_f)/q_{in}$")
    S0 = ser[keys[0]]
    ax[0, 0].plot(np.array([x["t"] for x in S0]) * 1e9, [x["qsol_f"] / x["qsol_in"] for x in S0], color="k", ls="-.", lw=1,
                  label=r"solver: $q(m_f^-)/q_{in}$ (absorbed in its front jump)")
    ax[0, 0].set_xscale("log"); ax[0, 0].set_yscale("log"); ax[0, 0].set_ylim(1e-9, 2); ax[0, 0].set_xlabel("t [ns]")
    ax[0, 0].set_title("1. Front non-equilibrium and flux leak past the front", fontsize=10.5)
    ax[0, 0].legend(fontsize=7, loc="lower left")
    # (b) pressures
    for k in keys:
        S = ser[k]
        t = np.array([x["t"] for x in S]) * 1e9
        ax[0, 1].plot(t, [x["pf_sim"] / x["pf_sol"] for x in S], color=cols[k], label=names[k] + r": $\Pi_f = P_f/P_{f,sol}$")
        ax[0, 1].plot(t, [x["A_post"] for x in S], color=cols[k], ls="--", lw=2,
                      label=names[k] + r": $A/A_{sol}$ created at the shock at $t$")
        ax[0, 1].plot(t / 0.475, [x["pf_sim"] / x["pf_sol"] for x in S], color=cols[k], ls="-.", lw=0.9, alpha=0.7,
                      label=names[k] + r": $\Pi_f(t - \tau_{ac})$, $\tau_{ac} = 0.525\,t$ (front→shock sound time)")
        ax[0, 1].plot(t, [x["tm_tr"]**case.beta_Rosen for x in S], color=cols[k], ls=":", lw=1,
                      label=names[k] + r": $(T_m/T_r)^\beta$")
    ax[0, 1].axhline(1, color="k", lw=0.7, ls=":")
    ax[0, 1].set_xscale("log"); ax[0, 1].set_ylim(0.5, 1.2); ax[0, 1].set_xlim(1e-3, 100); ax[0, 1].set_xlabel("t [ns]")
    ax[0, 1].set_title("2–3. Front pressure deficit and the entropy created at the shock", fontsize=10.5)
    ax[0, 1].legend(fontsize=7, loc="lower right")
    # (c) collapse: measured A ratio vs shock time t_s, against Pi_sh(t_s)
    for k in keys:
        S = ser[k]
        t = np.array([x["t"] for x in S])
        pi = np.array([x["psh_sim"] / x["psh_sol"] for x in S])
        ax[0, 2].plot(t * 1e9, [x["A_post"] for x in S], color=cols[k], lw=3, alpha=0.5, ls="-.",
                      label=names[k] + r": $A/A_{sol}$ just behind the shock at $t$ (creation)")
        for P, ls in zip(prof[k], ("-", "--", ":")):
            ax[0, 2].plot(P["ts"] * 1e9, P["A"], color=cols[k], ls=ls, lw=1.1,
                          label=names[k] + f": measured $A/A_{{sol}}$ at {P['t'] * 1e9:.3g} ns")
    ax[0, 2].axhline(1, color="k", lw=0.7, ls=":")
    ax[0, 2].set_xscale("log"); ax[0, 2].set_ylim(0.7, 1.1); ax[0, 2].set_xlabel(r"shock time $t_s = t\,y^{1/a}$ [ns]")
    ax[0, 2].set_title(r"4–5, 7. Frozen: $A/A_{sol}(y,t)$ = creation value at $t_s = t\,y^{1/a}$", fontsize=10.5)
    ax[0, 2].legend(fontsize=7, loc="lower right")
    # (d) density and temperature from the entropy (isobaric re-equilibration)
    for j, (q, lab, expo) in enumerate((("rho", r"$\rho/\rho_{sol}$", -1 / g),
                                        ("T", r"$T/T_{sol}$", -1 / g * (case.mu - 1) / case.beta_Rosen))):
        a = ax[1, j]
        for k in keys:
            for P, ls in zip(prof[k], ("-", "--", ":")):
                a.plot(P["y"], P[q], color=cols[k], ls=ls, lw=1.3, label=names[k] + f", {P['t'] * 1e9:.3g} ns: measured")
                a.plot(P["y"], P["A"]**expo, color="k", ls=ls, lw=0.8, alpha=0.6)
        a.axhline(1, color="k", lw=0.7, ls=":")
        a.set_xscale("log"); a.set_xlim(3e-3, 1); a.set_xlabel(r"$y = m/m_s(t)$")
        a.set_title(f"6. {lab}: measured (colour) vs $(A/A_{{sol}})^{{{expo:.3f}}}$ (black)", fontsize=10.5)
        a.legend(fontsize=7)
    # (e) pressure ratio (the isobaric assumption)
    for k in keys:
        for P, ls in zip(prof[k], ("-", "--", ":")):
            ax[1, 2].plot(P["y"], P["p"], color=cols[k], ls=ls, lw=1.2, label=names[k] + f", {P['t'] * 1e9:.3g} ns")
    ax[1, 2].axhline(1, color="k", lw=0.7, ls=":")
    ax[1, 2].set_xscale("log"); ax[1, 2].set_xlim(3e-3, 1); ax[1, 2].set_ylim(0.9, 1.1)
    ax[1, 2].set_xlabel(r"$y = m/m_s(t)$"); ax[1, 2].set_title(r"6. assumption: $P/P_{sol} \approx 1$", fontsize=10.5)
    ax[1, 2].legend(fontsize=7)
    for a in ax.ravel():
        a.grid(alpha=0.25)
    fig.suptitle("Test 3: early front non-equilibrium → post-shock pressure deficit → entropy frozen at shock passage "
                 "→ density/temperature misalignment at late times", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "test3_entropy_link.png", dpi=140)
    plt.close(fig)
    summ = {k: [dict((kk, (float(v) if np.isfinite(v) else None)) for kk, v in x.items()) for x in ser[k]] for k in keys}
    (FIG / "test3_entropy_link_series.json").write_text(json.dumps(summ, indent=0))
    for k in keys:
        S = ser[k]
        for tt in (3e-12, 1e-11, 3e-11, 1e-10, 3e-10, 1e-9, 2e-9, 1e-8, 5e-8):
            i = int(np.argmin([abs(np.log(x["t"] / tt)) for x in S]))
            x = S[i]
            print(f"{k:9s} t={x['t'] * 1e9:8.4f} ns  Tm/Tr={x['tm_tr']:.3f}  Pi_f={x['pf_sim'] / x['pf_sol']:.3f}  "
                  f"Pi_sh={x['psh_sim'] / x['psh_sol']:.3f}  A_post={x['A_post']:.3f}  q_f/q_in={x['q_f'] / x['q_in']:.3f}  "
                  f"sol q(0.999mf)/q_in={x['qsol_f'] / x['qsol_in']:.3f} q_in/qsol_in={x['q_in'] / x['qsol_in']:.3f}  q(1.05mf)/q_in={x['q_past'] / x['q_in']:.2e}  decay(1e-3)={x['l_dec']:.3f} m_f  mh/mf_sol={x['mh'] / x['mf_sol']:.3f}")
    print("wrote", FIG / "test3_entropy_link.png")


if __name__ == "__main__":
    main()


# --------------------------------------------------------------------------------------------- the derivation
def shock_speed_ratio(d, case, t_max=5e-8):
    """D_sim/D_sol at the same Lagrangian mass, per frame: dm_sh/dt = rho0(m) D for a shock into matter at rest,
    and at fixed m rho0 is the same, so D_sim/D_sol(m) = (dm_sh/dt)_sim / (dm_s/dt)_sol at m_s = m.
    The simulated m_sh(t) is smoothed by a spline in (ln t, ln m)."""
    from scipy.interpolate import UnivariateSpline
    s = FF.solver(TEST)
    ms = lambda t: float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    a = np.log(ms(1e-8) / ms(1e-10)) / np.log(100.0)
    C = ms(1e-9) / 1e-9**a
    tt, mm = [], []
    for k in range(d["t"].size):
        t = float(d["t"][k])
        if t < 2e-12 or t > t_max:
            continue
        n = int(d["ncell"][k])
        m = d["m"][k][:n].astype(float)
        T, rho, p = (np.asarray(d[q][k][:n], float) for q in ("T_material", "rho", "p"))
        _, msh, _ = ivd.fronts_of_profile(m, T, rho, p, ivd._initial_density(m, case))
        if np.isfinite(msh):
            tt.append(t)
            mm.append(msh)
    tt, mm = np.array(tt), np.array(mm)
    order = np.argsort(tt)
    tt, mm = tt[order], mm[order]
    keep = np.concatenate(([True], np.diff(tt) > 1e-6 * tt[1:]))
    tt, mm = tt[keep], mm[keep]
    lt, lm = np.log(tt), np.log(mm)
    spl = UnivariateSpline(lt, lm, s=len(lt) * 0.004**2, k=3)
    msm = np.exp(spl(lt))
    D_sim = spl.derivative()(lt) * msm / tt            # dm/dt
    t_sol = (msm / C) ** (1 / a)                         # when the solver's shock is at that mass
    D_sol = a * msm / t_sol
    return dict(t=tt, m=msm, ratio=D_sim / D_sol, t_sol=t_sol, a=a)


def front_state(d, case, times):
    """Matter and radiation temperature on the hot side of the front (0.98 of the own heat front) and the ablation
    pressure (dense side, 1.2 of the own heat front, where the pressure has its shocked-region value), over the
    solver's at the same relative positions; and the shocked-region pressure (0.5-0.9 of the own shock, median)."""
    s = FF.solver(TEST)
    out = []
    for tt in times:
        k = int(np.argmin(np.abs(np.log(np.maximum(d["t"], 1e-30) / tt))))
        t = float(d["t"][k])
        n = int(d["ncell"][k])
        m = d["m"][k][:n].astype(float)
        mc = m - 0.5 * np.diff(m, prepend=0.0)
        T, R, rho, p = (np.asarray(d[q][k][:n], float) for q in ("T_material", "T_rad", "rho", "p"))
        mh, msh, _ = ivd.fronts_of_profile(m, T, rho, p, ivd._initial_density(m, case))
        mf = float(s.heat_solver.ablated_mass(time=t))
        ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
        r, _, _ = solver_at(np.array([0.3 * mf, 0.98 * mf, 1.2 * mf, 0.5 * ms, 0.7 * ms, 0.9 * ms]), t)
        f = lambda q, x: float(np.interp(x, mc, q))
        sh = (mc > 0.5 * msh) & (mc < 0.9 * msh)
        p_sh_sim = float(np.median(p[sh]))
        p_sh_sol = float(np.median(r["p"][3:]))
        out.append(dict(t=t, Tm=f(T, 0.98 * mh) / r["T"][1], Tr=f(R, 0.98 * mh) / r["T"][1],
                        rho_f=f(rho, 0.98 * mh) / r["rho"][1], P_hot=f(p, 0.98 * mh) / r["p"][1],
                        Pa=f(p, 1.2 * mh) / r["p"][2], Psh=p_sh_sim / p_sh_sol, mh=mh / mf, msh=msh / ms))
    return out


def derivation():
    """test3_derivation.png and test3_derivation.md: T_m deficit at the front -> ablation pressure -> shock speed D
    -> strong-shock Hugoniot adiabat -> frozen -> rho, T (P re-equilibrated) at late times, from D(t) alone."""
    case = FF.case_of(TEST)
    g, beta, mu = 1 + case.r, case.beta_Rosen, case.mu
    e_rho, e_T = -1 / g, (1 - mu) / (beta * g)
    runs = G.load()
    keys = [k for k in ("cold_2T", "relay_2T") if k in runs]     # IMC: noisy T_r and P; late IMC not converged (§ 6)
    names = {"cold_2T": r"2T $\chi=1$, cold", "cold_imc1": "IMC, cold (to 2 ns)", "relay_2T": r"2T $\chi=1$, relay"}
    cols = {"cold_2T": FF.BLUE, "cold_imc1": FF.ORANGE, "relay_2T": FF.GREEN}
    tmax = {"cold_imc1": 2.05e-9}
    times = np.geomspace(3e-12, 2e-9, 40)
    fs = {k: front_state(runs[k], case, times if not k.startswith("relay") else times[times > 1.05e-10]) for k in keys}
    Ds = {k: shock_speed_ratio(runs[k], case, tmax.get(k, 5e-8)) for k in keys}
    a = Ds[keys[0]]["a"]

    fig, ax = plt.subplots(2, 3, figsize=(18.5, 10.5))
    # (1) the front temperatures
    for k in keys:
        F_ = fs[k]
        t = np.array([x["t"] for x in F_]) * 1e9
        ax[0, 0].plot(t, [x["Tm"] for x in F_], color=cols[k], lw=1.8, label=names[k] + r": $T_m/T_{sol}$")
        ax[0, 0].plot(t, [x["Tr"] for x in F_], color=cols[k], lw=1.0, ls="--", label=names[k] + r": $T_r/T_{sol}$")
    ax[0, 0].axhline(1, color="k", lw=0.7, ls=":")
    ax[0, 0].set_xscale("log"); ax[0, 0].set_ylim(0.4, 1.4); ax[0, 0].set_xlabel("t [ns]")
    ax[0, 0].set_title(r"(1) hot side of the front ($0.98\,m_f$): matter cooler than the solver, radiation hotter",
                       fontsize=10.5)
    ax[0, 0].legend(fontsize=8)
    # (2) pressures
    for k in keys:
        F_ = fs[k]
        t = np.array([x["t"] for x in F_]) * 1e9
        ax[0, 1].plot(t, [x["Pa"] for x in F_], color=cols[k], lw=1.8, label=names[k] + r": $\Pi_a = P_a/P_{a,sol}$")
        ax[0, 1].plot(t, [x["Psh"] for x in F_], color=cols[k], lw=1.0, ls="--",
                      label=names[k] + r": $P/P_{sol}$, shocked region (0.5–0.9 $m_s$)")
        D = Ds[k]
        ax[0, 1].plot(D["t_sol"] * 1e9, D["ratio"]**2, color=cols[k], lw=2.6, alpha=0.35,
                      label=names[k] + r": $(D/D_{sol})^2$ at the same $m$, vs $t_{sol}(m)$")
    ax[0, 1].axhline(1, color="k", lw=0.7, ls=":")
    ax[0, 1].set_xscale("log"); ax[0, 1].set_xlim(2e-3, 2); ax[0, 1].set_ylim(0.6, 1.15); ax[0, 1].set_xlabel("t [ns]")
    ax[0, 1].set_title(r"(2)–(4) ablation pressure $\to$ shocked-region pressure $\to$ shock speed", fontsize=10.5)
    ax[0, 1].legend(fontsize=7.5)
    # (5) adiabat: Hugoniot prediction vs measured frozen A over m
    for k in keys:
        D = Ds[k]
        ax[0, 2].plot(D["m"] * 1e3, D["ratio"]**2, color=cols[k], lw=3, alpha=0.35,
                      label=names[k] + r": Hugoniot $(D/D_{sol})^2$")
        for tt, ls in ((2e-9, "-"), (1e-8, "--"), (5e-8, ":")):
            if runs[k]["t"][-1] < 0.97 * tt:
                continue
            P = entropy_profile(runs[k], tt, case)
            ax[0, 2].plot(P["m"] * 1e3, P["A"], color=cols[k], lw=1.1, ls=ls, label=names[k] + f": $A/A_{{sol}}$ at {tt * 1e9:g} ns")
    ax[0, 2].axhline(1, color="k", lw=0.7, ls=":")
    ax[0, 2].set_xscale("log"); ax[0, 2].set_xlim(5, 1500); ax[0, 2].set_ylim(0.7, 1.15)
    ax[0, 2].set_xlabel(r"Lagrangian mass $m$ [mg cm$^{-2}$]")
    ax[0, 2].set_title(r"(5) adiabat set by the Hugoniot when the shock passed $m$, then frozen", fontsize=10.5)
    ax[0, 2].legend(fontsize=7)
    # (6) rho, T over y at 2, 10, 50 ns: measured vs predicted from D alone
    for j, (q, lab, ex) in enumerate((("rho", r"$\rho/\rho_{sol}$", -2 / g), ("T", r"$T/T_{sol}$", 2 * e_T))):
        axx = ax[1, j]
        for k in keys:
            D = Ds[k]
            for tt, ls in ((2e-9, "-"), (1e-8, "--"), (5e-8, ":")):
                if runs[k]["t"][-1] < 0.97 * tt:
                    continue
                P = entropy_profile(runs[k], tt, case)
                pred = np.interp(np.log(P["m"]), np.log(D["m"]), D["ratio"], left=np.nan, right=np.nan) ** ex
                axx.plot(P["y"], P[q], color=cols[k], lw=1.4, ls=ls, label=names[k] + f", {tt * 1e9:g} ns")
                axx.plot(P["y"], pred, color="k", lw=0.9, ls=ls, alpha=0.7)
        axx.axhline(1, color="k", lw=0.7, ls=":")
        axx.set_xscale("log"); axx.set_xlim(3e-3, 1); axx.set_xlabel(r"$y = m/m_s(t)$")
        axx.set_title(f"(6) {lab}: measured (colour) vs $(D/D_{{sol}})^{{{ex:.2f}}}$ at the same $m$ (black)", fontsize=10.5)
        axx.legend(fontsize=7)
    for k in keys:
        for tt, ls in ((2e-9, "-"), (1e-8, "--"), (5e-8, ":")):
            if runs[k]["t"][-1] < 0.97 * tt:
                continue
            P = entropy_profile(runs[k], tt, case)
            ax[1, 2].plot(P["y"], P["p"], color=cols[k], lw=1.2, ls=ls, label=names[k] + f", {tt * 1e9:g} ns")
    ax[1, 2].axhline(1, color="k", lw=0.7, ls=":")
    ax[1, 2].set_xscale("log"); ax[1, 2].set_xlim(3e-3, 1); ax[1, 2].set_ylim(0.85, 1.15)
    ax[1, 2].set_xlabel(r"$y = m/m_s(t)$"); ax[1, 2].set_title(r"(6) the one exception: $P/P_{sol} \approx 1$", fontsize=10.5)
    ax[1, 2].legend(fontsize=7)
    for x in ax.ravel():
        x.grid(alpha=0.25)
    fig.suptitle(r"Test 3: cooler matter at the front $\to$ low ablation pressure $\to$ slow shock $\to$ low Hugoniot adiabat "
                 r"$\to$ frozen $\to$ $\rho \propto (D/D_{sol})^{-2/\gamma}$, $T \propto (D/D_{sol})^{2(1-\mu)/\beta\gamma}$, $P$ unchanged",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "test3_derivation.png", dpi=140)
    plt.close(fig)

    # table
    k = "cold_2T"
    lines = ["| t | T_m/T_sol (0.98 m_f) | T_r/T_sol | ρ/ρ_sol (0.98 m_f) | Π_a = P_a/P_a,sol | P/P_sol shocked | "
             "m_sh/m_s | D/D_sol at m_sh | (D/D_sol)² | A/A_sol created | predicted ρ, T at late times |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    S = {round(x["t"] * 1e15): x for x in series(runs[k], case)}
    Ss = sorted(S.values(), key=lambda x: x["t"])
    for tt in (3e-12, 5e-12, 1e-11, 2e-11, 3e-11, 1e-10, 3e-10, 1e-9):
        x = min(fs[k], key=lambda r: abs(np.log(r["t"] / tt)))
        D = Ds[k]
        i = int(np.argmin(np.abs(np.log(D["t"] / tt))))
        A_c = min(Ss, key=lambda r: abs(np.log(r["t"] / tt)))["A_post"]
        R2 = D["ratio"][i]**2
        lines.append(f"| {tt * 1e12:g} ps | {x['Tm']:.3f} | {x['Tr']:.3f} | {x['rho_f']:.2f} | {x['Pa']:.3f} | {x['Psh']:.3f} | "
                     f"{x['msh']:.3f} | {D['ratio'][i]:.3f} | {R2:.3f} | {A_c:.3f} | {R2 ** e_rho:.3f}, {R2 ** e_T:.3f} |")
    (FIG / "test3_derivation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    # late-time check at fixed y
    for tt in (2e-9, 1e-8, 5e-8):
        P = entropy_profile(runs[k], tt, case)
        D = Ds[k]
        for y in (0.02, 0.04, 0.1, 0.3):
            mm = y * float(np.ravel(FF.solver(TEST).shock_solver.shocked_mass(time=tt))[0])
            R = float(np.interp(np.log(mm), np.log(D["m"]), D["ratio"]))
            print(f"  {tt * 1e9:g} ns y={y}: measured A {np.interp(y, P['y'], P['A']):.3f} rho {np.interp(y, P['y'], P['rho']):.3f} "
                  f"T {np.interp(y, P['y'], P['T']):.3f} P {np.interp(y, P['y'], P['p']):.3f} | from D: A {R**2:.3f} "
                  f"rho {R**(-2 / g):.3f} T {R**(2 * e_T):.3f}")
    print("wrote", FIG / "test3_derivation.png")
