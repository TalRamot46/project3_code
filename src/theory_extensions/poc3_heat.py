"""POC-3 heat side: the O(1/Lambda) 2T correction of the subsonic heat wave.
Interior: T_r = T_m (1 + theta), theta = H/(4 chi c a kappa_P T^4) slaved to the 1T heating H = -dF/dm (validated against
the chi sweep).  The flux is driven by T_r with kappa_R(T_m):  S = S_1T + S_src,
  S_src = -(1/n) V^lambda (4+alpha) Theta^{alpha/(4+alpha)} (Theta^{4/(4+alpha)} theta)',   Theta = (P V^k)^n = T^{4+alpha}.
theta ~ Lambda^-1 ~ t^gamma_L, so f = f0 + (t/t_ref)^gamma_L f1 with every time exponent shifted by gamma_L.
Surface: Dirichlet T_r(0) = T_s -> T_m1 = -theta at the cut xi_min (theta grows toward the vacuum: cut-off dependence reported)."""
import _paths, json, sys  # noqa
import numpy as np, scipy.interpolate
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from heat_first_order import HeatODE
from poc3_lambda_map import profile_map
OUT = _paths.RESULTS / "poc3"

A_RAD, C = 7.5646e-15, 2.99792458e10


def theta_hat(h, xi, V, P, S, t, chi):
    """slaved interior gap (T_r - T_m)/T on the hat profile at time t: H/(4 chi c a kappa_P T^4)."""
    T = (P * V ** h.k) ** (1 / h.beta) * h.Tb * t ** h.tau
    rho = 1 / (V * h.A ** h.a1 * h.B ** h.b1 * t ** h.c1)
    H = -np.gradient(S, xi) * h.A ** h.aS * h.B ** h.bS * t ** h.cS * h.xsi_over_m(time=t)
    kP = rho ** h.lambdap / (h.g * T ** h.alpha)
    return H / (4 * chi * C * A_RAD * kP * T ** 4)


def run(tau, chi, t_ref, y_cut=0.02):
    h = heat_solve(au_heat_kwargs(tau=tau), 0.0); ode = HeatODE(h)
    # theta on a grid fine at both ends, as a function of xi (hat profile at t_ref)
    ys = np.unique(np.concatenate([np.geomspace(1e-4, 0.5, 300), 1 - np.geomspace(0.5, 1e-6, 400)]))
    xi = ys * h.xsi_f
    pr = h.get_self_similar_profiles(xsi_vec=xi)
    V, P, S = pr["V"], pr["P"], pr["S"]; Th = (P * V ** h.k) ** h.n; a = h.alpha
    theta = theta_hat(h, xi, V, P, S, t_ref, chi)
    pm = dict(theta=theta)
    G = Th ** (4 / (4 + a)) * theta
    dG = np.gradient(G, xi)
    S_src = -(1 / h.n) * V ** h.lambdap * (4 + a) * Th ** (a / (4 + a)) * dG
    ok = np.isfinite(S_src)
    spl = scipy.interpolate.interp1d(xi[ok], S_src[ok], bounds_error=False, fill_value=(S_src[ok][0], S_src[ok][-1]))
    ode.flux_src = lambda x: float(spl(x))
    # gamma_L from the median t/t_eq exponent
    m1 = np.median(profile_map(h, t_ref, chi=chi)["t_teq"]); m2 = np.median(profile_map(h, 2 * t_ref, chi=chi)["t_teq"])
    gL = -np.log(m2 / m1) / np.log(2)
    th_cut = float(np.interp(y_cut, ys, pm["theta"]))
    r = ode.solve_first_order(gL, xi_min=y_cut * h.xsi_f, src="flux", T_offset=-th_cut)
    sol = r["sol"]
    def P1(x):
        Y = sol.sol(x); return Y[6] + r["dxi_f"] * Y[10] + r["dPf"] * Y[14], Y[2]
    yq = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95])
    pr_rel = [P1(y * h.xsi_f)[0] / P1(y * h.xsi_f)[1] for y in yq]
    return dict(tau=tau, chi=chi, t_ref=t_ref, gamma_L=gL, y_cut=y_cut, dPf_rel=r["dPf"] / h.Pf, dmf_rel=r["dxi_f"] / h.xsi_f,
                y=yq.tolist(), p_rel=pr_rel, theta_cut=th_cut)

if __name__ == "__main__":
    res = []
    for chi in (10.0, 3.0, 1.0):
        for yc in (0.02, 0.05):
            o = run(10 / 23, chi, 0.25e-9, y_cut=yc); res.append(o)
            print(f"Garnier chi={chi:g} t=0.25ns gamma_L={o['gamma_L']:+.4f} y_cut={yc}: dPf/Pf={o['dPf_rel']:+.4f} dm_f/m_f={o['dmf_rel']:+.4f} | "
                  "dp/p(y): " + " ".join(f"{v:+.4f}" for v in o["p_rel"]), flush=True)
    json.dump(res, open(OUT / "heat_2t_first_order.json", "w"), indent=1)
