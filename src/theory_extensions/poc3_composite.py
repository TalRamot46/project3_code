"""POC-3 matching: the outer O(1/Lambda) heat-side correction with a uniformly valid (composite) 2T gap.
The radiation-matter gap u = E - a T_m^4 enters the flux as an extra term  delta F = -(c / 3 kappa_R) du/dm.
Outer (interior) gap: u_out = 4 a T^4 theta, theta = H/(4 chi c a kappa_P T^4) (slaved; singular at the front).
Inner (front) gap:    u_in(h) from the precursor curve dE/dh = B h/(E - aT^4) (finite at the front).
Composite: u_c = u_in where the inner layer applies (y > y_m), u_out inside; y_m where the two agree.
Then the POC-2 linear machinery (flux source, gamma_L shift, Dirichlet T_r at the surface cut).
Garnier point, t = 0.25 ns, chi = 10 and 3; compared with the chi sweep (p/p_1T profile, heat front)."""
import _paths, json, sys  # noqa
import numpy as np, scipy.interpolate
import heat_first_order as hfo
from au_kwargs import au_heat_kwargs
from coupled_critical import heat_solve
from heat_first_order import HeatODE
from poc3_heat import theta_hat
from poc3_inner_precursor import precursor_curve, A, r
TAU = 10 / 23; t = 0.25e-9
h = heat_solve(au_heat_kwargs(tau=TAU), 0.0)
js = json.load(open(_paths.RESULTS / "poc1" / "runs" / "tau0.4348_rho0_2.json")); Cc = js["coupled"]
j = (31 / 23) * Cc["m_f"] * 0.25 ** (31 / 23) / t; Pf_dim = h.Pf * h.p_scale(t)
Ts = h.Tb * t ** h.tau

def solve(chi, eps_front, y_cut=0.02, verbose=False):
    ys = np.unique(np.concatenate([np.geomspace(1e-3, 0.5, 300), 1 - np.geomspace(0.5, 1e-7, 600)]))
    xi = ys * h.xsi_f
    pr = h.get_self_similar_profiles(xsi_vec=xi); V, P, S = pr["V"], pr["P"], pr["S"]
    Vd = V * h.A ** h.a1 * h.B ** h.b1 * t ** h.c1; Pd = P * h.p_scale(t)
    T = (P * V ** h.k) ** (1 / h.beta) * Ts
    th = theta_hat(h, xi, V, P, S, t, chi); u_out = 4 * A * T ** 4 * th
    hd = (1 + 1 / r) * Pd * Vd
    cur = precursor_curve(j, Pf_dim, chi, h_max=hd.max() * 1.01)
    u_in = np.interp(hd, cur["h"], cur["E"] - A * cur["T_m"] ** 4)
    # matching point: closest agreement in the overlap 0.5 < y < 0.995
    ov = (ys > 0.5) & (ys < 0.995) & np.isfinite(u_out) & (u_out > 0)
    k = np.flatnonzero(ov)[np.argmin(np.abs(np.log(u_in[ov] / u_out[ov])))]; y_m = ys[k]
    u_c = np.where(ys > y_m, u_in, u_out)
    G = u_c / (4 * A * Ts ** 4)                                   # = T_hat^4 theta, hat units
    a = h.alpha; Th = (P * V ** h.k) ** h.n
    dG = np.gradient(G, xi)
    S_src = -(1 / h.n) * V ** h.lambdap * (4 + a) * Th ** (a / (4 + a)) * dG
    ok = np.isfinite(S_src)
    spl = scipy.interpolate.interp1d(xi[ok], S_src[ok], bounds_error=False, fill_value=(S_src[ok][0], 0.0))
    ode = HeatODE(h); ode.flux_src = lambda x: float(spl(x))
    hfo.EPS_FRONT = eps_front
    gL = -32 / 23
    th_cut = float(np.interp(y_cut, ys, th))
    rr = ode.solve_first_order(gL, xi_min=y_cut * h.xsi_f, src="flux", T_offset=-th_cut)
    sol = rr["sol"]; yq = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95])
    def prel(y):
        Y = sol.sol(y * h.xsi_f); return (Y[6] + rr["dxi_f"] * Y[10] + rr["dPf"] * Y[14]) / Y[2]
    return dict(y_m=float(y_m), ratio_at_match=float(u_in[k] / u_out[k]), dPf=rr["dPf"] / h.Pf, dmf=rr["dxi_f"] / h.xsi_f,
                p_rel=[float(prel(y)) for y in yq])

if __name__ == "__main__":
    sweep = json.load(open(_paths.RESULTS / "poc3" / "chi_sweep_garnier.json"))
    out = {}
    for chi in (10.0, 3.0):
        for eps in (1e-6, 1e-4, 1e-3):
            o = solve(chi, eps); out[f"{chi:g}_{eps:g}"] = o
            print(f"chi={chi:g} EPS_FRONT={eps:g}: match y={o['y_m']:.3f} (u_in/u_out={o['ratio_at_match']:.2f}) dPf/Pf={o['dPf']:+.4f} dm_f/m_f={o['dmf']:+.4f} "
                  "dp/p(y=.1,.2,.3,.5,.7,.85,.95): " + " ".join(f"{v:+.4f}" for v in o["p_rel"]), flush=True)
        sw = sweep[str(int(chi))] if str(int(chi)) in sweep else None
        if sw: print("   sim p/p_1T - 1: " + " ".join(f"{v-1:+.4f}" for v in sw["p_ratio"]) + f"  heat front {sw['mh_ratio']-1:+.4f}")
    json.dump(out, open(_paths.RESULTS / "poc3" / "composite_matching.json", "w"), indent=1)
