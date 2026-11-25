"""Compare the Garnier-point rad-hydro run with the coupled (POC-1) and patched (Menahem) solutions.
Everything is exactly self-similar: m ~ t^{31/23}, p ~ t^{16/23}, u ~ t^{8/23} (Au, tau = 10/23, omega = 0)."""
import _paths, sys, json, glob  # noqa
import numpy as np
A_M, A_P, A_U = 31 / 23, 16 / 23, 8 / 23
rho0 = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
N = sys.argv[2] if len(sys.argv) > 2 else "300"   # e.g. 300, 600_S2400, 300_T1
R = _paths.RESULTS / "poc1"
js = json.load(open(R / "runs" / f"tau0.4348_rho0_{rho0:g}.json"))
C, P = js["coupled"], js["patched"]
rows = []
for f in sorted(glob.glob(str(R / "sim" / f"rho{rho0:g}_N{N}_[0-9]*ns.npz"))):
    if f.endswith(".state.npz"): continue
    d = np.load(f); t = float(d["t"]) / 1e-9
    sm, sp = t ** A_M, t ** A_P
    mc = d["m"] - 0.5 * np.diff(d["m"], prepend=0.0)
    # pressure at the solver's front mass, and the peak (post-shock plateau) pressure
    p_at = lambda mm: float(np.interp(mm, mc, d["p"]))
    row = dict(t=t, ms_sim=float(d["m_shock"]), ms_cpl=C["m_s"] * sm, ms_pat=P["m_s"] * sm,
               p_mf_sim_c=p_at(C["m_f"] * sm), p_cpl=C["p_f_heat"] * sp, p_plus=C["p_plus"] * sp,
               p_mf_sim_p=p_at(P["m_f"] * sm), p_pat=P["p_at_mf"] * sp, p_f_pat=P["p_f"] * sp,
               T0_cell=float(d["T_material"][0]), mh_sim=float(d["m_heat"]))
    # pressure profile over the shocked and heat regions, against each solution's own profile
    sc, hc, pp = js["shock_profile"], js["heat_profile"], P["profile"]
    mC = np.concatenate([hc["m"], sc["m"][::-1]]) * sm; pC = np.concatenate([hc["p"], sc["p"][::-1]]) * sp
    mP = np.array(pp["m"]) * sm; pP = np.array(pp["p"]) * sp
    ys = np.array([0.1, 0.2, 0.45, 0.6, 0.75, 0.9]); mm = ys * C["m_s"] * sm
    ps = np.interp(mm, mc, d["p"])
    row.update(prof_y=ys.tolist(), p_sim_over_cpl=(ps / np.interp(mm, mC, pC)).tolist(), p_sim_over_pat=(ps / np.interp(mm, mP, pP)).tolist(),
               mh_over_cpl=float(d["m_heat"]) / (C["m_f"] * sm))
    rows.append(row)
    print(f"t={t:.3f} ns | m_s sim/coupled={row['ms_sim']/row['ms_cpl']:.4f} sim/patched={row['ms_sim']/row['ms_pat']:.4f} "
          f"| p(m_f) sim/coupled p+={row['p_mf_sim_c']/row['p_plus']:.4f} sim/patched p(m_f)={row['p_mf_sim_p']/row['p_pat']:.4f} | heat front sim/coupled={row['mh_over_cpl']:.4f} "
          f"| p-profile rms dev coupled={np.sqrt(np.mean((np.array(row['p_sim_over_cpl'])-1)**2)):.4f} patched={np.sqrt(np.mean((np.array(row['p_sim_over_pat'])-1)**2)):.4f}")
json.dump(rows, open(R / f"compare_rho{rho0:g}_N{N}.json", "w"), indent=1)
