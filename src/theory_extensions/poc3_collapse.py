"""POC-3: does the 2T drive collapse on a universal Phi(Lambda) at the Garnier point?
Phi(y, t) = p_chi / p_1T at m = y m_f(t), with Lambda = chi * L1 * (t/ns)^{32/23}, L1 = median t/t_eq of the 1T profile
at 1 ns, chi = 1 (= 112).  Series from sim_garnier.py (per frame)."""
import _paths, glob, json  # noqa
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = _paths.RESULTS / "poc1" / "sim"; OUT = _paths.RESULTS / "poc3"; (OUT / "figures").mkdir(parents=True, exist_ok=True)
L1, EX = 112.0, 32 / 23

def load(tag):
    fs = sorted(glob.glob(str(S / f"rho2_N300{tag}_0.*ns_series.npz")))
    d = [np.load(f) for f in fs]
    return dict(t=np.concatenate([x["t"] for x in d]), p=np.concatenate([x["p"] for x in d]), mh=np.concatenate([x["m_heat"] for x in d]),
                ms=np.concatenate([x["m_shock"] for x in d]), Tm=np.concatenate([x["T_m"] for x in d]), Tr=np.concatenate([x["T_r"] for x in d]), ys=d[0]["ys"])

ref = load("")
res = {}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4), constrained_layout=True)
cols = {"0.3": "#7a1f1f", "1": "#d9822b", "3": "#e6b84f", "10": "#2f6fd0", "100": "#163e80"}
for chi in ("0.3", "1", "3", "10", "100"):
    d = load(f"_chi{chi}")
    t = d["t"]; ok = t > 2e-12
    pref = np.array([np.interp(t, ref["t"], ref["p"][:, k]) for k in range(ref["ys"].size)]).T
    msref = np.interp(t, ref["t"], ref["ms"]); mhref = np.interp(t, ref["t"], ref["mh"])
    Lam = float(chi) * L1 * (t / 1e-9) ** EX
    phi = d["p"] / pref
    res[chi] = dict(Lambda=Lam[ok].tolist()[::5], phi_y05=phi[ok, 1].tolist()[::5], phi_y085=phi[ok, 3].tolist()[::5],
                    ms_ratio=(d["ms"] / msref)[ok].tolist()[::5], mh_ratio=(d["mh"] / mhref)[ok].tolist()[::5], t=t[ok].tolist()[::5])
    ax[0].plot(Lam[ok], phi[ok, 1], ".", ms=2, color=cols[chi], label=f"$\\chi$={chi}")
    ax[1].plot(Lam[ok], phi[ok, 3], ".", ms=2, color=cols[chi])
    ax[2].plot(Lam[ok], (d["ms"] / msref)[ok], ".", ms=2, color=cols[chi])
for a, tt in zip(ax, ("(a) $p/p_{1T}$ at $m=0.5\\,m_f$", "(b) $p/p_{1T}$ at $m=0.85\\,m_f$", "(c) shock $m_s/m_{s,1T}$")):
    a.set_xscale("log"); a.set_xlabel("$\\Lambda=\\chi\\,(t/t_{eq})_{1T,\\chi=1}$"); a.set_title(tt, loc="left", fontsize=9); a.axhline(1, color="#666", lw=0.8)
    a.grid(True, color="#e6e6e6"); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
ax[0].legend(fontsize=8, frameon=False, markerscale=4)
for a in ax[:2]: a.set_ylim(0.7, 1.15)
ax[2].set_ylim(0.5, 1.05)
fig.savefig(OUT / "figures" / "poc3_collapse.png", dpi=170)
json.dump(res, open(OUT / "collapse_garnier.json", "w"))
for chi in res:
    L = np.array(res[chi]["Lambda"]); 
    for Lq in (3, 10, 30, 100, 300):
        if L.min() <= Lq <= L.max():
            i = np.argmin(abs(np.log(L / Lq)))
            print(f"chi={chi:>4s} Lambda~{Lq:4d}: phi(0.5)={res[chi]['phi_y05'][i]:.4f} phi(0.85)={res[chi]['phi_y085'][i]:.4f} ms_ratio={res[chi]['ms_ratio'][i]:.4f}")
