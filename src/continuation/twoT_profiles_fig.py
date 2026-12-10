"""Profiles: exact 2T self-similar solution vs rad-hydro at 2 ns (and the 1T S-M solution)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twoT_compare as TC
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9, "legend.fontsize": 7, "xtick.direction": "in",
                     "ytick.direction": "in", "legend.frameon": False, "savefig.bbox": "tight", "lines.linewidth": 1.1})
OUT = Path(sys.argv[1]); Ls = [int(x) for x in sys.argv[2:]] or [100, 1000, 10000]
R = TC.R; t = 2e-9
M, vs, ps, Ts = TC.scales(t)
# 1T reference (S-M heat profile) from the L = inf limit: Menahem's f0
from heat_first_order import HeatODE
import scipy.integrate as si
ode = HeatODE(TC.h); xs, y0 = ode.front_state(TC.h.xsi_f, TC.h.Pf)
s0 = si.solve_ivp(ode.d0, (xs, 1e-6 * TC.h.xsi_f), y0, method="LSODA", rtol=1e-10, atol=1e-14, dense_output=True)
xi1 = np.geomspace(1e-5, 0.999999, 600) * TC.h.xsi_f; Y1 = s0.sol(xi1)
T1 = (Y1[2] * Y1[0] ** TC.h.k) ** (1 / TC.h.beta)
fig, axs = plt.subplots(len(Ls), 3, figsize=(7.0, 2.0 * len(Ls)), sharex=True, squeeze=False)
for row, L in zip(axs, Ls):
    mo = TC.model(L, t); d = np.load(R / "sim" / f"L{L}_h2_2.000ns.npz") if (R / "sim" / f"L{L}_h2_2.000ns.npz").exists() else np.load(R / "sim" / f"L{L}_2.000ns.npz")
    m = d["m"]; mc = m - 0.5 * np.diff(m, prepend=0.0); mf = mo["m_f"]
    a, b, c = row
    a.semilogx(mc / mf, d["T_material"] / Ts, color="0.6", lw=2.2, label="rad-hydro $T_m$")
    a.semilogx(mc / mf, d["T_rad"] / Ts, color="0.6", lw=2.2, ls=":", label="rad-hydro $T_r$")
    a.semilogx(mo["m"] / mf, mo["Tm"] / Ts, "C0", label="exact 2T, $T_m$")
    a.semilogx(mo["m"] / mf, mo["Tr"] / Ts, "C3--", label="exact 2T, $T_r$")
    a.semilogx(xi1 / TC.h.xsi_f * TC.h.xsi_f * M / mf, T1, "k:", lw=0.8, label="1T (S--M)")
    a.set_ylabel(r"$T/T_s$"); a.set_ylim(0, 1.08); a.text(0.03, 0.08, rf"$L=10^{{{int(np.log10(L))}}}$", transform=a.transAxes)
    b.loglog(mc / mf, d["rho"], color="0.6", lw=2.2); b.loglog(mo["m"] / mf, mo["rho"], "C0")
    b.loglog(xi1 * M / mf, 1 / (Y1[0] * vs), "k:", lw=0.8); b.set_ylabel(r"$\rho$ [g/cm$^3$]"); b.set_ylim(1e-4, 300)
    c.semilogx(mc / mf, d["p"] / 1e12, color="0.6", lw=2.2); c.semilogx(mo["m"] / mf, mo["p"] / 1e12, "C0")
    c.semilogx(xi1 * M / mf, Y1[2] * ps / 1e12, "k:", lw=0.8); c.set_ylabel(r"$p$ [Mbar]")
    for ax in row: ax.set_xlim(1e-4, 1.3)
axs[0, 0].legend(loc="upper right", fontsize=6.3)
for ax in axs[-1]: ax.set_xlabel(r"$m/m_f$")
fig.tight_layout(h_pad=0.3, w_pad=0.6); fig.savefig(OUT / "fig_exact2T_profiles.pdf"); plt.close(fig)
print("ok")
