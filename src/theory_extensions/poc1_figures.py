"""POC-1 figures: (a) pressure & density profiles, sim vs coupled vs patched, at the Garnier point (rho0 = 2, eps = 0.32);
(b) shock mass ratio vs time for the three meshes; (c) coupled/patched ratios and the patch step vs eps."""
import _paths, json, glob  # noqa
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = _paths.RESULTS / "poc1"; FIG = R / "figures"; FIG.mkdir(parents=True, exist_ok=True)
C_SIM, C_CPL, C_PAT = "#1a1a1a", "#2f6fd0", "#d9822b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.8})
A_M, A_P = 31 / 23, 16 / 23

def profiles(ax_p, ax_r, run="rho2_N600_S2400_0.250ns.npz", rho0=2.0):
    js = json.load(open(R / "runs" / f"tau0.4348_rho0_{rho0:g}.json")); C, P = js["coupled"], js["patched"]
    d = np.load(R / "sim" / run); t = float(d["t"]) / 1e-9; sm, sp = t ** A_M, t ** A_P
    ms, pf = C["m_s"] * sm, P["p_f"] * sp
    mc = d["m"] - 0.5 * np.diff(d["m"], prepend=0.0)
    sc, hc, pp = js["shock_profile"], js["heat_profile"], P["profile"]
    mC = np.concatenate([hc["m"], sc["m"][::-1]]) * sm
    for ax, key, sim in ((ax_p, "p", d["p"] / pf), (ax_r, "rho", d["rho"] / rho0)):
        yC = np.concatenate([hc[key], sc[key][::-1]]) * (sp / pf if key == "p" else 1 / rho0)
        yP = np.array(pp[key]) * (sp / pf if key == "p" else 1 / rho0)
        ax.plot(mc / ms, sim, color=C_SIM, lw=2.6, alpha=0.35, label="rad-hydro (diffusion, $\\chi$=1000)")
        ax.plot(mC / ms, yC, color=C_CPL, label="coupled (this work)")
        ax.plot(np.array(pp["m"]) * sm / ms, yP, color=C_PAT, ls="--", label="patched (Menahem)")
        ax.axvline(C["m_f"] * sm / ms, color="#999", lw=0.8, ls=":")
        ax.set_xlim(0, 1.08); ax.set_xlabel("$m/m_s$")
    ax_p.set_ylabel("$p/p_f$"); ax_r.set_ylabel("$\\rho/\\rho_0$"); ax_r.set_yscale("log")
    ax_p.set_title(f"(a) Au, $T_s\\propto t^{{10/23}}$, $\\rho_0$={rho0:g} g/cc ($\\varepsilon$={C['m_f']/C['m_s']:.2f}), t={t:.2f} ns", fontsize=9, loc="left")
    ax_p.legend(fontsize=8, frameon=False)

def series(ax):
    for tag, lab, mk in (("300", "N$_{surf}$=300, mesh for 0.25 ns", "o"), ("600_S2400", "2× cells", "s"), ("300_T1", "mesh for 1 ns", "^")):
        rows = json.load(open(R / f"compare_rho2_N{tag}.json"))
        t = [r["t"] for r in rows]
        ax.plot(t, [r["ms_sim"] / r["ms_cpl"] for r in rows], marker=mk, ms=6, color=C_CPL, lw=1, label=f"sim/coupled, {lab}")
        ax.plot(t, [r["ms_sim"] / r["ms_pat"] for r in rows], marker=mk, ms=6, color=C_PAT, lw=1, ls="--", label=f"sim/patched, {lab}")
    ax.axhline(1, color="#666", lw=0.8); ax.set_xlabel("t [ns]"); ax.set_ylabel("$m_s^{sim}/m_s^{solver}$")
    ax.set_title("(b) shock mass vs time", fontsize=9, loc="left"); ax.legend(fontsize=6.5, frameon=False, ncol=1)

def eps_scan(ax):
    for tau_tag, lab, cu, cp in (("tau0.4348_", "Garnier point $\\tau$=10/23, $\\omega$=0", 8 / 23, 16 / 23), ("", "$\\tau$=0, $\\omega$=100/199", 7 / 192, -43 / 96)):
        rows = []
        for f in glob.glob(str(R / "runs" / f"{tau_tag}rho0_*.json")):
            if tau_tag == "" and "tau" in f.split("/")[-1]: continue
            js = json.load(open(f)); C, P = js["coupled"], js["patched"]
            rows.append((C["m_f"] / C["m_s"], C["m_s"] / P["m_s"], C["p_f_heat"] / P["p_f"], P["p_at_mf"] / P["p_f"]))
        rows = np.array(sorted(rows)); e = rows[:, 0]
        col = C_CPL if tau_tag else "#7a5cc9"
        ax.plot(e, rows[:, 1] - 1, "o-", color=col, label=f"$m_s$ coupled/patched − 1, {lab}")
        ax.plot(e, rows[:, 3] - 1, "s--", color=col, alpha=0.6, label=f"patch step $\\Pi$−1 (solver)")
        ee = np.linspace(0, e.max(), 50); ax.plot(ee, -cu / (1 + cp) * ee, ":", color=col, lw=1.2, label="$-c_u\\varepsilon/(1+c_p)$")
    ax.axhline(0, color="#666", lw=0.8); ax.set_xlabel("$\\varepsilon=m_f/m_s$"); ax.set_title("(c) critical-line scan", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")

if __name__ == "__main__":
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    profiles(ax[0, 0], ax[0, 1]); series(ax[1, 0]); eps_scan(ax[1, 1])
    ax[0, 1].set_title("density", fontsize=9, loc="left")
    fig.savefig(FIG / "poc1_garnier_point.png", dpi=170); print(FIG / "poc1_garnier_point.png")
