"""POC-2 figure: heat-region pressure of the 1T-limit runs against Menahem's f0 and the first-order body-force solution."""
import _paths, json  # noqa
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = _paths.RESULTS / "poc2"; FIG = R / "figures"; FIG.mkdir(parents=True, exist_ok=True)
P = json.load(open(R / "profiles_heat.json")); C = json.load(open(R / "compare_tests.json"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6})
TITLES = {"test4": "(a) Test 4, $\\omega=-1/2$", "test1": "(b) Test 1, $\\omega=0$"}
SEQ = ["#9ec5f0", "#5b9be0", "#2f6fd0", "#163e80"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
for a, test in zip(ax[:2], ("test4", "test1")):
    for k, r in enumerate(P[test]):
        col = SEQ[k + (4 - len(P[test]))]
        a.plot(r["y"], r["sim_over_f0"], "o--", color=col, ms=5, alpha=0.8, label=f"{r['t']:g} ns, vs Menahem $f_0$")
        a.plot(r["y"], r["sim_over_f1"], "s-", color=col, ms=5, label=f"{r['t']:g} ns, vs $f_0+g f_1$")
    a.axhline(1, color="#666", lw=0.8); a.set_xlabel("$m/m_f$"); a.set_ylabel("$p_{sim}/p_{solver}$ (heat region)")
    a.set_title(TITLES[test], loc="left", fontsize=9)
    a.legend(fontsize=6.5, frameon=False, ncol=2)
r4 = C["test4"]; e = np.array([r["eps"] for r in r4])
ax[2].plot(e ** 2, [r["mh_sim"] - 1 for r in r4], "o", color="#d9822b", label="heat front: sim/solver − 1")
ax[2].plot(e ** 2, [r["mf_pred"] - 1 for r in r4], "-", color="#2f6fd0", label="first-order prediction (body force)")
ee = np.linspace(0, (e ** 2).max(), 20); ax[2].plot(ee, 0.65 * ee, ":", color="#666", label="$0.65\\,\\varepsilon^2$")
ax[2].set_xlabel("$\\varepsilon^2=(m_f/m_s)^2$"); ax[2].set_title("(c) Test 4 heat-front lead is $O(\\varepsilon^2)$", loc="left", fontsize=9)
ax[2].legend(fontsize=7, frameon=False)
fig.savefig(FIG / "poc2_heat_side.png", dpi=170); print(FIG / "poc2_heat_side.png")


def shock_figure():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    styles = {"patched": ("Menahem (patched)", "#d9822b", "--", "o"), "rigid": ("rigid heat + moving front (legacy fix B)", "#999999", ":", "^"),
              "f1+jump": ("POC-2: $f_0+gf_1$ + front jump", "#2f6fd0", "-", "s"), "f1+jump+lead": ("POC-2 + $0.65\\varepsilon^2$ front lead", "#163e80", "-.", "d")}
    for a, test in zip(ax, ("test4", "test1")):
        d = json.load(open(R / f"shock_side_{test}_N3000.json")); t = np.array(d["times_ns"])
        sim = np.array([d["sim"].get(str(float(x)), np.nan) for x in t])
        for key, (lab, col, ls, mk) in styles.items():
            a.plot(t, sim / np.array(d[key]), ls=ls, marker=mk, color=col, ms=6, label=lab)
        a.axhline(1, color="#666", lw=0.8); a.set_xscale("log"); a.set_xlabel("t [ns]"); a.set_ylabel("$m_s^{sim}/m_s^{model}$")
        a.set_title(TITLES[test].replace("(a)", "(a) shock,").replace("(b)", "(b) shock,"), loc="left", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False)
    fig.savefig(FIG / "poc2_shock_side.png", dpi=170); print(FIG / "poc2_shock_side.png")


if __name__ == "__main__":
    shock_figure()
