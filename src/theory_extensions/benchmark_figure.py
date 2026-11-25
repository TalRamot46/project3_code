"""Benchmark figure: sim/model shock position for S-M and the extended model, all cases and couplings."""
import _paths, json  # noqa
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = json.load(open(_paths.RESULTS / "benchmark.json"))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True, sharey=True)
names = {"garnier": "Garnier point ($\\tau$=10/23, $\\omega$=0, $\\rho_0$=2), t = 0.25 ns", "test1": "Test 1 ($\\tau$=0, $\\omega$=0), t = 2 ns", "test4": "Test 4 ($\\tau$=0, $\\omega$=$-$1/2), t = 2 ns"}
for a, case in zip(ax, ("garnier", "test1", "test4")):
    rs = sorted([r for r in rows if r["case"] == case], key=lambda r: -r["chi"])
    lab = [("1T" if r["chi"] >= 1000 else f"$\\chi$={r['chi']:g}") for r in rs]
    x = np.arange(len(rs))
    a.bar(x - 0.18, [r["SM"][-1] - 1 for r in rs], 0.34, color="#d9822b", label="Shussman–Menahem")
    a.bar(x + 0.18, [r["extended"][-1] - 1 for r in rs], 0.34, color="#2f6fd0", label="extended (POC-1/2 + 2T boundary tables)")
    a.axhline(0, color="#444", lw=0.8); a.set_xticks(x); a.set_xticklabels(lab); a.set_title(names[case], fontsize=9, loc="left")
    a.grid(True, axis="y", color="#e6e6e6"); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
ax[0].set_ylabel("shock $m_s$: sim/model $-$ 1"); ax[0].legend(fontsize=8, frameon=False, loc="lower left")
fig.savefig(_paths.RESULTS / "benchmark.png", dpi=170); print(_paths.RESULTS / "benchmark.png")
