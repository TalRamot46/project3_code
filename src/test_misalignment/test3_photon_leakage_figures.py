"""Figures of the study test3_photon_leakage (md/misalignment/08_photon_leakage.md).

    uv run python -m test_misalignment.test3_photon_leakage_figures              # everything below
    uv run python -m test_misalignment.test3_photon_leakage_figures --only y_profiles y_ratios y_flux ablation slider entropy zoom profiles

Reads results/misalignment/test3_photon_leakage/runs/long_{cold,relay}_{2T,imc1}.npz (partial runs are drawn as far
as they go) and writes to .../figures/:
  test3_y_profiles.{png,pdf}   profiles over y = m/m_s(t), 0.2-50 ns, linear and log y      (this module)
  test3_y_ratios.png           run / solver at the same (t, y)                               (this module)
  test3_y_flux.png             |F|, |H| and T_r/T_m over y, per source                       (this module)
  test3_ablation_flux.{png,md} F over m/m_f(t): value at the front, decay past it            (this module)
  slider/{index.html, slider_data.json}  the Test 3 page to 50 ns (claude.ai artifact)       (this module)
  test3_entropy_link.png, _series.json   front non-equilibrium -> created entropy -> frozen  (test3_photon_leakage_entropy)
  test3_derivation.{png,md}    T_m -> P_a -> D_s -> Hugoniot adiabat -> frozen -> rho, T (P = 1)  (test3_photon_leakage_entropy)
  test3_shocked_zoom_{profiles,flux}[_2ns].{png,pdf}, test3_profiles_50ns.{png,pdf}          (test3_photon_leakage_zoom)
m_s(t) and m_f(t) are always the solver's.
"""
from __future__ import annotations

import json
import logging

import numpy as np

logging.disable(logging.INFO)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from test_misalignment import final_figures as FF
from test_misalignment import test3_photon_leakage as L

TEST = "test3"
K = 1.16045e6
FIG = L.STUDY / "figures"
TIMES = (0.2e-9, 0.5e-9, 1e-9, 2e-9, 5e-9, 1e-8, 2e-8, 5e-8)
Y = np.unique(np.concatenate((np.geomspace(1e-4, 0.02, 300), np.linspace(0.0, 1.0, 801)[1:])))
QTY = (("rho", r"$\rho$ [g cm$^{-3}$]", True), ("p", r"$P$ [Mbar]", True), ("u", r"$u$ [km s$^{-1}$]", False),
       ("T", r"$T$ [HeV] (thin: radiation)", True))
SOURCES = (("solver", "semi-analytic solution", "-", 2.0), ("cold_2T", r"2T diffusion, $\chi = 1$, cold start", "--", 1.3),
           ("cold_imc1", "IMC (seed 1), cold start", ":", 1.8), ("relay_2T", r"2T, $\chi = 1$, relay start", "-.", 1.0),
           ("relay_imc1", "IMC, relay start", (0, (1, 1, 4, 1)), 1.0))


def solver_y(t):
    s = FF.solver(TEST)
    ms = float(np.ravel(s.shock_solver.shocked_mass(time=t))[0])
    mf = float(s.heat_solver.ablated_mass(time=t))
    res, _, _ = FF.solver_on_grid(TEST, t, Y * ms)
    return res, mf, ms


def run_y(d, t, ms):
    """The run's frame nearest t (None if > 2% away) on y = m / m_s, cell-centred mass."""
    k = int(np.argmin(np.abs(np.log(d["t"] / t))))
    if abs(np.log(d["t"][k] / t)) > 0.02:
        return None
    n = int(d["ncell"][k])
    m = d["m"][k][:n]
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    out = {}
    for key, src in (("rho", "rho"), ("p", "p"), ("u", "u"), ("T", "T_material"), ("Trad", "T_rad")):
        out[key] = np.interp(Y * ms, mc, np.asarray(d[src][k][:n], float), left=np.nan, right=np.nan)
    return out


def load():
    runs = {}
    for key in [x[0] for x in SOURCES[1:]]:
        p = L.OUT / f"long_{key}.npz"
        if p.exists():
            runs[key] = dict(np.load(p))
    return runs


def conv(key, v):
    return {"rho": v, "p": v * 1e-12, "u": v * 1e-5, "T": v / K, "Trad": v / K}[key]


def fig_profiles(runs):
    cmap = plt.get_cmap("viridis")
    cols = {t: cmap(i / (len(TIMES) - 1) * 0.92) for i, t in enumerate(TIMES)}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.2), squeeze=False)
    for row, xscale in enumerate(("linear", "log")):
        for j, (key, label, logq) in enumerate(QTY):
            ax = axes[row, j]
            for t in TIMES:
                sol, mf, ms = solver_y(t)
                ax.plot(Y, conv(key, sol[key]), color=cols[t], ls="-", lw=1.8)
                for src, _, ls, lw in SOURCES[1:]:
                    if src not in runs:
                        continue
                    r = run_y(runs[src], t, ms)
                    if r is None:
                        continue
                    ax.plot(Y, conv(key, r[key]), color=cols[t], ls=ls, lw=lw * 0.8)
                    if key == "T":
                        ax.plot(Y, conv("Trad", r["Trad"]), color=cols[t], ls=ls, lw=0.6, alpha=0.6)
            if key != "u":
                ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=0.1)
            if xscale == "log":
                ax.set_xscale("log")
                ax.set_xlim(1e-4, 1)
            else:
                ax.set_xlim(0, 1)
            ax.set_xlabel(r"$y = m / m_s(t)$")
            ax.set_title(label, fontsize=10.5)
            ax.grid(alpha=0.25)
    handles = [Line2D([], [], color=cols[t], lw=2.5, label=f"{t * 1e9:g} ns") for t in TIMES]
    handles += [Line2D([], [], color="k", ls=ls, lw=lw, label=name) for _, name, ls, lw in SOURCES]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=9.5, frameon=False)
    fig.suptitle(r"Test 3 (Au, $\omega = +1/2$): profiles over $y = m/m_s$ up to 50 ns "
                 r"(top: linear $y$, bottom: log $y$ to show the ablated layer)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"test3_y_profiles.{ext}", dpi=150)
    plt.close(fig)


def fig_ratios(runs):
    """Run / solver at the same (t, y): the misalignment and whether it decays with time."""
    cmap = plt.get_cmap("viridis")
    cols = {t: cmap(i / (len(TIMES) - 1) * 0.92) for i, t in enumerate(TIMES)}
    g = FF.gamma(TEST)
    qty = (("rho", r"$\rho/\rho_{sol}$"), ("p", r"$P/P_{sol}$"), ("T", r"$T/T_{sol}$"),
           ("A", r"entropy $P\rho^{-\gamma}$ / solver's"))
    srcs = [s for s in SOURCES[1:] if s[0] in runs]
    fig, axes = plt.subplots(max(1, len(srcs)), 4, figsize=(18, 3.9 * max(1, len(srcs))), squeeze=False)
    for i, (src, name, _, _) in enumerate(srcs):
        for j, (key, label) in enumerate(qty):
            ax = axes[i, j]
            for t in TIMES:
                sol, mf, ms = solver_y(t)
                r = run_y(runs[src], t, ms)
                if r is None:
                    continue
                if key == "A":
                    a = (r["p"] / r["rho"]**g) / (sol["p"] / sol["rho"]**g)
                    a[Y * ms < 1.5 * mf] = np.nan
                else:
                    a = r[key] / sol[key]
                ax.plot(Y, a, color=cols[t], lw=1.3)
            ax.axhline(1, color="k", lw=0.8, ls=":")
            ax.set_xlim(0, 1)
            ax.set_ylim(0.5, 1.5)
            ax.set_xlabel(r"$y = m / m_s(t)$")
            ax.set_title(f"{name}: {label}", fontsize=10.5)
            ax.grid(alpha=0.25)
    handles = [Line2D([], [], color=cols[t], lw=2.5, label=f"{t * 1e9:g} ns") for t in TIMES]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9.5, frameon=False)
    fig.suptitle("Test 3: simulation over the semi-analytic solution at the same t and y", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(FIG / "test3_y_ratios.png", dpi=150)
    plt.close(fig)


A_RAD, C_LIGHT = 7.5657e-15, 2.99792458e10


def flux_H(prof, ms, t, case):
    """q [TW/cm^2] = -(c a g T^alpha / 3 rho^lambda) dT_r^4/dm on Y-midpoints, and H = t (-dq/dm) / e on Y."""
    m = Y * ms
    T, R, rho = prof["T"], prof.get("Trad", prof["T"]), prof["rho"]
    lT = 0.5 * (np.log(T[1:]) + np.log(T[:-1]))
    lr = 0.5 * (np.log(rho[1:]) + np.log(rho[:-1]))
    coef = C_LIGHT * A_RAD * case.g_Kelvin * np.exp(case.alpha * lT - case.lambda_ * lr) / 3.0
    qm = -coef * np.diff(R**4) / np.diff(m)
    qs = np.convolve(qm, np.ones(5) / 5, mode="same")
    mm = 0.5 * (m[1:] + m[:-1])
    H = np.full(Y.size, np.nan)
    e = prof["p"] / (case.r * prof["rho"])
    H[1:-1] = -t * np.diff(qs) / np.diff(mm) / e[1:-1]
    q = np.full(Y.size, np.nan)
    q[1:-1] = 0.5 * (qm[1:] + qm[:-1]) * 1e-19
    return q, H


def fig_flux(runs):
    """Radiative heat flux and the conduction heating ratio H over y, per source (rows) and time (colour)."""
    cmap = plt.get_cmap("viridis")
    cols = {t: cmap(i / (len(TIMES) - 1) * 0.92) for i, t in enumerate(TIMES)}
    case = FF.case_of(TEST)
    srcs = [SOURCES[0]] + [s for s in SOURCES[1:] if s[0] in runs and "imc" not in s[0]]   # IMC: T_r tally, no Rosseland flux
    fig, axes = plt.subplots(len(srcs), 3, figsize=(17, 3.6 * len(srcs)), squeeze=False)
    for i, (src, name, _, _) in enumerate(srcs):
        for t in TIMES:
            sol, mf, ms = solver_y(t)
            prof = sol if src == "solver" else run_y(runs[src], t, ms)
            if prof is None:
                continue
            q, H = flux_H(prof, ms, t, case)
            axes[i, 0].plot(Y, np.abs(q), color=cols[t], lw=1.2)
            axes[i, 1].plot(Y, np.abs(H), color=cols[t], lw=1.2)
            if src != "solver":
                axes[i, 2].plot(Y, prof["Trad"] / prof["T"], color=cols[t], lw=1.2)
        for j, lab in enumerate((r"$|q|$ [TW cm$^{-2}$]", r"$|H| = |t\,\partial_m q| / e$", r"$T_r / T_m$")):
            ax = axes[i, j]
            ax.set_xscale("log"); ax.set_xlim(1e-4, 1)
            ax.set_yscale("log")
            ax.set_title(f"{name}: {lab}", fontsize=10.5)
            ax.set_xlabel(r"$y = m / m_s(t)$")
            ax.grid(alpha=0.25)
        axes[i, 1].axhline(0.1, color="r", lw=0.8, ls=":")
        axes[i, 0].set_ylim(1e-21, 1e3)
        axes[i, 1].set_ylim(1e-15, 1e4)
    handles = [Line2D([], [], color=cols[t], lw=2.5, label=f"{t * 1e9:g} ns") for t in TIMES]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9.5, frameon=False)
    fig.suptitle("Test 3: radiative heat flux (Rosseland diffusion from each profile), conduction heating over the age, "
                 r"and $T_r/T_m$ (red dotted: $H = 0.1$)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(FIG / "test3_y_flux.png", dpi=150)
    plt.close(fig)


def fig_ablation(runs):
    """The ablated layer over m/m_f(t) (solver's heat front): flux, its value at the front and its decay past it."""
    cmap = plt.get_cmap("viridis")
    cols = {t: cmap(i / (len(TIMES) - 1) * 0.92) for i, t in enumerate(TIMES)}
    case = FF.case_of(TEST)
    srcs = [SOURCES[0]] + [s for s in SOURCES[1:] if s[0] in runs and "imc" not in s[0]]   # IMC: T_r tally, no Rosseland flux
    X = np.linspace(0.005, 1.4, 1400)
    fig, axes = plt.subplots(len(srcs), 4, figsize=(20, 3.5 * len(srcs)), squeeze=False)
    rows = []
    for i, (src, name, _, _) in enumerate(srcs):
        for t in TIMES:
            sol, mf, ms = solver_y(t)
            m = X * mf
            if src == "solver":
                res, _, _ = FF.solver_on_grid(TEST, t, m)
                prof = dict(res)
            else:
                d = runs[src]
                k = int(np.argmin(np.abs(np.log(d["t"] / t))))
                if abs(np.log(d["t"][k] / t)) > 0.02:
                    continue
                n = int(d["ncell"][k]); mm = d["m"][k][:n]; mc = mm - 0.5 * np.diff(mm, prepend=0.0)
                prof = {q: np.interp(m, mc, np.asarray(d[s_][k][:n], float)) for q, s_ in
                        (("rho", "rho"), ("p", "p"), ("T", "T_material"), ("Trad", "T_rad"))}
            Tr = prof.get("Trad", prof["T"])
            lT = 0.5 * (np.log(prof["T"][1:]) + np.log(prof["T"][:-1]))
            lr = 0.5 * (np.log(prof["rho"][1:]) + np.log(prof["rho"][:-1]))
            q = -C_LIGHT * A_RAD * case.g_Kelvin * np.exp(case.alpha * lT - case.lambda_ * lr) / 3.0 * np.diff(Tr**4) / np.diff(m) * 1e-19
            xm = 0.5 * (X[1:] + X[:-1])
            q_in = np.interp(0.3, xm, q)
            q_f = np.interp(0.999, xm, q)
            past = (xm > 1.0) & (np.abs(q) < 1e-3 * abs(q_f))
            ld = float(xm[past][0] - 1.0) if past.any() else np.nan
            rows.append((name, t, q_in, q_f, ld))
            axes[i, 0].plot(xm, q, color=cols[t], lw=1.2)
            axes[i, 1].plot(xm, np.abs(q), color=cols[t], lw=1.2)
            axes[i, 2].plot(xm, q / q_in, color=cols[t], lw=1.2)
            axes[i, 3].plot(X, Tr / prof["T"], color=cols[t], lw=1.2)
        for j, lab in enumerate((r"$q$ [TW cm$^{-2}$]", r"$|q|$ [TW cm$^{-2}$] (log)", r"$q / q(0.3\,m_f)$", r"$T_r/T_m$")):
            ax = axes[i, j]
            ax.axvline(1, color="k", lw=0.8, ls="--")
            ax.set_xlim(0, 1.4)
            ax.set_title(f"{name}: {lab}", fontsize=10)
            ax.set_xlabel(r"$m / m_f(t)$ (solver's heat front)")
            ax.grid(alpha=0.25)
        axes[i, 1].set_yscale("log"); axes[i, 1].set_ylim(1e-12, 30)
        axes[i, 2].set_ylim(-0.05, 1.3)
        axes[i, 3].set_ylim(0.5, 3)
    handles = [Line2D([], [], color=cols[t], lw=2.5, label=f"{t * 1e9:g} ns") for t in TIMES]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9.5, frameon=False)
    fig.suptitle("Test 3, ablated layer: Rosseland flux over m/m_f(t); its value at the front and how fast it vanishes past it",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(FIG / "test3_ablation_flux.png", dpi=140)
    plt.close(fig)
    lines = ["| source | t [ns] | q(0.3 m_f) [TW/cm²] | q(m_f) [TW/cm²] | q(m_f)/q(0.3 m_f) | 1e-3 decay length past m_f [m_f] |",
             "|---|---|---|---|---|---|"]
    for name, t, qi, qf, ld in rows:
        lines.append(f"| {name} | {t * 1e9:g} | {qi:.3g} | {qf:.3g} | {qf / qi:.3f} | {ld:.3f} |")
    (FIG / "test3_ablation_flux.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def frame_on_grid(d, t, grid):
    """The run's frame nearest t on the mass grid [g/cm^2] (None if > 3% away), plus its fronts."""
    from rad_hydro_sim.verification import imc_vs_diffusion as ivd
    k = int(np.argmin(np.abs(np.log(np.maximum(d["t"], 1e-30) / t))))
    if abs(np.log(max(d["t"][k], 1e-30) / t)) > 0.03:
        return None, None
    n = int(d["ncell"][k])
    m = d["m"][k][:n]
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    f = {}
    for key, src in (("rho", "rho"), ("p", "p"), ("u", "u"), ("T", "T_material"), ("Trad", "T_rad")):
        f[key] = np.interp(grid, mc, np.asarray(d[src][k][:n], float), left=np.nan, right=np.nan)
    case = FF.case_of(TEST)
    T, rho, p = (np.asarray(d[q][k][:n], float) for q in ("T_material", "rho", "p"))
    mh, msh, _ = ivd.fronts_of_profile(m, T, rho, p, ivd._initial_density(m, case))
    return f, (mh, msh)


def slider(runs, t_end=5e-8):
    """slider_data.json for the Test 3 page, to t_end: starts cold (2T, IMC) and relay (2T, IMC), the solver on both."""
    import base64
    g = FF.gamma(TEST)
    grid = FF.grid_of(TEST, t_end)
    starts = {"cold": np.geomspace(1e-11, t_end, 130), "relay": np.geomspace(1.003e-10, t_end, 110)}
    sets = {"cold": [("2T", "2T diffusion, χ = 1", FF.BLUE, "cold_2T"), ("imc", "IMC (seed 1)", FF.ORANGE, "cold_imc1")],
            "relay": [("2T", "2T diffusion, χ = 1", FF.BLUE, "relay_2T"), ("imc", "IMC (seed 1)", FF.ORANGE, "relay_imc1")]}
    ex = FF.EXPLAIN[TEST]
    why = (ex["why"] + " Runs continued to 50 ns with self-similar rezoning (cell pairs merged at 2, 7.6 and 29 ns, "
           "cold cells appended; test3_photon_leakage.py). Caveat: after 2 ns the IMC heat front drifts ahead of the solver's "
           "(1.03 m_f at 10 ns, 1.18 at 50 ns) while 2T stays at 0.99: merging the ablated-layer cells makes them "
           "optically thick for IMC (teleportation error). IMC beyond 2 ns is not converged.")
    recs = [dict(kind="grid", m_mg=(grid * 1e3).round(7).tolist(), gamma=g),
            dict(kind="meta", title=f"{FF.PLAIN[TEST]}: solver, 2T diffusion and IMC to {t_end * 1e9:g} ns",
                 seed_ns=0.1, t_end_ns=t_end * 1e9, test=TEST,
                 start_labels={"cold": "Cold start (t = 0)", "relay": "Relay start at 0.1 ns"},
                 explain=why, uses=ex["uses"], not_used=ex["not_used"],
                 runs=[dict(key="2T", name="2T diffusion, χ = 1", color=FF.BLUE),
                       dict(key="imc", name="IMC (seed 1)", color=FF.ORANGE)])]

    def pack(a, key):
        a = np.asarray(a, float)
        a = a * 1e-5 if key == "u" else np.log10(np.maximum(a, 1e-300))
        return base64.b64encode(np.where(np.isfinite(a), a, np.nan).astype(np.float32).tobytes()).decode()

    for st, tt in starts.items():
        sol = [FF.solver_on_grid(TEST, t, grid) for t in tt]
        for x in sol:
            x[0]["A"] = x[0]["p"] / x[0]["rho"]**g
        recs.append(dict(kind="times", start=st, t_ns=(tt * 1e9).round(7).tolist(),
                         mf_mg=[round(x[1] * 1e3, 7) for x in sol], ms_mg=[round(x[2] * 1e3, 7) for x in sol]))
        for key in FF.SLIDER_QTY:
            recs.append(dict(kind="data", start=st, run="solver", qty=key, b64=pack(np.stack([x[0][key] for x in sol]), key)))
        for key_, _, _, name in sets[st]:
            if name not in runs:
                continue
            frs, rows = [], []
            for t, (_, mf, ms) in zip(tt, sol):
                f, fr = frame_on_grid(runs[name], t, grid)
                if f is None:
                    f = {q: np.full(grid.size, np.nan) for q in ("rho", "p", "u", "T", "Trad")}
                    rows.append([None, None])
                else:
                    rows.append([round(float(fr[0] / mf), 4) if np.isfinite(fr[0]) else None,
                                 round(float(fr[1] / ms), 4) if np.isfinite(fr[1]) else None])
                f["A"] = f["p"] / f["rho"]**g
                frs.append(f)
            for key in FF.SLIDER_QTY:
                recs.append(dict(kind="data", start=st, run=key_, qty=key, b64=pack(np.stack([x[key] for x in frs]), key)))
            recs.append(dict(kind="fronts", start=st, run=key_, rows=rows))
    out = FIG / "slider"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "slider_data.json", "w", encoding="utf-8") as fh:
        fh.write("[\n" + ",\n".join(json.dumps(r, allow_nan=False) for r in recs) + "\n]\n")
    html = (L.REPO / "src" / "test_misalignment" / "slider_template.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(html.replace("__TITLE__", FF.PLAIN[TEST]), encoding="utf-8")
    print(f"  wrote {out / 'slider_data.json'} ({(out / 'slider_data.json').stat().st_size / 1e6:.1f} MB)")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None,
                    choices=("y_profiles", "y_ratios", "y_flux", "ablation", "slider", "entropy", "zoom", "profiles"))
    a = ap.parse_args(argv)
    want = set(a.only or ("y_profiles", "y_ratios", "y_flux", "ablation", "slider", "entropy", "zoom", "profiles"))
    runs = load()
    for k, d in runs.items():
        print(f"  {k}: frames to {d['t'][-1] * 1e9:.3g} ns")
    FIG.mkdir(parents=True, exist_ok=True)
    if "y_profiles" in want:
        fig_profiles(runs)
    if "y_ratios" in want:
        fig_ratios(runs)
    if "y_flux" in want:
        fig_flux(runs)
    if "ablation" in want:
        fig_ablation(runs)
    if "slider" in want:
        slider(runs)
    if "entropy" in want:
        from test_misalignment import test3_photon_leakage_entropy as E
        E.main()
        E.derivation()
    if "zoom" in want or "profiles" in want:
        from test_misalignment import test3_photon_leakage_zoom as Z
        if "zoom" in want:
            Z.zoom()
            Z.zoom(times=(2e-9,))
        if "profiles" in want:
            Z.profiles(5e-8, "cold_2T")
    print(f"  wrote {FIG}")


if __name__ == "__main__":
    main()
