"""Figures of the dual verification suite -> results/validation_suite/{km_2t,garnier_line}/figures/

Suite A: profiles (T_r, T vs analytic, 3 times, 6 tests), L1 convergence vs N (both BCs).
Suite B: m_s ratios (S-M / POC-1 vs eps, per point), pressure profiles, m-t diagrams,
         mesh convergence, 2T chi sweep (S-M / POC-1 / POC-3), Lambda collapse.
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vs_paths import RESULTS

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25})
C_SIM, C_SM, C_P1, C_P3, C_AN = "#222222", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"
A_DIR = RESULTS / "km_2t"
B_DIR = RESULTS / "garnier_line"


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", path.with_suffix(".png"))


def _load(p):
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------ Suite A
def suite_A():
    import km_benchmarks as kb
    S = _load(A_DIR / "summary.json")
    if not S:
        return
    # profiles, Dirichlet N=1000
    fig, axs = plt.subplots(2, 3, figsize=(10, 6))
    for ax, name in zip(axs.flat, kb.TEST_ORDER):
        f = A_DIR / "runs" / f"{name}_Dirichlet_N1000.npz"
        if not f.exists():
            ax.set_visible(False)
            continue
        d = np.load(f)
        for fr, ls in (("0.2", ":"), ("0.6", "--"), ("1.0", "-")):
            x = d[f"{fr}_x"]
            ax.plot(x, d[f"{fr}_Tr_a"], ls, color=C_AN, lw=1.6, alpha=0.8)
            ax.plot(x, d[f"{fr}_T_a"], ls, color=C_P3, lw=1.6, alpha=0.8)
            k = slice(None, None, max(len(x) // 45, 1))
            ax.plot(x[k], d[f"{fr}_Tr"][k], "o", ms=2.2, color=C_AN, mfc="none")
            ax.plot(x[k], d[f"{fr}_T"][k], "s", ms=2.2, color=C_P3, mfc="none")
        T = kb.TESTS[name]
        ax.set_title(f"{name.replace('test', 'Test ')}: $\\omega$={float(T.omega):.3g}, $\\tau$={float(T.tau):.3g}")
        ax.set_xlim(0, 1.1 * T.xF(1.0))
        ax.set_xlabel("x [cm]")
        ax.set_ylabel("T [keV]")
    axs.flat[0].plot([], [], "-", color=C_AN, label="$T_r$ exact")
    axs.flat[0].plot([], [], "o", color=C_AN, mfc="none", label="$T_r$ diffusion")
    axs.flat[0].plot([], [], "-", color=C_P3, label="$T$ exact")
    axs.flat[0].plot([], [], "s", color=C_P3, mfc="none", label="$T$ diffusion")
    axs.flat[0].legend(loc="lower left")
    fig.subplots_adjust(hspace=0.4, wspace=0.3)
    fig.suptitle("Suite A: non-equilibrium Marshak waves (Derei et al. 2024), Dirichlet, N = 1000; "
                 "times where $x_F$ = 20%, 60%, 100% of $x_F$(1 ns)")
    _save(fig, A_DIR / "figures" / "km_profiles")

    # convergence
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for ax, name in zip(axs.flat, kb.TEST_ORDER):
        for bc, mk in (("Dirichlet", "o-"), ("Marshak", "s--")):
            pts = []
            for N in (200, 500, 1000, 2000):
                e = S.get(f"diff/{name}/{bc}/N{N}", {})
                if e.get("status") == "ok":
                    pts.append((N, e["snaps"][-1]["L1_Tr"], e["snaps"][-1]["L1_T"], e["snaps"][-1]["Linf_Tr_inner"]))
            if pts:
                P = np.array(pts)
                ax.loglog(P[:, 0], P[:, 1], mk, color=C_AN, ms=3, label=f"L1($T_r$) {bc}")
                ax.loglog(P[:, 0], P[:, 2], mk, color=C_P3, ms=3, label=f"L1($T$) {bc}", alpha=0.7)
        n = np.array([200, 2000.0])
        ax.loglog(n, 2e-3 * (n / 200) ** -1, "k:", lw=0.8, label="$N^{-1}$")
        ax.set_title(name.replace("test", "Test "))
        ax.set_xlabel("N")
        ax.set_xticks([200, 500, 1000, 2000], ["200", "500", "1000", "2000"])
        ax.minorticks_off()
    axs.flat[0].legend(fontsize=6)
    fig.subplots_adjust(hspace=0.35, wspace=0.3)
    fig.suptitle("Suite A: L1 error at t = 1 ns (normalised by $T_s$) vs number of cells")
    _save(fig, A_DIR / "figures" / "km_convergence")


# ------------------------------------------------------------------ Suite B
def suite_B():
    S = _load(B_DIR / "summary.json")
    if not S:
        return
    import line_models as LM
    pts = list(LM.POINTS)
    # 1) m_s ratio vs eps per point
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, p in enumerate(pts):
        rows = sorted((v["eps_sim"], v["ms_sim_over_SM"], v.get("ms_sim_over_POC1", np.nan), v.get("p_rms_SM", np.nan),
                       v.get("p_rms_POC1", np.nan))
                      for k, v in S.items() if k.startswith(f"1T/{p}/") and k.endswith("/N1000") and v.get("status") == "ok")
        if not rows:
            continue
        R = np.array(rows)
        c = plt.cm.viridis(i / max(len(pts) - 1, 1))
        lab = f"{p} ($\\omega$={LM.point(p)['omega']:.3g})"
        axs[0].plot(R[:, 0], 100 * (R[:, 1] - 1), "o--", color=c, ms=4, mfc="none")
        axs[0].plot(R[:, 0], 100 * (R[:, 2] - 1), "o-", color=c, ms=4, label=lab)
        axs[1].plot(R[:, 0], 100 * R[:, 3], "o--", color=c, ms=4, mfc="none")
        axs[1].plot(R[:, 0], 100 * R[:, 4], "o-", color=c, ms=4, label=lab)
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_xlabel(r"$\varepsilon = m_f/m_s$ (simulation)")
    axs[0].set_ylabel(r"$m_s$ sim/model $-$ 1  [%]")
    axs[0].set_title("shock mass: open/dashed = S–M, filled = POC-1")
    axs[1].set_xlabel(r"$\varepsilon$")
    axs[1].set_ylabel("RMS pressure error, shocked layer [%]")
    axs[1].set_title("pressure profile: open/dashed = S–M, filled = POC-1")
    axs[0].legend(fontsize=6.5)
    fig.suptitle("Suite B, 1T ($\\chi$=1000), t = 0.25 ns, N = 1000", y=1.04)
    _save(fig, B_DIR / "figures" / "line_1T_errors")

    # 2) pressure profiles at eps = 0.25
    import sim_line as SL
    fig, axs = plt.subplots(1, len(pts), figsize=(2.4 * len(pts), 2.8), sharey=False)
    for ax, p in zip(np.atleast_1d(axs), pts):
        e = S.get(f"1T/{p}/eps0.25/chi1000/N1000", {})
        if e.get("status") != "ok":
            ax.set_visible(False)
            continue
        fin, _ = SL.load(SL.tag_of(p, e["rho0"], 1000.0, 1000, 0.25))
        t = float(fin["t"])
        mc = fin["m"] - 0.5 * np.diff(fin["m"], prepend=0.0)
        sm = LM.SM(p, e["rho0"]).profile(t)
        c = LM.poc1(p, e["rho0"])
        fm, fp = LM.scale(LM.point(p), t)
        ax.plot(mc * 1e3, fin["p"] / 1e12, "-", color=C_SIM, lw=1.4, label="rad-hydro")
        ax.plot(sm["m"] * 1e3, sm["p"] / 1e12, "--", color=C_SM, lw=1.1, label="S–M")
        ax.plot(np.array(c["shock_profile"]["m"]) * fm * 1e3, np.array(c["shock_profile"]["p"]) * fp / 1e12, ":",
                color=C_P1, lw=1.6, label="POC-1")
        ax.set_xlim(0, 1.15 * e["m_shock_sim"] * 1e3)
        ax.set_title(f"{p}: $\\omega$={LM.point(p)['omega']:.3g}, $\\tau$={LM.point(p)['tau']:.3g}")
        ax.set_xlabel(r"m [mg/cm$^2$]")
    np.atleast_1d(axs)[0].set_ylabel("p [Mbar]")
    np.atleast_1d(axs)[0].legend()
    fig.suptitle(r"Suite B: pressure at t = 0.25 ns, $\varepsilon$ = 0.25, 1T", y=1.06)
    fig.subplots_adjust(wspace=0.35)
    _save(fig, B_DIR / "figures" / "line_pressure_profiles")

    # 3) m-t diagram at eps = 0.25 (chunk-end profiles)
    import glob
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for i, p in enumerate(pts):
        e = S.get(f"1T/{p}/eps0.25/chi1000/N1000", {})
        if e.get("status") != "ok":
            continue
        tag = SL.tag_of(p, e["rho0"], 1000.0, 1000, 0.25)
        fs = sorted(f for f in glob.glob(str(SL.SIM / f"{tag}_*ns.npz")) if not f.endswith(("state.npz", "series.npz")))
        tt, ms, mh = [], [], []
        for f in fs:
            d = np.load(f)
            tt.append(float(d["t"]))
            ms.append(SL.shock_front(d["m"], d["rho"], d["rho_init"]))
            mh.append(float(d["m_heat"]))
        tt, ms, mh = map(np.array, (tt, ms, mh))
        c = plt.cm.viridis(i / max(len(pts) - 1, 1))
        P = LM.point(p)
        tl = np.linspace(0.01, 0.25, 50) * 1e-9
        C = LM.poc1(p, e["rho0"])
        sm = LM.SM(p, e["rho0"])
        ax.plot(tt * 1e9, ms / ms[-1], "o", color=c, ms=4, label=p)
        ax.plot(tt * 1e9, mh / ms[-1], "s", color=c, ms=3, mfc="none")
        ax.plot(tl * 1e9, C["m_s"] * (tl / 1e-9) ** P["a_m"] / ms[-1], "-", color=c, lw=1)
        ax.plot(tl * 1e9, C["m_f"] * (tl / 1e-9) ** P["a_m"] / ms[-1], ":", color=c, lw=1)
        ax.plot(tl * 1e9, [sm.m_s(x) / ms[-1] for x in tl], "--", color=c, lw=0.8, alpha=0.6)
    ax.set_xlabel("t [ns]")
    ax.set_ylabel(r"m / $m_s$(0.25 ns)")
    ax.set_title("fronts: sim (o shock, □ heat), POC-1 (—, ···), S–M (– –)")
    ax.legend(fontsize=6.5)
    _save(fig, B_DIR / "figures" / "line_mt_diagram")

    # 4) mesh convergence
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for p, e_ in (("G1", 0.32), ("G3", 0.25)):
        rows = []
        for N in (500, 1000, 2000):
            v = S.get(f"1T/{p}/eps{e_:g}/chi1000/N{N}", {})
            if v.get("status") == "ok":
                rows.append((v["cells"], v["ms_sim_over_SM"], v.get("ms_sim_over_POC1", np.nan)))
        if rows:
            R = np.array(rows)
            ax.plot(R[:, 0], 100 * (R[:, 1] - 1), "o--", mfc="none", label=f"{p} $\\varepsilon$={e_}: sim/S–M")
            ax.plot(R[:, 0], 100 * (R[:, 2] - 1), "o-", label=f"{p} $\\varepsilon$={e_}: sim/POC-1")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("cells")
    ax.set_ylabel(r"$m_s$ sim/model $-$ 1 [%]")
    ax.legend(fontsize=6.5)
    ax.set_title("Suite B: mesh convergence (t = 0.25 ns)")
    _save(fig, B_DIR / "figures" / "line_mesh_convergence")

    # 5) 2T chi sweep
    p2 = [p for p in ("G1", "G3", "G5") if any(k.startswith(f"2T/{p}/") for k in S)]
    if p2:
        fig, axs = plt.subplots(1, len(p2), figsize=(3.2 * len(p2), 3.0), sharey=True)
        for ax, p in zip(np.atleast_1d(axs), p2):
            rows = []
            for k, v in S.items():
                if k.startswith(f"2T/{p}/") and v.get("status") == "ok":
                    rows.append((v["chi"], v["ms_sim_over_SM"], v.get("ms_sim_over_POC1", np.nan), v.get("ms_sim_over_POC3", np.nan)))
            v1 = S.get(f"1T/{p}/eps0.25/chi1000/N1000", {})
            if v1.get("status") == "ok":
                rows.append((1000.0, v1["ms_sim_over_SM"], v1.get("ms_sim_over_POC1", np.nan), v1.get("ms_sim_over_POC1", np.nan)))
            if not rows:
                continue
            R = np.array(sorted(rows))
            ax.semilogx(R[:, 0], 100 * (R[:, 1] - 1), "o--", color=C_SM, label="S–M (1T)")
            ax.semilogx(R[:, 0], 100 * (R[:, 2] - 1), "s:", color=C_P1, label="POC-1 (1T)")
            ax.semilogx(R[:, 0], 100 * (R[:, 3] - 1), "D-", color=C_P3, label="POC-3 (2T)")
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel(r"$\chi$")
            ax.set_title(f"{p}: $\\omega$={LM.point(p)['omega']:.3g}, $\\tau$={LM.point(p)['tau']:.3g}")
        np.atleast_1d(axs)[0].set_ylabel(r"$m_s$ sim/model $-$ 1 [%]")
        np.atleast_1d(axs)[0].legend()
        fig.suptitle(r"Suite B, 2T: $\varepsilon$ = 0.25, t = 0.25 ns (POC-3 tables trained at G1, $\chi$ = 1, 10)", y=1.05)
        _save(fig, B_DIR / "figures" / "line_2T_chi_sweep")

        # 6) Lambda collapse
        Lc, PSI, PHI = LM.garnier_tables()
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.1))
        axs[0].semilogx(Lc, PSI, "k-", lw=2, alpha=0.4, label="Garnier table")
        axs[1].semilogx(Lc, PHI, "k-", lw=2, alpha=0.4, label="Garnier table")
        for p in p2:
            e = S.get(f"model/{p}/eps0.25", {})
            if e.get("status") != "ok":
                continue
            P = LM.point(p)
            lam = LM.lambda_law(p)
            C = LM.poc1(p, e["rho0"])
            for chi in (10.0, 3.0, 1.0, 0.3):
                tag = SL.tag_of(p, e["rho0"], chi, 1000, 0.25)
                try:
                    _, ser = SL.load(tag)
                except (IndexError, FileNotFoundError):
                    continue
                t = ser["t"]
                ok = (t > 0.02 * t.max()) & np.isfinite(ser["m_rhomax"])
                t = t[ok]
                L = chi * lam["L1"] * (t / 1e-9) ** lam["EX"]
                axs[0].semilogx(L, ser["m_rhomax"][ok] / (C["m_f"] * (t / 1e-9) ** P["a_m"]), ".", ms=1,
                                color={"G1": C_SM, "G3": C_P1, "G5": C_P3}[p])
                axs[1].semilogx(L, ser["p_rhomax"][ok] / (C["p_plus"] * (t / 1e-9) ** P["a_p"]), ".", ms=1,
                                color={"G1": C_SM, "G3": C_P1, "G5": C_P3}[p])
            axs[0].plot([], [], "o", color={"G1": C_SM, "G3": C_P1, "G5": C_P3}[p], label=p)
        axs[0].set_xlabel(r"$\Lambda$")
        axs[1].set_xlabel(r"$\Lambda$")
        axs[0].set_ylabel(r"$\Psi = m_{\rho,\max}/m_{f,1T}$")
        axs[1].set_ylabel(r"$\Phi = p_{\rho,\max}/p_{+,1T}$")
        axs[0].set_ylim(0.6, 1.3)
        axs[1].set_ylim(0.0, 1.5)
        axs[0].legend()
        fig.suptitle(r"Suite B: $\Lambda$ collapse of the 2T boundary data across the critical line")
        _save(fig, B_DIR / "figures" / "line_lambda_collapse")


def main():
    for f in (suite_A, suite_B):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"{f.__name__} failed: {e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
