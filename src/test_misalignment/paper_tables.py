"""LaTeX tables for the paper: dimensionless profile values of the six solutions and the fit coefficients.

    uv run python -m test_misalignment.paper_tables <fit_json_dir> <out_dir>

fit_json_dir holds testN_*/testN_fit_parameters.json (project3_docs/fitting/tests)."""
import json
import sys
from pathlib import Path

import numpy as np

from test_misalignment import final_figures as FF

TESTS = ("test1", "test2", "test3", "test4", "test5", "test6")
Y_AB = (0.1, 0.25, 0.5, 0.75, 0.9)
Y_SH = (0.1, 0.25, 0.5, 0.75, 1.0)


def f(x, n=5):
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    if -2 <= e <= 3:
        return f"{x:.{max(n - 1 - e, 0)}f}" if e >= 0 else f"{x:.{n - 1 - e}f}"[: n + 2 - e + (1 if x < 0 else 0)]
    m = x / 10**e
    return f"{m:.{n - 1}f}\\times10^{{{e}}}"


def profiles(test):
    s = FF.solver(test)
    hs, ps = s.heat_solver, s.shock_solver
    xi = np.array(Y_AB) * hs.xsi_f
    r = hs.get_self_similar_profiles(xsi_vec=xi)
    ab = dict(V=r["V"], U=r["U"], P=r["P"], T=r["T"])
    xs = np.array(Y_SH) * ps.xsi_s
    xs[-1] = ps.xsi_s * (1 - 1e-12)
    V, U, P = ps.get_self_similar_profiles(xsi_vec=xs)
    beta, mu = hs.beta, hs.mu
    sh = dict(V=V, U=U, P=P, T=(P * V**(1 - mu))**(1 / beta))
    return ab, sh


def table_profiles(out):
    rows = []
    for test in TESTS:
        ab, sh = profiles(test)
        n = test[-1]
        for i, y in enumerate(Y_AB):
            rows.append((n if i == 0 else "", f"{y:g}", *(f"${f(ab[k][i], 4)}$" for k in "VUPT"),
                         f"{Y_SH[i]:g}", *(f"${f(sh[k][i], 4)}$" for k in "VUPT")))
        rows.append(None)
    lines = []
    for r in rows:
        if r is None:
            lines.append("  \\hline")
        else:
            lines.append("  " + " & ".join(r) + " \\\\")
    if lines[-1].strip() == "\\hline":
        lines.pop()
    (out / "tab_profiles.tex").write_text("\n".join(lines) + "\n")


def table_fits(jdir, out):
    lines = []
    for test in TESTS:
        n = test[-1]
        js = next(Path(jdir).glob(f"{test}_*/{test}_fit_parameters.json"))
        d = json.loads(js.read_text())
        sub, sh = d["sub_fit"], d["shock_fit"]
        first = True
        for k, lab in zip("VUPT", (r"\tilde v", r"\tilde u", r"\tilde p", r"\tilde T")):
            c = sub[k]
            A = c["sign"] * c["A"]
            a = ", ".join(f"{x:.5g}" for x in c["a"])
            b = ", ".join(f"{x:.5g}" for x in c["b"])
            lines.append(f"  {n if first else ''} & ${lab}$ & {A:.6g} & {c['p']:.5g} & {c['e']:.5g} & {a} & {b} & "
                         f"{100 * c['max_err']:.2f} \\\\")
            first = False
        lines.append("  \\cline{2-8}")
        for k, lab in zip("VUPT", (r"\tilde v_{\rm sh}", r"\tilde u_{\rm sh}", r"\tilde p_{\rm sh}", r"\tilde T_{\rm sh}")):
            c = sh[k]
            a = ", ".join(f"{x:.5g}" for x in c["a"])
            if c["fam"] == "piston":
                lines.append(f"   & ${lab}$ & {c['F1']:.6g} & {c['e']:.5g} & -- & {a} & -- & {100 * c['max_err']:.2f} \\\\")
            else:
                lines.append(f"   & ${lab}$ & {c['F0']:.6g}; {c['F1']:.6g} & {c['d']:.5g} & -- & {a} & -- & "
                             f"{100 * c['max_err']:.2f} \\\\")
        lines.append("  \\hline")
    lines.pop()
    (out / "tab_fits.tex").write_text("\n".join(lines) + "\n")


def table_constants(jdir, out):
    lines = []
    for test in TESTS:
        s = FF.solver(test)
        hs, ps = s.heat_solver, s.shock_solver
        js = next(Path(jdir).glob(f"{test}_*/{test}_fit_parameters.json"))
        d = json.loads(js.read_text())
        u0 = d["shock_fit"]["U"]["F0"]
        Vs, Us, Ps = (d["shock_fit"]["V"]["F1"], d["shock_fit"]["U"]["F1"], d["shock_fit"]["P"]["F1"])
        lines.append(f"  {test[-1]} & {hs.xsi_f:.5f} & {hs.Pf:.5f} & {hs.S0:.5f} & {1 / hs.q:.5f} & {ps.xsi_s:.5f} & "
                     f"{Vs:.5f} & {Us:.5f} & {Ps:.5f} & {u0:.5f} \\\\")
    (out / "tab_constants2.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    jdir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table_fits(jdir, out)
    table_constants(jdir, out)
    table_profiles(out)
    for p in sorted(out.glob("tab_*.tex")):
        print("==", p.name)
        print(p.read_text())


def fig_profiles(out_dir):
    """Dimensionless profiles of all six solutions: ablated region vs y = m/m_f, shocked region vs y_s = m/m_s;
    and T_bath/T_s against time."""
    import matplotlib.pyplot as plt
    from test_misalignment import paper_figures as PF
    PF.style()
    fig, ax = plt.subplots(2, 4, figsize=(PF.W2, 3.6))
    y = np.linspace(0.02, 0.995, 300)
    ys = np.geomspace(1e-3, 1, 300)
    labs = (r"$\tilde v$", r"$-\tilde u$", r"$\tilde p$", r"$\tilde T$")
    for test in TESTS:
        s = FF.solver(test)
        hs, ps = s.heat_solver, s.shock_solver
        r = hs.get_self_similar_profiles(xsi_vec=y * hs.xsi_f)
        xs = ys * ps.xsi_s
        xs[-1] = ps.xsi_s * (1 - 1e-12)
        V, U, P = ps.get_self_similar_profiles(xsi_vec=xs)
        T = (P * V**(1 - hs.mu))**(1 / hs.beta)
        kw = dict(color=PF.COL[test], lw=0.9, ls="-" if test in ("test1", "test2", "test5", "test6") else "--",
                  label=PF.NAME[test])
        for j, a in enumerate((r["V"], -r["U"], r["P"], r["T"])):
            if test in ("test3", "test4"):
                break
            ax[0, j].plot(y, a, **kw)
        for j, a in enumerate((V, U, P, T)):
            ax[1, j].plot(ys, a, **kw)
    for j in range(4):
        ax[0, j].set_xlabel(r"$y=m/m_f$")
        ax[1, j].set_xlabel(r"$y_s=m/m_s$")
        ax[1, j].set_xscale("log")
        ax[0, j].set_title(labs[j] + ", ablated", fontsize=8)
        ax[1, j].set_title(labs[j].replace("$-", "$").replace(r"\tilde", r"\tilde") + r"$_{\rm sh}$, shocked".replace("$$", ""), fontsize=8)
    ax[0, 0].set_yscale("log")
    ax[0, 1].set_yscale("log")
    ax[1, 0].set_yscale("log")
    ax[1, 3].set_yscale("log")
    h, l = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"profiles_all.{ext}", dpi=200, bbox_inches="tight")

    fig, a = plt.subplots(figsize=(PF.W1, 2.3))
    t = np.geomspace(1e-3, 50, 300)
    for test in ("test1", "test2", "test5", "test6"):
        s = FF.solver(test)
        hs = s.heat_solver
        B, eta = hs.bath_B, hs.bath_power
        lab = {"test1": "Tests 1, 3, 4", "test2": "Test 2", "test5": "Test 5", "test6": "Test 6"}[test]
        a.plot(t, (1 + B * (t * 1e-9)**eta)**0.25, color=PF.COL[test], lw=1, label=lab)
    a.set_xscale("log")
    a.set_xlabel(r"$t$ [ns]")
    a.set_ylabel(r"$T_{\rm bath}/T_s$")
    a.axhline(1, color="k", lw=0.5)
    a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"bath.{ext}", dpi=200, bbox_inches="tight")
