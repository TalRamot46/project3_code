"""LaTeX tables for the manuscript (all six tests) and CSV tables of the exact self-similar profiles.

    python paper_tex.py OUT_DIR

OUT_DIR/tables.tex holds:
  tab:ss_constants   self-similar constants and exponents
  tab:scales         dimensional fronts, scales and energies (t in ns)
  tab:fits_ablated   outer fits of the ablated region, y in [0.05, 1)
  tab:fits_surface   surface-layer fits, y in [1e-6, 0.05]
  tab:fits_shock     fits of the shocked region
  tab:profiles_*     exact dimensionless profiles at fixed y / y_s (Krief & McClarren, Phys. Fluids 36, 127149, Table II style)
OUT_DIR/csv/*.csv: the same exact profiles on a fine grid (and the table rows).
"""
import os
import sys
from fractions import Fraction

import numpy as np

import bootstrap  # noqa: F401
from compute import compute, verify, fit_funcs, YC, NS
from latex import N

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper_tables"
os.makedirs(os.path.join(OUT, "csv"), exist_ok=True)

NAMES = {1: "Test 1", 2: "Test 2", 3: "Test 3", 4: "Test 4", 5: "Test 5", 6: "Test 6"}
ABL = [(1, "Tests 1, 3, 4 (Au, $\\tau=0$)"), (2, "Test 2 (Au, $\\tau=\\frac{158}{1285}$)"), (5, "Test 5 (Cu)"), (6, "Test 6 (Al)")]
Y_ABL = [1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 0.01, 0.05] + [round(0.05 * k, 2) for k in range(2, 20)] + \
        [0.973, 0.99, 0.996, 0.998, 0.999, 0.9999, 0.99999]
Y_SH = [1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.05] + [round(0.05 * k, 2) for k in range(2, 20)] + [0.99, 0.999]


def num(x, sig=6):
    if x == 0:
        return "0"
    if not np.isfinite(x):
        return "-\\infty" if x < 0 else "\\infty"
    return N(float(x), sig)


def frac(f):
    f = Fraction(f)
    if f.denominator == 1:
        return f"{f.numerator}"
    if f.denominator <= 1000:
        s = "-" if f < 0 else ""
        return f"{s}\\frac{{{abs(f.numerator)}}}{{{f.denominator}}}"
    return N(float(f), 5)


def ylab(y):
    if y < 1e-3 or y in (1e-3,):
        e = int(np.floor(np.log10(y) + 1e-9))
        m = y / 10 ** e
        return f"10^{{{e}}}" if abs(m - 1) < 1e-9 else f"{m:g}\\times10^{{{e}}}"
    return f"{y:g}"


RS = {k: compute(k) for k in range(1, 7)}
for k, R in RS.items():
    R["verify"] = verify(R)
    fit_funcs(R)

L = []
A = L.append


# ------------------------------------------------------------------ exact profile tables (+ CSV)
def abl_values(R, ys):
    h = R["h"]
    pr = h.get_self_similar_profiles(xsi_vec=np.asarray(ys) * h.xsi_f)
    return {v: pr[v] for v in "VUPT"}


def shock_values(R, ys):
    sh, s = R["sh"], R["s"]
    V, U, P = sh.get_self_similar_profiles(xsi_vec=np.asarray(ys) * sh.xsi_s)
    T = (P * V ** (1 - s.mu_shock)) ** (1 / s.beta_shock)
    return dict(V=V, U=U, P=P, T=T)


def write_csv(path, header, cols):
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=",".join(header), comments="", fmt="%.10e")


for k, lab in ABL:
    R = RS[k]
    yf = np.unique(np.r_[np.geomspace(1e-6, 0.05, 400), np.linspace(0.05, 0.99999, 2000)])
    v = abl_values(R, yf)
    write_csv(os.path.join(OUT, "csv", f"ablated_{'test1_3_4' if k == 1 else f'test{k}'}.csv"),
              ["y", "V", "U", "P", "T"], [yf, v["V"], v["U"], v["P"], v["T"]])
for k in range(1, 7):
    R = RS[k]
    yf = np.unique(np.r_[np.geomspace(1e-6, 0.01, 400), np.linspace(0.01, 1 - 1e-9, 2000)])
    v = shock_values(R, yf)
    write_csv(os.path.join(OUT, "csv", f"shocked_test{k}.csv"), ["y_s", "V", "U", "P", "T"], [yf, v["V"], v["U"], v["P"], v["T"]])


def profile_table(label, caption, blocks, ys, rows0, rows1, ycol):
    """blocks: [(title, const_line, values dict)], each 4 columns V U P T."""
    nb = len(blocks)
    A(r"\begin{table*}[p]")
    A(r"\caption{" + caption + r"}\label{" + label + "}")
    A(r"\footnotesize\setlength{\tabcolsep}{3.2pt}")
    A(r"\begin{ruledtabular}")
    A(r"\begin{tabular}{c" + "|cccc" * nb + "}")
    A(" & " + " & ".join(rf"\multicolumn{{4}}{{c{'|' if i < nb - 1 else ''}}}{{{t}}}" for i, (t, c, _) in enumerate(blocks)) + r"\\")
    A(" & " + " & ".join(rf"\multicolumn{{4}}{{c{'|' if i < nb - 1 else ''}}}{{{c}}}" for i, (t, c, _) in enumerate(blocks)) + r"\\")
    A(f"${ycol}$ & " + " & ".join(r"$\tilde v$ & $\tilde u$ & $\tilde p$ & $\tilde T$" for _ in blocks) + r"\\ \hline")
    for r0 in rows0:
        A(r0 + r"\\")
    for i, y in enumerate(ys):
        cells = []
        for _, _, v in blocks:
            cells += [f"${num(v[q][i])}$" for q in "VUPT"]
        A(f"${ylab(y)}$ & " + " & ".join(cells) + r"\\")
    for r1 in rows1:
        A(r1 + r"\\")
    A(r"\end{tabular}\end{ruledtabular}")
    A(r"\end{table*}")
    A("")


def abl_block(k):
    R = RS[k]
    h = R["h"]
    return (dict(ABL)[k], rf"$\xi_f={num(h.xsi_f, 7)}$, $\tilde p_f={num(h.Pf, 7)}$", abl_values(R, Y_ABL))


def abl_edges(ks):
    r0 = "$0$ & " + " & ".join(r"$\infty$ & $-\infty$ & $0$ & $1$" for _ in ks)
    r1 = "$1$ & " + " & ".join(rf"$0$ & $0$ & ${num(RS[k]['h'].Pf)}$ & $0$" for k in ks)
    return [r0], [r1]


for ks, lab in (((1, 2), "tab:profiles_abl_au"), ((5, 6), "tab:profiles_abl_cuai")):
    r0, r1 = abl_edges(ks)
    profile_table(lab, r"Exact dimensionless profiles of the ablated region, $\tilde v=V$, $\tilde u=U$, $\tilde p=P$ and $\tilde T=(\tilde p\tilde v^{1-\mu})^{1/\beta}$, "
                  r"as functions of $y=\xi/\xi_f=m/m_f(t)$, from the 200-bit solution of the similarity equations. "
                  r"At the surface ($y=0$) the solution is an isothermal rarefaction into vacuum; at the heat front ($y=1$) $\tilde v,\tilde u\propto(1-y)^{\delta}$ and $\tilde p\to\tilde p_f$. "
                  r"The dimensional profiles follow from the scales of Table~\ref{tab:scales}. Tests 3 and 4 share the ablated region of Test 1.",
                  [abl_block(k) for k in ks], Y_ABL, r0, r1, "y")


def sh_block(k):
    R = RS[k]
    sh = R["sh"]
    return (NAMES[k] + rf" ($\omega={frac(sh.omega)}$)", rf"$\xi_s={num(sh.xsi_s, 7)}$", shock_values(R, Y_SH))


def sh_edges(ks):
    c0, c1 = [], []
    for k in ks:
        R = RS[k]; sh = R["sh"]; ev = float(R["E"]["eV_piston"]); s = R["s"]
        v0 = r"\infty" if ev < 0 else "0"
        Ts = (sh.Ps * sh.Vs ** (1 - s.mu_shock)) ** (1 / s.beta_shock)
        c0.append(rf"${v0}$ & ${num(sh.U0)}$ & $1$ & ${v0}$")
        c1.append(rf"${num(sh.Vs)}$ & ${num(sh.Us)}$ & ${num(sh.Ps)}$ & ${num(Ts)}$")
    return ["$0$ & " + " & ".join(c0)], ["$1$ & " + " & ".join(c1)]


for ks, lab in (((1, 2), "tab:profiles_sh_12"), ((3, 4), "tab:profiles_sh_34"), ((5, 6), "tab:profiles_sh_56")):
    r0, r1 = sh_edges(ks)
    profile_table(lab, r"Exact dimensionless profiles of the shocked region (piston problem) as functions of $y_s=\xi/\xi_s=m/m_s(t)$, "
                  rf"for {NAMES[ks[0]]} and {NAMES[ks[1]]}. At the piston ($y_s=0$) $\tilde p=1$ and $\tilde v\propto y_s^{{e_v^{{\mathrm{{sh}}}}}}$; at the shock ($y_s=1$) the Hugoniot values. "
                  r"In the patched problem only $y_s>\hat y(t)$ is used.",
                  [sh_block(k) for k in ks], Y_SH, r0, r1, "y_s")


# ------------------------------------------------------------------ constants and scales
def row(name, cells):
    A(name + " & " + " & ".join(cells) + r"\\")


A(r"\begin{table*}[p]")
A(r"\caption{Self-similar constants and exact exponents of the six tests. $\delta=1/q$ is the front exponent of $\tilde v,\tilde u$ in the ablated region and $e_v^{\mathrm{sh}}$ the piston exponent of $\tilde v_{\mathrm{sh}}$. $S_0$ is the dimensionless surface flux.}\label{tab:ss_constants}")
A(r"\footnotesize\begin{ruledtabular}\begin{tabular}{l" + "c" * 6 + "}")
row("", [NAMES[k] for k in range(1, 7)])
A(r"\hline")
row(r"$\xi_f$", [f"${num(RS[k]['h'].xsi_f, 7)}$" for k in range(1, 7)])
row(r"$\tilde p_f$", [f"${num(RS[k]['h'].Pf, 7)}$" for k in range(1, 7)])
row(r"$S_0$", [f"${num(RS[k]['h'].S0)}$" for k in range(1, 7)])
row(r"$\delta$", [f"${frac(RS[k]['E']['delta'])}$" for k in range(1, 7)])
row(r"$\tau_s$", [f"${frac(RS[k]['E']['tau_s'])}$" for k in range(1, 7)])
row(r"$\xi_s$", [f"${num(RS[k]['sh'].xsi_s, 7)}$" for k in range(1, 7)])
row(r"$V_s$", [f"${num(RS[k]['sh'].Vs)}$" for k in range(1, 7)])
row(r"$U_s$", [f"${num(RS[k]['sh'].Us)}$" for k in range(1, 7)])
row(r"$P_s$", [f"${num(RS[k]['sh'].Ps)}$" for k in range(1, 7)])
row(r"$\tilde u_{\mathrm{sh}}(0)$", [f"${num(RS[k]['sh'].U0)}$" for k in range(1, 7)])
row(r"$e_v^{\mathrm{sh}}$", [f"${frac(RS[k]['E']['eV_piston'])}$" for k in range(1, 7)])
A(r"\end{tabular}\end{ruledtabular}\end{table*}")
A("")


def pl(c, e, unit=""):
    e = Fraction(e)
    if e == 0:
        return f"${num(c, 5)}$"
    if e == 1:
        return f"${num(c, 5)}\\,t$"
    return f"${num(c, 5)}\\,t^{{{frac(e)}}}$"


for half, KS in ((0, (1, 2, 3)), (1, (4, 5, 6))):
    A(r"\begin{table*}[p]")
    A((r"\caption{Fronts, dimensional scales and energies of the six tests, with $t$ in ns. Each field is $h(m,t)=h_*\tilde h(y)\,t^{\epsilon_h}$ with $y=m/m_f(t)$ (ablated) or $y_s=m/m_s(t)$ (shocked). "
      r"Positions: $x=x_f(t)+C(t)[\tilde u(y)-c\,\xi_f\,y\,\tilde v(y)]$ in the ablated region [Eq.~\eqref{eq:x_ablated_fit}] and $x=X_s(t)[(1-\omega)\xi_sy_s\tilde v_{\mathrm{sh}}+q_2\tilde u_{\mathrm{sh}}]$, $q_2=(2-\omega)/(\tau_s+2)$, in the shocked region [Eq.~\eqref{eq:x_shock_fit}]; "
      r"$x_f(t)$ is the shocked formula at $y_s=\hat y(t)$, approximated over 0.1--2\,ns by the power law listed. Energies: $E_{\mathrm{ab}}$ exact, $E_{\mathrm{sh}}=\mathcal E_s(t)[\mathcal I(1)-\mathcal I(\hat y(t))]$ [Eq.~\eqref{eq:I_shock_fit}]." if half == 0 else r"\caption{(Continued.) Fronts, dimensional scales and energies of Tests 4--6, as in Table~\ref{tab:scales}.") + (r"\label{tab:scales}}" if half == 0 else "}"))
    A(r"\footnotesize\setlength{\tabcolsep}{3pt}\begin{ruledtabular}\begin{tabular}{l" + "c" * 3 + "}")
    row("", [NAMES[k] for k in KS])
    A(r"\hline")
    E_, S_ = (lambda k: RS[k]["E"]), (lambda k: RS[k]["sc"])
    row(r"$m_f$ [g/cm$^2$]", [pl(S_(k)["mf"], E_(k)["mf"]) for k in KS])
    row(r"$m_s$ [g/cm$^2$]", [pl(S_(k)["ms"], E_(k)["ms"]) for k in KS])
    row(r"$\hat y=m_f/m_s$", [pl(S_(k)["yhat"], E_(k)["yhat"]) for k in KS])
    row(r"bath: $T_{\mathrm{bath}}^4/T_s^4-1$", [pl(S_(k)["bathB"], E_(k)["eta_bath"]) for k in KS])
    row(r"$v_*$ [cm$^3$/g]", [pl(S_(k)["v"], E_(k)["cv"]) for k in KS])
    row(r"$u_*$ [km/s]", [pl(S_(k)["u"], E_(k)["cu"]) for k in KS])
    row(r"$p_*$ [MBar]", [pl(S_(k)["p"], E_(k)["cp"]) for k in KS])
    row(r"$T_*$ [HeV]", [pl(S_(k)["T"], E_(k)["tau"]) for k in KS])
    row(r"$v_{\mathrm{sh}*}$ [cm$^3$/g]", [pl(S_(k)["vs"], E_(k)["vs"]) for k in KS])
    row(r"$u_{\mathrm{sh}*}$ [km/s]", [pl(S_(k)["us"], E_(k)["us"]) for k in KS])
    row(r"$p_{\mathrm{sh}*}$ [MBar]", [pl(S_(k)["ps"], E_(k)["ps"]) for k in KS])
    row(r"$T_{\mathrm{sh}*}$ [HeV]", [pl(S_(k)["Ts"], E_(k)["Ts"]) for k in KS])
    row(r"$C(t)$ [cm]", [pl(S_(k)["Cpos"], E_(k)["xb"]) for k in KS])
    row(r"$c\,\xi_f$", [f"${num(-RS[k]['h'].c * RS[k]['h'].xsi_f)}$" for k in KS])
    row(r"$X_s(t)$ [cm]", [pl(S_(k)["Xs"], E_(k)["xs"]) for k in KS])
    row(r"$x_s$ [cm]", [pl(S_(k)["Xs"] * (S_(k)["q1"] * RS[k]["sh"].xsi_s * RS[k]["sh"].Vs + S_(k)["q2"] * RS[k]["sh"].Us), E_(k)["xs"]) for k in KS])
    row(r"$x_p$ [cm]", [pl(S_(k)["Xs"] * S_(k)["q2"] * RS[k]["sh"].U0, E_(k)["xs"]) for k in KS])
    xf = []
    for k in KS:
        F = fit_funcs(RS[k]); tt = np.geomspace(0.1e-9, 2e-9, 40); xa = F["x_af"](tt)
        c = np.polyfit(np.log(tt / NS), np.log(xa), 1)
        xf.append(f"${num(np.exp(c[1]), 5)}\\,t^{{{c[0]:.4f}}}$")
    row(r"$x_f$ [cm] (approx.)", xf)
    row(r"$E_{\mathrm{ab}}$ [erg/cm$^2$]", [pl(S_(k)["Esub"] * RS[k]["energy_sub"]["It"], E_(k)["Esub"]) for k in KS])
    row(r"$\mathcal E_s$ [erg/cm$^2$]", [pl(S_(k)["Eshock"], E_(k)["Eshock"]) for k in KS])
    row(r"$\mathcal I(1)$", [f"${num(RS[k]['energy_shock']['It'])}$" for k in KS])
    A(r"\end{tabular}\end{ruledtabular}\end{table*}")
    A("")
    
# ------------------------------------------------------------------ fit coefficient tables
VN = dict(V=r"\tilde v", U=r"\tilde u", P=r"\tilde p", T=r"\tilde T")


def cells(vals, n):
    out = [f"${num(v, 5)}$" for v in vals] + [""] * (n - len(vals))
    return out


A(r"\begin{table*}[p]")
A(r"\caption{Fits of the ablated region on $y\in[0.05,1)$, $F(y)=A\,y^{p}(1-y)^{e}\exp[\sum_i a_iy^i+\sum_j b_j(1-y)^{j\delta}]$ [Eq.~\eqref{eq:fit_family_ablated}], "
  r"with the exact front exponents $e=\delta$ ($\tilde v,\tilde u$), $0$ ($\tilde p$), $(1-\mu)\delta/\beta$ ($\tilde T$), and their maximal (mean) relative errors.}\label{tab:fits_ablated}")
NA = max(len(RS[k]["sub_fit"][v]["a"]) for k, _ in ABL for v in "VUPT"); NB = max(len(RS[k]["sub_fit"][v]["b"]) for k, _ in ABL for v in "VUPT")
A(r"\footnotesize\setlength{\tabcolsep}{3pt}\begin{ruledtabular}\begin{tabular}{ll" + "c" * (3 + NA + NB) + "}")
A(r" & & $A$ & $p$ & " + " & ".join(f"$a_{i + 1}$" for i in range(NA)) + " & " + " & ".join(f"$b_{j + 1}$" for j in range(NB)) + r" & error\\ \hline")
for k, lab in ABL:
    for v in "VUPT":
        q = RS[k]["sub_fit"][v]
        A((lab.split(" (")[0] if v == "V" else "") + f" & ${VN[v]}$ & ${num(q['sign'] * q['A'], 6)}$ & ${q['p']:.5f}$ & " + " & ".join(cells(q["a"], NA)) + " & "
          + " & ".join(cells(q["b"], NB)) + f" & {100 * q['max_err']:.2f}\\% ({100 * q['avg_err']:.2f}\\%)\\\\")
    A(r"\hline" if k != 6 else "")
A(r"\end{tabular}\end{ruledtabular}\end{table*}")
A("")

A(r"\begin{table*}[p]")
A(r"\caption{Fits of the surface layer of the ablated region, $y\in[10^{-6},0.05]$. With $\ell=\ln(y/0.05)$, $F(y)=F(0.05)\exp[\sum_{k}c_k\ell^k]$ for $\tilde v,\tilde p,\tilde T$ and "
  r"$\tilde u(y)=\tilde u(0.05)+\sum_k c_k\ell^k$; $F(0.05)$ is the outer fit of Table~\ref{tab:fits_ablated} at $y=0.05$, so the two pieces join continuously. Not to be extrapolated below $y=10^{-6}$.}\label{tab:fits_surface}")
A(r"\footnotesize\setlength{\tabcolsep}{3pt}\begin{ruledtabular}\begin{tabular}{llccccccc}")
A(r" & & $F(0.05)$ & $c_1$ & $c_2$ & $c_3$ & $c_4$ & $c_5$ & error\\ \hline")
for k, lab in ABL:
    for v in "VUPT":
        q = RS[k]["surf_fit"][v]
        A((lab.split(" (")[0] if v == "V" else "") + f" & ${VN[v]}$ & ${num(q['F0'], 6)}$ & " + " & ".join(cells(q["c"], 5))
          + f" & {100 * q['max_err']:.2f}\\% ({100 * q['avg_err']:.2f}\\%)\\\\")
    A(r"\hline" if k != 6 else "")
A(r"\end{tabular}\end{ruledtabular}\end{table*}")
A("")

A(r"\begin{table*}[p]")
A(r"\caption{Fits of the shocked region, $y_s\in[10^{-6},1]$. $\tilde v_{\mathrm{sh}},\tilde T_{\mathrm{sh}}$: $F=F(1)\,y_s^{e}\exp[\sum_ia_i(1-y_s)^i]$ with the exact piston exponents $e=e_v^{\mathrm{sh}}$, $(1-\mu)e_v^{\mathrm{sh}}/\beta$; "
  r"$\tilde u_{\mathrm{sh}},\tilde p_{\mathrm{sh}}$: $F=F(0)+[F(1)-F(0)]\,y_s^{d}\exp[\sum_ia_i(1-y_s)^i]$. $F(1)$ are the Hugoniot values, $F(0)$ the piston values.}\label{tab:fits_shock}")
NS_ = max(len(RS[k]["shock_fit"][v]["a"]) for k in range(1, 7) for v in "VUPT")
A(r"\footnotesize\setlength{\tabcolsep}{3pt}\begin{ruledtabular}\begin{tabular}{ll" + "c" * (4 + NS_) + "}")
A(r" & & $F(0)$ & $F(1)$ & $e$ or $d$ & " + " & ".join(f"$a_{i + 1}$" for i in range(NS_)) + r" & max.\ error\\ \hline")
for k in range(1, 7):
    R = RS[k]
    ys = np.unique(np.r_[np.geomspace(1e-6, 1e-2, 120), np.linspace(1e-2, 1 - 1e-10, 600)])
    ex = shock_values(R, ys)
    import fits as _f
    fam = dict(V="piston", U="blend", P="blend", T="piston")
    for v in "VUPT":
        q = R["shock_fit"][v]
        err = np.max(np.abs(_f.ev(fam[v], q, ys) / ex[v] - 1))
        F0 = "" if fam[v] == "piston" else f"${num(q['F0'])}$"
        ed = q["e"] if fam[v] == "piston" else q["d"]
        A((NAMES[k] if v == "V" else "") + f" & ${VN[v]}_{{\\mathrm{{sh}}}}$ & {F0} & ${num(q['F1'])}$ & ${num(ed, 5)}$ & " + " & ".join(cells(q["a"], NS_))
          + (f" & {100 * err:.3f}\\%\\\\" if err >= 5e-6 else r" & $<0.001\%$\\"))
    A(r"\hline" if k != 6 else "")
A(r"\end{tabular}\end{ruledtabular}\end{table*}")

open(os.path.join(OUT, "tables.tex"), "w").write("\n".join(L) + "\n")

# summary numbers for the text
summ = {}
for k in range(1, 7):
    V = RS[k]["verify"]
    summ[k] = dict(sub=max(r[("sub", q)] for r in V for q in ("rho", "u", "p", "T")),
                   surf=max(r[("surf", q)] for r in V for q in ("rho", "u", "p", "T")),
                   x_sub=max(r[("sub", "x")] for r in V), x_surf=max(r[("surf", "x")] for r in V),
                   sh=max(r[("shock", q)] for r in V for q in ("rho", "u", "p", "T")), x_sh=max(r[("shock", "x")] for r in V),
                   layer=1 - RS[k]["energy_sub"]["Ik_core"] / RS[k]["energy_sub"]["Ik"])
import json
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
