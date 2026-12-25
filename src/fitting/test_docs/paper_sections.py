"""LaTeX of the per-test formula blocks of the paper (Appendix E, Tests 1 and 2) and all numbers quoted in the text.

    python paper_sections.py OUT_DIR

OUT_DIR/test1.tex, test2.tex : constants, fits, fronts, dimensional profiles and positions of the test
OUT_DIR/numbers.json         : every number of the main text that follows from the solution (all six tests)
The labels eq:t<k>_fit_* are those cited in the paper.
"""
import json
import os
import sys

import numpy as np

import bootstrap  # noqa: F401
import fits as _f
from compute import NS, YC, compute, fit_funcs, verify
from latex import N as _N, Q
from project3_code.rad_hydro_sim.simulation.radiation_step import KELVIN_PER_HEV as KPH

SB = 5.670374419e-5
def N(x, sig=6):
    """latex.N, with a power of ten already below 1e-2"""
    s = _N(x, sig)
    if s.startswith(("0.00", "-0.00")):
        e = int(np.floor(np.log10(abs(x)))); return f"{x / 10.0**e:.{sig - 1}f}\\times10^{{{e}}}"
    return s


VT = dict(V=r"\tilde v", U=r"\tilde u", P=r"\tilde p", T=r"\tilde T")
LAB = dict(V="v", U="u", P="p", T="T")
FAM = dict(V="piston", U="blend", P="blend", T="piston")


def tp(f, big=True):
    if f == 0:
        return ""
    return (r"\left(\tfrac{t}{\mathrm{ns}}\right)" if big else r"(t/\mathrm{ns})") + f"^{{{frac(f, big)}}}"


def frac(f, big=True):
    s = Q(f)
    if big:
        return s.replace("\\tfrac", "\\frac")
    import re
    return re.sub(r"\\tfrac\{(\d+)\}\{(\d+)\}", r"\1/\2", s)


def t_(c, body, first=False):
    s = N(abs(c), 5) + (("\\," + body) if body else "")
    return ("-" if c < 0 else ("" if first else "+")) + s


def fit_lines(R, k):
    d = R["E"]["delta"]; out = []
    for v in "VUPT":
        q = R["sub_fit"][v]
        e = {"V": d, "U": d, "P": 0, "T": R["E"]["eT"]}[v]
        L = f"    {VT[v]}(y) &= {N(q['sign'] * q['A'], 6)}\\,y^{{{q['p']:.5f}}}" + (f"(1-y)^{{{frac(e)}}}" if e else "") + " \\nonumber\\\\\n"
        poly = "".join(t_(a, "y" if i == 0 else f"y^{{{i + 1}}}", i == 0) for i, a in enumerate(q["a"]))
        bs = "".join(t_(b, f"(1-y)^{{{frac(d * (j + 1))}}}") for j, b in enumerate(q["b"]))
        L += f"    &\\quad\\times\\exp\\!\\Big[{poly} \\nonumber\\\\\n    &\\qquad\\quad{bs}\\Big],\\label{{eq:t{k}_fit_{LAB[v]}}}"
        out.append(L)
    return "\\\\\n".join(out)


def shock_lines(R, k):
    out = []
    for v in "VUPT":
        q = R["shock_fit"][v]
        var = lambda i: "(1-y_s)" if i == 0 else f"(1-y_s)^{{{i + 1}}}"
        terms = [t_(a, var(i), i == 0) for i, a in enumerate(q["a"])]
        if FAM[v] == "piston":
            F1 = r"\tfrac{1}{9}" if abs(q["F1"] - 1 / 9) < 1e-9 else N(q["F1"], 6)
            e = R["E"]["eV_piston"] if v == "V" else R["E"]["eT_piston"]
            head = f"{F1}\\,y_s^{{{frac(e)}}}"
        else:
            head = f"{N(q['F0'], 6)}" + t_(q["F1"] - q["F0"], f"y_s^{{{q['d']:.5f}}}")
        if len(terms) == 1:
            body = head + f"e^{{{terms[0]}}}"
        else:
            body = head + "\\nonumber\\\\\n    &\\quad\\times\\exp\\!\\Big[" + "\\nonumber\\\\\n    &\\qquad\\quad".join(["".join(terms[:2])] + terms[2:] if len(terms) > 2 else terms) + "\\Big]"
        out.append(f"    {VT[v]}_{{\\mathrm{{sh}}}}(y_s) &= {body}" + ("." if v == "T" else ",") + f"\\label{{eq:t{k}_fit_sh_{LAB[v]}}}")
    return "\\\\\n".join(out)


def pct(x, d=2):
    return f"${100 * x:.{d}f}\\%$"


def power(tt, x):
    c = np.polyfit(np.log(tt / NS), np.log(x), 1)
    return float(np.exp(c[1])), float(c[0]), float(np.max(np.abs(np.exp(np.polyval(c, np.log(tt / NS))) / x - 1)))


def numbers(k):
    R = compute(k); R["verify"] = verify(R); F = fit_funcs(R)
    h, sh, s, E, sc = R["h"], R["sh"], R["s"], R["E"], R["sc"]
    tn = lambda t: t / NS
    n = dict(xi_f=h.xsi_f, p_f=h.Pf, S0=h.S0, bathB=sc["bathB"], eta=float(E["eta_bath"]), mf=sc["mf"], ms=sc["ms"], yhat=sc["yhat"])
    # optical depth: T(t) = T1 t^(-eta)
    y = np.unique(np.r_[np.geomspace(1e-8, 1e-2, 3000), np.linspace(1e-2, 1 - 1e-3, 8000), 1 - np.geomspace(1e-3, 1e-9, 2000)])
    pr = h.get_self_similar_profiles(xsi_vec=y * h.xsi_f)
    I = np.trapezoid(pr["T"] ** -h.alpha * pr["V"] ** -h.lambdap, y)
    kap = (sc["T"] * KPH) ** -h.alpha * sc["v"] ** -h.lambdap / h.g
    n.update(tauI=float(I), tau1=float(I * sc["mf"] * kap))
    # lab-frame front velocity [cm/s] = u_sh(m_f) + mdot_f v_sh(m_f)
    def xfd(t):
        yh = float(F["yhat"](t)); V, U, P = sh.get_self_similar_profiles(xsi_vec=np.array([yh, 0.5 * (1 + yh)]) * sh.xsi_s)   # (the solver needs two points)
        mfd = sc["mf"] * tn(t) ** float(E["mf"]) * float(E["mf"]) / t
        return (sc["us"] * 1e5 * tn(t) ** float(E["us"]) * U[0] + mfd * sc["vs"] * tn(t) ** float(E["vs"]) * V[0]), float(P[0])
    tend = 2.0 if k in (1, 2) else 50.0
    tt = np.geomspace(max(0.1, 0.11 if k == 4 else 0.1), tend, 40) * NS
    n["xf_pow"] = power(tt, F["x_af"](tt)); n["xfd_pow"] = power(tt, np.array([xfd(t)[0] for t in tt]) * 1e-5)
    a = 1.0 + float(E["cS"]); es = R["energy_sub"]
    n.update(Eab1=sc["Esub"] * es["It"], Eab_exp=float(E["Esub"]), Ek1=sc["Esub"] * es["Ik"], Ein1=sc["Esub"] * es["Ii"], layer=1 - es["Ik_core"] / es["Ik"],
             sum_check=(es["Ik"] + es["Ii"]) / es["It"] - 1, Fs=sc["Fs"], Esh1=sc["Eshock"], I1=R["energy_shock"]["It"])
    n["times"] = {}
    for t0 in ((0.1, 0.5, 1.0, 2.0) if k in (1, 2) else (2.0, 50.0)) + ((20.0,) if k in (1, 2, 3) else ()):
        t = t0 * NS; v, Pi = xfd(t); yh = float(F["yhat"](t)); mf = sc["mf"] * tn(t) ** float(E["mf"])
        pf = sc["p"] * 1e12 * tn(t) ** float(E["cp"]) * h.Pf
        Eab = n["Eab1"] * tn(t) ** n["Eab_exp"]
        Vv, Uu, Pp = sh.get_self_similar_profiles(xsi_vec=np.array([yh, 0.5 * (1 + yh)]) * sh.xsi_s)
        Esh = sc["Eshock"] * tn(t) ** float(E["Eshock"]) * (n["I1"] - float(R["I_closed"](yh, Vv[0], Uu[0], Pp[0])))
        lab = Eab - v * pf * t / (1 + float(E["tau_s"])) + 0.5 * mf * v * v
        n["times"][t0] = dict(yhat=yh, Pi=Pi, xfd=v * 1e-5, mf=mf, ms=sc["ms"] * tn(t) ** float(E["ms"]), Eab=Eab, Esh=Esh, Elab=lab, ratio_front=(Eab + Esh) / Eab,
                              ratio=(lab + Esh) / Eab, x_yc=float(F["x_yc"](t)) * 1e4, xf=float(F["x_af"](t)) * 1e4, xs=float(F["x_s"](t)) * 1e4,
                              T=n["tau1"] * tn(t) ** (-n["eta"]))
    n["t_yhat1"] = float(sc["yhat"] ** (-1 / float(E["yhat"])))
    Rv = R["verify"]
    n["acc"] = dict(sub=max(r[("sub", q)] for r in Rv for q in ("rho", "u", "p", "T")), surf=max(r[("surf", q)] for r in Rv for q in ("rho", "u", "p", "T")),
                    x=max(max(r[("sub", "x")], r[("surf", "x")]) for r in Rv), sh=max(r[("shock", q)] for r in Rv for q in ("rho", "u", "p", "T")),
                    x_sh=max(r[("shock", "x")] for r in Rv))
    n["fit"] = {v: (R["sub_fit"][v]["max_err"], R["sub_fit"][v]["avg_err"]) for v in "VUPT"}
    n["fit_surf"] = {v: (R["surf_fit"][v]["max_err"], R["surf_fit"][v]["avg_err"]) for v in "VUPT"}
    ys = np.unique(np.r_[np.geomspace(1e-6, 1e-2, 120), np.linspace(1e-2, 1 - 1e-10, 600)])
    V, U, P = sh.get_self_similar_profiles(xsi_vec=ys * sh.xsi_s); T = (P * V ** (1 - s.mu_shock)) ** (1 / s.beta_shock); ex = dict(V=V, U=U, P=P, T=T)
    n["fit_sh"] = {v: float(np.max(np.abs(_f.ev(FAM[v], R["shock_fit"][v], ys) / ex[v] - 1))) for v in "VUPT"}
    # surface law of the velocity: u ~ U1 ln(xi) for mu = 0
    p1 = h.get_self_similar_profiles(xsi_vec=np.array([1e-7, 1e-6, 1e-5]) * h.xsi_f)
    n["U1"] = float((p1["U"][1] - p1["U"][0]) / np.log(10.0))
    n["M2"] = float((h.c * 1e-7 * h.xsi_f) ** 2 * p1["V"][0] / (h.k * p1["P"][0]))
    n["slopes"] = [float(np.log(np.abs(p1[q][1] / p1[q][0])) / np.log(10.0)) for q in "VPU"]
    return R, n


def section(k, R, n):
    E, sc, h, sh = R["E"], R["sc"], R["h"], R["sh"]
    T2 = n["times"][2.0]; xf = n["xf_pow"]; vf = n["xfd_pow"]
    ex = [N(100 * a, 2) for a in ()]
    fe = n["fit"]; m = lambda v: f"${100 * fe[v][0]:.2f}\\%$ (${100 * fe[v][1]:.{3 if fe[v][1] < 1e-4 else 2}f}\\%$)"
    shmax = max(n["fit_sh"].values())
    ab = lambda x, s=6: N(x, s)
    first = "The solution" if k == 1 else "The solution"
    return rf"""{first} constants are $\xi_f={ab(h.xsi_f)}$, $\tilde p_f={ab(h.Pf)}$ and $S_0={ab(h.S0)}$ in the ablated region. The shocked region is driven by $\tau_s={Q(E['tau_s'])}$, with $\xi_s={ab(sh.xsi_s, 7)}$, $V_s=1/9$, $U_s={ab(sh.Us)}$, $P_s={ab(sh.Ps)}$ and $\tilde u_{{\mathrm{{sh}}}}(0)={ab(sh.U0)}$. The exact exponents are $\delta={Q(E['delta'])}$, $e_T={Q(E['eT'])}$, $e_v^{{\mathrm{{sh}}}}={Q(E['eV_piston'])}$ and $e_T^{{\mathrm{{sh}}}}={Q(E['eT_piston'])}$. The fits of the ablated region [Eq.~\eqref{{eq:fit_family_ablated}}] are @NOTE_FITTED@
  \begin{{align}}
{fit_lines(R, k)}
  \end{{align}}
  and those of the shocked region are
  \begin{{align}}
{shock_lines(R, k)}
  \end{{align}}
  On $y\in[0.05,0.999]$ the maximal (mean) relative errors of the ablated-region fits are {m('V')} for $\tilde v$, {m('U')} for $\tilde u$, {m('P')} for $\tilde p$ and {m('T')} for $\tilde T$. The surface-layer fits [Eq.~\eqref{{eq:fit_family_surface}}, Table~\ref{{tab:fits_surface}}] are accurate to ${100 * max(x[0] for x in n['fit_surf'].values()):.2f}\%$ on $y\in[10^{{-6}},0.05]$. The shocked-region fits are accurate to better than ${np.ceil(shmax * 1e4 * 2) / 200:.3f}\%$ on $y_s\in[10^{{-6}},1]$ (Fig.~\ref{{fig:test{k}_fits_errors}}). In the patched problem only $y_s>\hat y(t)$ is used, with $\hat y={n['times'][0.1]['yhat']:.3f}$ at $0.1$\,ns and ${T2['yhat']:.3f}$ at $2$\,ns. The ablated mass would reach the shocked mass ($\hat y=1$) only at $t\approx{N(n['t_yhat1'], 1)}$\,ns, so the patching is valid at all times of interest. @NOTE_YHAT@
@FIG_FITS@

  With $t$ in ns and $m$ in g/cm$^2$, the fronts and the normalized coordinates are
  \begin{{align}}
    m_f(t) &= {ab(sc['mf'])}{tp(E['mf'])}\ \mathrm{{g/cm^2}},\\
    m_s(t) &= {ab(sc['ms'])}{tp(E['ms'])}\ \mathrm{{g/cm^2}},\\
    y &= {ab(1 / sc['mf'])}\,m{tp(-E['mf'])},\\
    y_s &= {ab(1 / sc['ms'])}\,m{tp(-E['ms'])},\\
    \hat y(t) &= {ab(sc['yhat'])}{tp(E['yhat'])}.
  \end{{align}}
  In the ablated region, $m<m_f$, the dimensional profiles are
  \begin{{align}}
    v &= {ab(sc['v'])}\,\tilde v(y){tp(E['cv'])}\ \mathrm{{cm^3/g}},\\
    u &= {ab(sc['u'])}\,\tilde u(y){tp(E['cu'])}\ \mathrm{{km/s}}+\dot x_f(t),\label{{eq:t{k}_u}}\\
    p &= {ab(sc['p'])}\,\tilde p(y){tp(E['cp'])}\ \mathrm{{Mbar}},\\
    T &= \tilde T(y){tp(E['tau'])}\ \mathrm{{HeV}},
  \end{{align}}
  and in the shocked region, $m_f<m<m_s$, they are
  \begin{{align}}
    v &= {ab(sc['vs'])}\,\tilde v_{{\mathrm{{sh}}}}(y_s)\ \mathrm{{cm^3/g}},\\
    u &= {ab(sc['us'])}\,\tilde u_{{\mathrm{{sh}}}}(y_s){tp(E['us'])}\ \mathrm{{km/s}},\\
    p &= {ab(sc['ps'])}\,\tilde p_{{\mathrm{{sh}}}}(y_s){tp(E['ps'])}\ \mathrm{{Mbar}},\\
    T &= {ab(sc['Ts'])}\,\tilde T_{{\mathrm{{sh}}}}(y_s){tp(E['Ts'])}\ \mathrm{{HeV}}.
  \end{{align}}
  Ahead of the shock the material is unperturbed. By Eqs.~\eqref{{eq:x_ablated_fit}} and \eqref{{eq:x_shock_fit}}, the Eulerian position of a Lagrangian element in the ablated and in the shocked region is, respectively,
  \begin{{align}}
    x &= x_f(t)+{ab(sc['Cpos'])}{tp(E['xb'])} \nonumber\\
    &\quad\times\big[\tilde u(y)+{ab(-h.c * h.xsi_f)}\,y\,\tilde v(y)\big]\ \mathrm{{cm}},\\
    x &= {ab(sc['Xs'])}{tp(E['xs'])} \nonumber\\
    &\quad\times\big[{ab(sh.xsi_s)}\,y_s\tilde v_{{\mathrm{{sh}}}}(y_s)+{ab(sc['q2'])}\,\tilde u_{{\mathrm{{sh}}}}(y_s)\big]\ \mathrm{{cm}}.
  \end{{align}}
  The shock and the piston of the shock solution move as exact power laws, $x_s(t)={ab(sc['Xs'] * (sc['q1'] * sh.xsi_s * sh.Vs + sc['q2'] * sh.Us))}\,{tp(E['xs'], False)}$\,cm and $x_p(t)={ab(sc['Xs'] * sc['q2'] * sh.U0)}\,{tp(E['xs'], False)}$\,cm. The ablation front is not an exact power law because $\hat y(t)$ varies. For $0.1\le t\le2$\,ns it is approximated by $x_f(t)\approx{ab(xf[0])}\,(t/\mathrm{{ns}})^{{{xf[1]:.5f}}}$\,cm to within ${100 * xf[2]:.2f}\%$, and its velocity by $\dot x_f(t)\approx{ab(vf[0], 5)}\,(t/\mathrm{{ns}})^{{{vf[1]:.4f}}}$\,km/s to within ${100 * vf[2]:.2f}\%$. Substituted into the dimensional profiles, the fits reproduce the solver at $0.5$, $1$ and $2$\,ns to within ${100 * max(n['acc']['sub'], n['acc']['surf']):.2f}\%$ in $\rho,u,p,T$ and ${100 * n['acc']['x']:.2f}\%$ in $x$ in the ablated region (down to $y=10^{{-6}}$), and to within ${100 * n['acc']['sh']:.3f}\%$ and ${100 * n['acc']['x_sh']:.3f}\%$ in the shocked region (Fig.~\ref{{fig:test{k}_fronts_xprofiles}}).
@FIG_FRONTS@
"""


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "paper_tables"
    os.makedirs(out, exist_ok=True); allN = {}
    for k in map(int, sys.argv[2:] or "123456"):
        R, n = numbers(k); allN[k] = n
        if k in (1, 2):
            open(os.path.join(out, f"test{k}.tex"), "w").write(section(k, R, n))
    json.dump(allN, open(os.path.join(out, "numbers.json"), "w"), indent=1)
