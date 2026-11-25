"""Regenerate the result tables inside md/validation_suite/*.md and the LaTeX table includes
from the two summary.json files. Tables live between <!-- AUTO:name --> ... <!-- /AUTO:name --> markers,
so the hand-written text around them is never touched."""
from __future__ import annotations

import json
import re

import numpy as np

from vs_paths import RESULTS, MD, REPO

TEX = REPO.parent / "project3_docs" / "validation_report" / "tables"


def _load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def f(x, fmt="{:.4f}"):
    try:
        return "–" if x is None or not np.isfinite(x) else fmt.format(x)
    except TypeError:
        return "–"


def tables():
    A = _load(RESULTS / "km_2t" / "summary.json")
    B = _load(RESULTS / "garnier_line" / "summary.json")
    md, tex = {}, {}

    # ---- A1: ODE
    rows = ["| Test | A | B | ξ0 (ours) | ξ0 (paper) | rel. diff | x_F(1 ns) [cm] | Table II max err | front |",
            "|---|---|---|---|---|---|---|---|---|"]
    trows = []
    for k in range(1, 7):
        e = A.get(f"ode/test{k}", {})
        if e.get("status") != "ok":
            continue
        rows.append(f"| {k} | {e['A']:.4g} | {e['B']:.4g} | {e['xi0']:.6f} | {e['xi0_paper']:.6f} | {e['xi0_relerr']:.1e} | "
                    f"{e['xF_1ns']:.5f} | {e['tableII_maxerr']:.1e} | {'equilibrium' if e['regime'] == 'eq' else 'non-eq.'} |")
        trows.append(f"{k} & {e['A']:.4g} & {e['B']:.4g} & {e['xi0']:.6f} & {e['xi0_paper']:.6f} & "
                     f"{e['xi0_relerr']:.1e} & {e['xF_1ns']:.5f} & {e['tableII_maxerr']:.1e} \\\\")
    md["A_ode"] = "\n".join(rows)
    tex["A_ode"] = "\n".join(trows)

    # ---- A2: diffusion errors at N = 1000 and observed order
    rows = ["| Test | BC | L1(T_r) 20% | L1(T_r) 60% | L1(T_r) 100% | L1(T) 100% | L∞ interior (T_r) | order (L1) |",
            "|---|---|---|---|---|---|---|---|"]
    trows = []
    conv = A.get("convergence", {})
    for k in range(1, 7):
        for bc in ("Dirichlet", "Marshak"):
            e = A.get(f"diff/test{k}/{bc}/N1000", {})
            if e.get("status") != "ok":
                rows.append(f"| {k} | {bc} | failed | | | | | |")
                trows.append(f"{k} & {bc} & \\multicolumn{{6}}{{c}}{{unstable (see text)}} \\\\")
                continue
            s = e["snaps"]
            o = conv.get(f"test{k}/{bc}", {}).get("order", np.nan)
            rows.append(f"| {k} | {bc} | {s[0]['L1_Tr']:.1e} | {s[1]['L1_Tr']:.1e} | {s[2]['L1_Tr']:.1e} | {s[2]['L1_T']:.1e} | "
                        f"{s[2]['Linf_Tr_inner']:.1e} | {f(o, '{:.2f}')} |")
            trows.append(f"{k} & {bc} & {s[0]['L1_Tr']:.1e} & {s[1]['L1_Tr']:.1e} & {s[2]['L1_Tr']:.1e} & {s[2]['L1_T']:.1e} & "
                         f"{s[2]['Linf_Tr_inner']:.1e} & {f(o, '{:.2f}')} \\\\")
    md["A_diff"] = "\n".join(rows)
    tex["A_diff"] = "\n".join(trows)

    # ---- B1: 1T
    rows = ["| point | ω | τ | ε (sim) | ρ0 | m_s sim/S–M | m_s sim/POC-1 | p RMS S–M | p RMS POC-1 |",
            "|---|---|---|---|---|---|---|---|---|"]
    trows = []
    keys = sorted(k for k, v in B.items() if k.startswith("1T/") and k.endswith("/N1000") and v.get("status") == "ok")
    for k in keys:
        v = B[k]
        P = B.get(f"model/{v['point']}/eps{k.split('/')[2][3:]}", {}).get("point", {})
        rows.append(f"| {v['point']} | {P.get('omega', np.nan):.4g} | {P.get('tau', np.nan):.4g} | {v['eps_sim']:.3f} | {v['rho0']:.4g} | "
                    f"{v['ms_sim_over_SM']:.4f} | {f(v.get('ms_sim_over_POC1'))} | {100 * v['p_rms_SM']:.1f}% | "
                    f"{f(100 * v.get('p_rms_POC1', np.nan), '{:.1f}')}% |")
        trows.append(f"{v['point']} & {P.get('omega', np.nan):.4g} & {P.get('tau', np.nan):.4g} & {v['eps_sim']:.3f} & {v['rho0']:.4g} & "
                     f"{v['ms_sim_over_SM']:.4f} & {f(v.get('ms_sim_over_POC1'))} & {100 * v['p_rms_SM']:.1f} & "
                     f"{f(100 * v.get('p_rms_POC1', np.nan), '{:.1f}')} \\\\")
    md["B_1T"] = "\n".join(rows)
    tex["B_1T"] = "\n".join(trows)

    # ---- B2: mesh
    rows = ["| point | ε | N | cells | m_s sim/S–M | m_s sim/POC-1 | p RMS POC-1 |", "|---|---|---|---|---|---|---|"]
    trows = []
    for p, e_ in (("G1", 0.32), ("G3", 0.25)):
        for N in (500, 1000, 2000):
            v = B.get(f"1T/{p}/eps{e_:g}/chi1000/N{N}", {})
            if v.get("status") == "ok":
                rows.append(f"| {p} | {e_} | {N} | {v['cells']} | {v['ms_sim_over_SM']:.4f} | {f(v.get('ms_sim_over_POC1'))} | "
                            f"{f(100 * v.get('p_rms_POC1', np.nan), '{:.2f}')}% |")
                trows.append(f"{p} & {e_} & {N} & {v['cells']} & {v['ms_sim_over_SM']:.4f} & {f(v.get('ms_sim_over_POC1'))} & "
                             f"{f(100 * v.get('p_rms_POC1', np.nan), '{:.2f}')} \\\\")
    md["B_mesh"] = "\n".join(rows)
    tex["B_mesh"] = "\n".join(trows)

    # ---- B3: 2T
    rows = ["| point | χ | Λ(0.25 ns) | m_s sim/S–M | m_s sim/POC-1 | m_s sim/POC-3 | error reduction S–M→POC-3 | median ΔΨ | median ΔΦ |",
            "|---|---|---|---|---|---|---|---|---|"]
    trows = []
    for p in ("G1", "G3", "G5"):
        for chi in (10, 3, 1, 0.3):
            v = B.get(f"2T/{p}/eps0.25/chi{chi:g}/N1000", {})
            if v.get("status") != "ok":
                continue
            eS, e3 = abs(v["ms_sim_over_SM"] - 1), abs(v.get("ms_sim_over_POC3", np.nan) - 1)
            red = eS / e3 if e3 > 0 else np.nan
            rows.append(f"| {p} | {chi:g} | {f(v.get('Lambda_end'), '{:.3g}')} | {v['ms_sim_over_SM']:.4f} | {f(v.get('ms_sim_over_POC1'))} | "
                        f"{f(v.get('ms_sim_over_POC3'))} | {f(red, '{:.1f}')}× | {f(v.get('collapse_dPsi_median'), '{:.3f}')} | "
                        f"{f(v.get('collapse_dPhi_median'), '{:.3f}')} |")
            trows.append(f"{p} & {chi:g} & {f(v.get('Lambda_end'), '{:.3g}')} & {v['ms_sim_over_SM']:.4f} & {f(v.get('ms_sim_over_POC1'))} & "
                         f"{f(v.get('ms_sim_over_POC3'))} & {f(red, '{:.1f}')} \\\\")
    md["B_2T"] = "\n".join(rows)
    tex["B_2T"] = "\n".join(trows)
    return md, tex


def inject(path, name, body):
    if not path.exists():
        return False
    s = path.read_text(encoding="utf-8")
    pat = re.compile(rf"(<!-- AUTO:{name} -->)(.*?)(<!-- /AUTO:{name} -->)", re.S)
    if not pat.search(s):
        return False
    s = pat.sub(lambda m: m.group(1) + "\n" + body + "\n" + m.group(3), s)
    path.write_text(s, encoding="utf-8")
    return True


def main():
    md, tex = tables()
    for fn in ("README.md", "01_krief_mcclarren_2t.md", "02_garnier_critical_line.md"):
        for name, body in md.items():
            inject(MD / fn, name, body)
    if TEX.parent.exists():
        TEX.mkdir(exist_ok=True)
        for name, body in tex.items():
            (TEX / f"{name}.tex").write_text(body + "\n", encoding="utf-8")
    print("tables:", ", ".join(md))


if __name__ == "__main__":
    main()
