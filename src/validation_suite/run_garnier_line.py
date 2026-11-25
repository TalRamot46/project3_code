"""Suite B: the full Garnier critical line (Au, gamma = 0) - S-M vs POC-1 vs POC-3 vs rad-hydro.

    python run_garnier_line.py models          # rho0(eps), POC-1 coupled solves, Lambda laws
    python run_garnier_line.py 1T              # chi = 1000 runs + comparison (G1..G5 x eps)
    python run_garnier_line.py conv            # mesh convergence (G1 eps=0.32, G3 eps=0.25; N 500/1000/2000)
    python run_garnier_line.py 2T              # chi in {10,3,1,0.3} at G1, G3, G5 (eps = 0.25)
    options: --points G1 G3 --eps 0.25 --budget_s 300 --force

All results go to results/validation_suite/garnier_line/summary.json (checkpointed; ok entries are
skipped, a rad-hydro run that hits its budget is stored as status "partial" and resumes next call).
"""
from __future__ import annotations

import argparse

import numpy as np

import line_models as LM
import sim_line as SL
from vs_common import Summary

SUM = Summary(LM.OUT / "summary.json")
EPS = (0.10, 0.25, 0.35)
T_END = 0.25           # ns
N_DEF = 1000
CHIS = (10.0, 3.0, 1.0, 0.3)
CONV = (("G1", 0.32), ("G3", 0.25))
N_CONV = (500, 1000, 2000)
POINTS_2T = ("G1", "G3", "G5")


def rho0_of(pname, eps):
    key = f"model/{pname}/eps{eps:g}"
    e = SUM.get(key)
    if e and e.get("status") == "ok":
        return e["rho0"]
    r = SUM.run(key, lambda: model_entry(pname, eps))
    if r.get("status") != "ok":
        raise RuntimeError(f"{key}: {r.get('error')}")
    return r["rho0"]


def model_entry(pname, eps):
    P = LM.point(pname)
    rho0 = float(f"{LM.rho0_for_eps(pname, eps):.5g}")
    sm = LM.SM(pname, rho0)
    out = dict(point=P, rho0=rho0, eps_SM=sm.eps, m_f_SM=sm.m_f(LM.NS), m_s_SM=sm.m_s(LM.NS), p_f_SM=sm.p_f(LM.NS))
    try:
        c = LM.poc1(pname, rho0)
        out.update(m_f_POC1=c["m_f"], m_s_POC1=c["m_s"], eps_POC1=c["m_f"] / c["m_s"], p_plus_POC1=c["p_plus"],
                   U_a=c["U_a"], poc1_ok=True)
    except Exception as e:  # noqa: BLE001
        out.update(poc1_ok=False, poc1_error=repr(e)[:300])
    try:
        out.update(Lambda=LM.lambda_law(pname))
    except Exception as e:  # noqa: BLE001
        out.update(Lambda_error=repr(e)[:300])
    return out


def sim_entry(pname, rho0, chi, N, budget_s):
    r = SL.run(pname, rho0, T_END, chi, N, chunk_ns=0.05, budget_s=budget_s)
    if not r["done"]:
        raise TimeoutError("partial")         # stays not-ok, resumes on the next call
    return compare(pname, rho0, chi, N, r["tag"])


def compare(pname, rho0, chi, N, tag):
    P = LM.point(pname)
    fin, ser = SL.load(tag)
    t = float(fin["t"])
    m = fin["m"]
    mc = m - 0.5 * np.diff(m, prepend=0.0)
    sm = LM.SM(pname, rho0)
    res = dict(point=pname, rho0=rho0, chi=chi, N=N, cells=int(fin["cells"]), t_ns=t / LM.NS,
               m_heat_sim=float(fin["m_heat"]), m_shock_sim=SL.shock_front(m, fin["rho"], fin["rho_init"]),
               m_f_SM=sm.m_f(t), m_s_SM=sm.m_s(t))
    res["eps_sim"] = res["m_heat_sim"] / res["m_shock_sim"]
    sm_prof = sm.profile(t)
    lo, hi = 1.1 * res["m_heat_sim"], 0.9 * res["m_shock_sim"]
    sel = (mc > lo) & (mc < hi)

    def rms(mm, pp):
        o = np.argsort(mm)
        pm = np.interp(mc[sel], np.asarray(mm)[o], np.asarray(pp)[o])
        return float(np.sqrt(np.mean((fin["p"][sel] / pm - 1) ** 2))) if sel.sum() > 3 else np.nan

    res["p_rms_SM"] = rms(sm_prof["m"], sm_prof["p"])
    fm, fp = LM.scale(P, t)
    try:
        c = LM.poc1(pname, rho0)
        res.update(m_f_POC1=c["m_f"] * fm, m_s_POC1=c["m_s"] * fm,
                   p_rms_POC1=rms(np.array(c["shock_profile"]["m"]) * fm, np.array(c["shock_profile"]["p"]) * fp))
    except Exception as e:  # noqa: BLE001
        res["poc1_error"] = repr(e)[:300]
    for k in ("SM", "POC1"):
        if f"m_s_{k}" in res:
            res[f"ms_sim_over_{k}"] = res["m_shock_sim"] / res[f"m_s_{k}"]
            res[f"mf_sim_over_{k}"] = res["m_heat_sim"] / res[f"m_f_{k}"]
    if chi < 1000:
        try:
            res["m_s_POC3"] = float(LM.poc3_ms(pname, rho0, chi, [t])[0])
            res["m_s_POC3_1T"] = float(LM.poc3_ms(pname, rho0, None, [t])[0])
            res["ms_sim_over_POC3"] = res["m_shock_sim"] / res["m_s_POC3"]
            res.update(collapse(pname, rho0, chi, ser))
        except Exception as e:  # noqa: BLE001
            res["poc3_error"] = repr(e)[:300]
    return res


def collapse(pname, rho0, chi, ser):
    """Lambda collapse: Psi = m_rhomax / m_f,POC1 and Phi = p_rhomax / p+,POC1 of this run against the
    Garnier tables at the same Lambda (late half of the run, Lambda inside the table range)"""
    P = LM.point(pname)
    C = LM.poc1(pname, rho0)
    lam = LM.lambda_law(pname)
    Lc, PSI, PHI = LM.garnier_tables()
    t = ser["t"]
    ok = (t > 0.5 * t.max()) & np.isfinite(ser["m_rhomax"])
    t = t[ok]
    L = chi * lam["L1"] * (t / LM.NS) ** lam["EX"]
    psi = ser["m_rhomax"][ok] / (C["m_f"] * (t / LM.NS) ** P["a_m"])
    phi = ser["p_rhomax"][ok] / (C["p_plus"] * (t / LM.NS) ** P["a_p"])
    inr = (L >= Lc.min()) & (L <= Lc.max())
    if inr.sum() < 3:
        return dict(collapse_in_range=False, Lambda_end=float(L[-1]) if L.size else np.nan)
    dpsi = psi[inr] - np.array([LM.tab(x, PSI) for x in L[inr]])
    dphi = phi[inr] - np.array([LM.tab(x, PHI) for x in L[inr]])
    return dict(collapse_in_range=True, Lambda_end=float(L[-1]),
                collapse_dPsi_median=float(np.median(np.abs(dpsi))), collapse_dPhi_median=float(np.median(np.abs(dphi))))


def stage_models(points, eps_list, force):
    for p in points:
        for e in eps_list:
            SUM.run(f"model/{p}/eps{e:g}", lambda p=p, e=e: model_entry(p, e), force)


def stage_sims(jobs, budget_s, force):
    for p, e, chi, N in jobs:
        try:
            rho0 = rho0_of(p, e)
        except Exception as ex:  # noqa: BLE001
            print(f"[failed] model {p} eps={e}: {ex}")
            continue
        key = f"{'1T' if chi >= 1000 else '2T'}/{p}/eps{e:g}/chi{chi:g}/N{N}"
        r = SUM.run(key, lambda: sim_entry(p, rho0, chi, N, budget_s), force)
        if r.get("status") == "failed" and "partial" in r.get("error", ""):
            e_ = SUM.get(key)
            e_["status"] = "partial"
            SUM.put(key, e_)


def jobs_1T(points, eps_list):
    return [(p, e, 1000.0, N_DEF) for p in points for e in eps_list]


def jobs_conv():
    return [(p, e, 1000.0, N) for p, e in CONV for N in N_CONV]


def jobs_2T(points=POINTS_2T, eps=0.25):
    return [(p, eps, chi, N_DEF) for p in points for chi in CHIS]


def recompare():
    """recompute every finished comparison from the stored runs (no simulation)"""
    S = SUM.load()
    for key, v in S.items():
        if key.split("/")[0] in ("1T", "2T") and v.get("status") == "ok":
            _, p, e, c, n = key.split("/")
            chi, N = float(c[3:]), int(n[1:])
            rho0 = v["rho0"]
            SUM.run(key, lambda p=p, rho0=rho0, chi=chi, N=N: compare(p, rho0, chi, N, SL.tag_of(p, rho0, chi, N, T_END)),
                    force=True)


def table(kind="1T"):
    S = SUM.load()
    rows = [(k, v) for k, v in S.items() if k.startswith(kind + "/") and v.get("status") == "ok"]
    for k, v in sorted(rows):
        s = f"{k:28s} eps_sim={v.get('eps_sim', np.nan):.3f} ms sim/SM={v.get('ms_sim_over_SM', np.nan):.4f}"
        s += f" sim/POC1={v.get('ms_sim_over_POC1', np.nan):.4f}"
        if "ms_sim_over_POC3" in v:
            s += f" sim/POC3={v['ms_sim_over_POC3']:.4f}"
        s += f" | p_rms SM={v.get('p_rms_SM', np.nan):.3f} POC1={v.get('p_rms_POC1', np.nan):.3f}"
        print(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["models", "1T", "conv", "2T", "table", "recompare"])
    ap.add_argument("--points", nargs="+", default=list(LM.POINTS))
    ap.add_argument("--eps", nargs="+", type=float, default=list(EPS))
    ap.add_argument("--budget_s", type=float, default=300)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.stage == "models":
        stage_models(a.points, a.eps, a.force)
    elif a.stage == "1T":
        stage_sims(jobs_1T(a.points, a.eps), a.budget_s, a.force)
    elif a.stage == "conv":
        stage_sims(jobs_conv(), a.budget_s, a.force)
    elif a.stage == "2T":
        stage_sims(jobs_2T([p for p in a.points if p in POINTS_2T]), a.budget_s, a.force)
    elif a.stage == "recompare":
        recompare()
    else:
        for k in ("1T", "2T"):
            table(k)
