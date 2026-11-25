"""Suite A: Krief-McClarren / Derei et al. (2024) frozen-hydro 2T benchmarks.

    python run_km_suite.py ode                      # ODE vs Table II (~1 min)
    python run_km_suite.py diff [--N 1000] [--bc Dirichlet] [--tests test1 ...]
    python run_km_suite.py conv                     # N in {200,500,1000,2000}, both BCs

Results: results/validation_suite/km_2t/summary.json (one entry per run, keyed
"ode/<test>" or "diff/<test>/<bc>/N<N>", status ok/failed, skipped when ok),
profiles as npz in results/validation_suite/km_2t/runs/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import km_benchmarks as kb
import km_diffusion as kd
from vs_paths import RESULTS
from vs_common import Summary

OUT = RESULTS / "km_2t"
SUMMARY = OUT / "summary.json"
NS = (200, 500, 1000, 2000)
BCS = ("Dirichlet", "Marshak")


SUM = Summary(SUMMARY)


def load_summary():
    return SUM.load()


def save_summary(S):
    SUM.save(S)


def run_entry(key, fn, force=False):
    return SUM.run(key, fn, force)


def ode_all(force=False):
    for name in kb.TEST_ORDER:
        def fn(name=name):
            sol = kb.solve_test(name, use_cache=not force)
            return kb.verify_one(name)
        run_entry(f"ode/{name}", fn, force)


def diff_one(name, N, bc, budget_s=300, force=False):
    def fn():
        r = kd.compare(name, N, bc, budget_s=budget_s)
        prof = r.pop("profiles")
        (OUT / "runs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "runs" / f"{name}_{bc}_N{N}.npz",
                            **{f"{k}_{q}": v for k, p in prof.items() for q, v in p.items()})
        return r
    return run_entry(f"diff/{name}/{bc}/N{N}", fn, force)


def conv_rates(S=None):
    """observed order p from L1(T_r) at the final time between successive N"""
    S = S or load_summary()
    rates = {}
    for name in kb.TEST_ORDER:
        for bc in BCS:
            pts = [(N, S.get(f"diff/{name}/{bc}/N{N}")) for N in NS]
            pts = [(N, e["snaps"][-1]["L1_Tr"]) for N, e in pts if e and e.get("status") == "ok"]
            if len(pts) >= 2:
                N, E = np.array(pts).T
                p = np.polyfit(np.log(N), np.log(E), 1)[0]
                rates[f"{name}/{bc}"] = dict(N=N.tolist(), L1=E.tolist(), order=float(-p))
    S = load_summary()
    S["convergence"] = rates
    save_summary(S)
    return rates


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ode", "diff", "conv", "rates"])
    ap.add_argument("--N", type=int, nargs="+", default=[1000])
    ap.add_argument("--bc", nargs="+", default=list(BCS))
    ap.add_argument("--tests", nargs="+", default=kb.TEST_ORDER)
    ap.add_argument("--budget_s", type=float, default=300)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.what == "ode":
        ode_all(a.force)
    elif a.what in ("diff", "conv"):
        Ns = NS if a.what == "conv" else a.N
        for N in Ns:
            for name in a.tests:
                for bc in a.bc:
                    diff_one(name, N, bc, a.budget_s, a.force)
        conv_rates()
    else:
        print(json.dumps(conv_rates(), indent=1))
