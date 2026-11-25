"""Overnight driver for the dual verification suite (resumable; safe to kill and rerun).

    cd src/validation_suite
    uv run python run_overnight.py                 # everything
    uv run python run_overnight.py --skip_A        # only Suite B (+ figures/docs/report)
    uv run python run_overnight.py --no_commit

Order:  A-ODE -> A-diffusion N=1000 -> A-convergence -> B-models -> B-1T -> B-mesh -> B-2T
        -> figures -> md tables -> LaTeX -> git commit on feat/validation-suite.
Every run is an entry of summary.json (status ok is skipped). Budgets: 300 s per rad-hydro call
(a run that needs longer is stored as "partial" and continued on the next pass; up to --passes
passes), 30 s soft target for ODE solves. Nothing raises past this file: failures are logged.
Log: results/validation_suite/overnight.log
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback

from vs_paths import RESULTS, REPO, MD

LOG = RESULTS / "overnight.log"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def step(name, fn):
    t0 = time.time()
    log(f"=== {name}")
    try:
        fn()
        log(f"=== {name} done ({time.time() - t0:.0f}s)")
    except Exception:  # noqa: BLE001
        log(f"=== {name} FAILED\n{traceback.format_exc()}")


def suite_A():
    import run_km_suite as A
    A.SUM.run = _logged(A.SUM.run)
    A.ode_all()
    for name in A.kb.TEST_ORDER:
        for bc in A.BCS:
            A.diff_one(name, 1000, bc)
    for N in A.NS:
        for name in A.kb.TEST_ORDER:
            for bc in A.BCS:
                A.diff_one(name, N, bc)
    A.conv_rates()


def suite_B(passes, budget_s):
    import run_garnier_line as B
    B.SUM.run = _logged(B.SUM.run)
    B.stage_models(list(B.LM.POINTS), list(B.EPS), False)
    jobs = B.jobs_1T(list(B.LM.POINTS), list(B.EPS)) + B.jobs_conv() + B.jobs_2T()
    for k in range(passes):
        B.stage_sims(jobs, budget_s, False)
        S = B.SUM.load()
        left = [key for key, v in S.items() if v.get("status") == "partial"]
        log(f"pass {k + 1}: {len(left)} partial runs left")
        if not left:
            break


def _logged(run):
    def wrapped(key, fn, force=False, log_=None):
        return run(key, fn, force, log=log)
    return wrapped


def figures():
    import plot_validation
    plot_validation.main()


def md_tables():
    import report_tables
    report_tables.main()


def latex():
    d = REPO.parent / "project3_docs" / "validation_report"
    if not (d / "main.tex").exists():
        log(f"no {d / 'main.tex'}; skipping LaTeX")
        return
    for k in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "main.tex"], cwd=d,
                           capture_output=True, text=True, timeout=300)
    log(f"pdflatex exit {r.returncode}" + ("" if r.returncode == 0 else ": " + r.stdout[-1500:]))


def commit():
    paths = ["src/validation_suite", "md/validation_suite", "results/validation_suite"]
    subprocess.run(["git", "add", *paths], cwd=REPO, check=False)
    msg = ("validation suite: overnight results (Suite A Krief-McClarren 2T, Suite B critical line)\n\n"
           "Automated commit by run_overnight.py")
    r = subprocess.run(["git", "commit", "-m", msg, "--", *paths], cwd=REPO, capture_output=True, text=True)   # only these paths
    log("git commit: " + (r.stdout.strip().splitlines()[0] if r.stdout.strip() else r.stderr.strip()[:300]))
    d = REPO.parent / "project3_docs"
    if (d / ".git").exists():
        subprocess.run(["git", "add", "validation_report"], cwd=d, check=False)
        r = subprocess.run(["git", "commit", "-m", "validation report: overnight build", "--", "validation_report"], cwd=d,
                           capture_output=True, text=True)
        log("docs commit: " + (r.stdout.strip().splitlines()[0] if r.stdout.strip() else r.stderr.strip()[:300]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_A", action="store_true")
    ap.add_argument("--skip_B", action="store_true")
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--budget_s", type=float, default=300)
    ap.add_argument("--no_commit", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    log(f"overnight start (python {sys.version.split()[0]})")
    if not a.skip_A:
        step("Suite A (Krief-McClarren 2T, frozen hydro)", suite_A)
    if not a.skip_B:
        step("Suite B (critical line)", lambda: suite_B(a.passes, a.budget_s))
    step("figures", figures)
    step("md tables", md_tables)
    step("LaTeX", latex)
    if not a.no_commit:
        step("git commit", commit)
    log(f"overnight end ({(time.time() - t0) / 60:.1f} min)")
