"""Paper I (generalized patching): the command line.  Run from the repo root (project3_code/).

    python src/continuation/paper1/run.py numbers                  # every number of the paper, recomputed / read back
    python src/continuation/paper1/run.py constants                # Table II: gamma, a_up, dPf/dg, eps, dp_f/p_f
    python src/continuation/paper1/run.py model test4 --cells 6000 # the model's shock masses (target with 6000 cells)
    python src/continuation/paper1/run.py compare test4 --mesh per_time   # model mesh sized per time (converged)
    python src/continuation/paper1/run.py sim test1 --refine 1.5   # rad-hydro rerun with 1.5x finer cells
    python src/continuation/paper1/run.py compare test1 --sim r1.5       # Table III for that run (full tag also works)
    python src/continuation/paper1/run.py figure test1 test4 --sims paper r1.5 r2
    python src/continuation/paper1/run.py convergence test4        # sim/model for every run and model resolution
    python src/continuation/paper1/run.py runs                     # what has been run so far
    python src/continuation/paper1/run.py paper-figures OUTDIR     # the paper's own figures (paper1_figures.py)

Defaults (cells, refine, chi, boundary, times) are in config.py.  Everything is written under
results/continuation/paper1/ (runs/, model/, compare/, figures/), each result with the settings that made it.
(With uv: `uv run python src/continuation/paper1/run.py ...`.)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402

MODEL_DIR, CMP_DIR, FIG_DIR = C.OUT / "model", C.OUT / "compare", C.OUT / "figures"


def _dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


# --------------------------------------------------------------------------- constants (Table II)
def cmd_constants(tests=None, quiet=False):
    import model as M
    rows = []
    for t in tests or C.TESTS:
        rows.append(M.constants(M.load_test(t), C.T_TABLE_NS))
    _dump(C.OUT / "constants.json", rows)
    if not quiet:
        print(f"\nTable II (first-order constants, eps and dp_f/p_f at {C.T_TABLE_NS:g} ns)")
        print(f"{'test':6s} {'omega':>6s} {'gamma':>7s} {'a_up':>7s} {'dPf/dg':>7s} {'eps':>6s} {'dpf/pf':>7s}"
              f" {'Pi-1 est':>8s} {'criterion':>9s}")
        for r in rows:
            print(f"{r['test']:6s} {r['omega']:6.2f} {r['gamma']:7.3f} {r['a_up']:7.3f} {r['dPf_dg']:7.3f} "
                  f"{r['eps']:6.3f} {100 * r['dpf_over_pf']:+6.2f}% {r['Pi_minus_1']:8.4f} {100 * r['criterion']:8.2f}%")
    return rows


# --------------------------------------------------------------------------- model (target side)
def model_path(test, cells, mesh):
    return MODEL_DIR / (f"{test}_n{cells}" + ("" if mesh == "single" else f"_{mesh}") + ".json")


def cmd_model(test, cells=None, drives=None, force=False, mesh=None):
    """Shock masses of S-M and of the model drives at the test's times; cached per (test, cells, mesh)."""
    import model as M
    cells = cells or C.MODEL["n_cells"]
    mesh = mesh or C.MODEL["mesh"]
    drives = drives or C.MODEL["drives"]
    path = model_path(test, cells, mesh)
    old = json.loads(path.read_text()) if path.exists() and not force else {}
    if old and all(d in old for d in drives):
        return old
    b = M.load_test(test)
    c = M.constants(b, C.T_TABLE_NS)
    tn = C.TESTS[test]["times"]
    out = dict(old, test=test, n_cells=cells, mesh=mesh, times_ns=tn, constants=c, model_settings=C.MODEL,
               m_f=[M.m_f(b, x * M.NS) for x in tn], patched=[M.m_s_patched(b, x * M.NS) for x in tn])
    out["eps"] = [a / s for a, s in zip(out["m_f"], out["patched"])]
    for d in drives:
        if d in old:
            continue
        w = time.time()
        out[d] = M.model_shock_mass(b, tn, d, cells, c, mesh)
        out[d + "_secs"] = time.time() - w
        print(f"  model {test} {d:8s} {cells} cells, mesh {mesh}: {out[d + '_secs']:.0f} s", flush=True)
    _dump(path, out)
    return out


# --------------------------------------------------------------------------- compare (Table III)
def cmd_compare(test, sim="paper", cells=None, quiet=False, mesh=None):
    import sims as S
    sim = S.resolve(test, sim)
    mo = cmd_model(test, cells, mesh=mesh)
    fr = S.sim_fronts(test, sim)
    rows = []
    for k, tn in enumerate(mo["times_ns"]):
        if tn not in fr:
            continue
        mh, ms = fr[tn]
        r = dict(t_ns=tn, eps=mo["eps"][k], sim_m_heat=mh, sim_m_shock=ms,
                 heat_sim_over_SM=mh / mo["m_f"][k], shock_sim_over_SM=ms / mo["patched"][k])
        for d in C.MODEL["drives"]:
            if d in mo:
                r[f"shock_sim_over_{d}"] = ms / mo[d][k]
        rows.append(r)
    out = dict(test=test, sim=sim, n_cells=mo["n_cells"], mesh=mo.get("mesh", "single"), rows=rows)
    _dump(CMP_DIR / (f"{test}__{sim}__n{mo['n_cells']}" + ("" if mo.get("mesh", "single") == "single" else "_" + mo.get("mesh", "single")) + ".json"), out)
    if not quiet:
        ds = [d for d in C.MODEL["drives"] if d in mo]
        print(f"\n{test}: shock mass sim/model  (sim = {sim}; model target {mo['n_cells']} cells, mesh {mo['mesh']})")
        print(f"{'t [ns]':>7s} {'eps':>6s} {'S-M':>7s} " + " ".join(f"{d:>8s}" for d in ds) + f" {'heat sim/S-M':>13s}")
        for r in rows:
            print(f"{r['t_ns']:7g} {r['eps']:6.3f} {r['shock_sim_over_SM']:7.4f} "
                  + " ".join(f"{r['shock_sim_over_' + d]:8.4f}" for d in ds) + f" {r['heat_sim_over_SM']:13.4f}")
    return out


# --------------------------------------------------------------------------- numbers
def cmd_numbers(cells=None):
    """Every number of Paper I that the code produces, with where it comes from."""
    R = C.RESULTS
    print("=" * 100 + "\nTable I: coupled vs patched on the gold critical line, t = 1 ns"
          "  [read from results/theory_extensions/poc1/runs/*.json, made by theory_extensions/poc1_scan.py]")
    print(f"{'point':10s} {'rho0':>6s} {'eps':>6s} {'ms cpl/pat':>10s} {'pf cpl/pat':>10s} {'Pi-1':>8s} {'Eq.(Pi)':>8s}")
    for name, a_up, a_p in (("tau0.4348", 8 / 23, 16 / 23), ("", 7 / 192, None)):
        for f in sorted((R / "theory_extensions/poc1/runs").glob(f"{name + '_' if name else ''}rho0_*.json"),
                        key=lambda p: -float(p.stem.split("rho0_")[1])):
            if not name and f.stem.startswith("tau"):
                continue
            d = json.loads(f.read_text())
            c, p = d["coupled"], d["patched"]
            ap = a_p if a_p is not None else _tau0_ap()
            eps_p = p["m_f"] / p["m_s"]
            print(f"{'tau=10/23' if name else 'tau=0':10s} {d['rho0']:6g} {c['m_f'] / c['m_s']:6.3f} "
                  f"{c['m_s'] / p['m_s']:10.4f} {c['p_f_heat'] / p['p_f']:10.4f} {p['p_at_mf'] / p['p_f'] - 1:8.4f} "
                  f"{-a_up * eps_p / (1 + ap):8.4f}")
    S = json.loads((R / "validation_suite/garnier_line/summary.json").read_text())
    rows = [v for k, v in S.items() if k.startswith("1T/") and k.endswith("/N1000")]
    print("\nFig. 4 / Sec. IV D: gold critical line G1-G5 vs rad-hydro (0.25 ns, chi = 1000, Dirichlet)"
          "  [results/validation_suite/garnier_line/summary.json, validation_suite/run_garnier_line.py]")
    print(f"{'point':6s} {'eps':>6s} {'ms sim/S-M':>10s} {'ms sim/cpl':>10s} {'p rms S-M':>9s} {'p rms cpl':>9s}")
    for v in sorted(rows, key=lambda v: (v["point"], v["eps_sim"])):
        print(f"{v['point']:6s} {v['eps_sim']:6.3f} {v['ms_sim_over_SM']:10.4f} {v['ms_sim_over_POC1']:10.4f} "
              f"{100 * v['p_rms_SM']:8.2f}% {100 * v['p_rms_POC1']:8.2f}%")
    print("\n" + "=" * 100)
    cons = cmd_constants()
    print("\nTable III / Fig. 6: shock mass sim/model against the paper's runs"
          "  [model: this package; sims: config.TESTS[...]['paper_sim']]")
    tab = {}
    for t in C.SHOCK_TESTS:
        tab[t] = cmd_compare(t, "paper", cells)
    print("\nSec. VI B criterion vs measured S-M error at 2 ns:")
    for r in cons:
        meas = next((1 - x["shock_sim_over_SM"] for x in tab.get(r["test"], {}).get("rows", []) if x["t_ns"] == 2), None)
        print(f"  {r['test']}: criterion {100 * r['criterion']:5.2f}%   measured "
              + ("   n/a" if meas is None else f"{100 * meas:5.2f}%"))


def _tau0_ap():
    sys.path.insert(0, str(HERE.parents[1] / "theory_extensions"))
    from critical_line import heat_exponents, AU
    return float(heat_exponents(**AU, tau=0)["a_p"])


# --------------------------------------------------------------------------- convergence
def cmd_convergence(test, write=True):
    """Shock mass sim/model at every time: (a) for every simulation of `test` (model at config cells),
    (b) for every model resolution computed so far (paper sim).  Writes a markdown table."""
    import sims as S
    n0 = C.MODEL["n_cells"]
    tags = ["paper"] + [t for t in S.list_runs() if t.startswith(test + "_")]
    cells = sorted({int(p.stem.split("_n")[1].split("_")[0]) for p in MODEL_DIR.glob(f"{test}_n*.json")})
    tn = C.TESTS[test]["times"]
    lines = [f"**{test}**, (a) simulation mesh (model target {n0} cells). Each cell: S-M / first order.", "",
             "| simulation | cells | " + " | ".join(f"{x:g} ns" for x in tn) + " |", "|---|---|" + "---|" * len(tn)]
    for tag in tags:
        cmp = cmd_compare(test, tag, n0, quiet=True)
        by = {r["t_ns"]: r for r in cmp["rows"]}
        j = S.RUNS / f"{tag}.json"
        nc = json.loads(j.read_text()).get("cells", "?") if j.exists() else "paper"
        lines.append(f"| {tag} | {nc} | " + " | ".join(
            f"{by[x]['shock_sim_over_SM']:.4f} / {by[x]['shock_sim_over_f1+jump']:.4f}" if x in by else "—" for x in tn) + " |")
    lines += ["", f"**{test}**, (b) model target resolution (paper's simulation): first order, sim/model.", "",
              "| target cells | mesh | " + " | ".join(f"{x:g} ns" for x in tn) + " |", "|---|---|" + "---|" * len(tn)]
    for mesh in ("single", "per_time"):
        for n in cells:
            if not model_path(test, n, mesh).exists():
                continue
            cmp = cmd_compare(test, "paper", n, quiet=True, mesh=mesh)
            by = {r["t_ns"]: r for r in cmp["rows"]}
            lines.append(f"| {n} | {mesh} | " + " | ".join(
                f"{by[x]['shock_sim_over_f1+jump']:.4f}" if x in by else "—" for x in tn) + " |")
    txt = "\n".join(lines)
    print(txt)
    if write:
        (C.OUT / f"convergence_{test}.md").write_text(txt + "\n")
    return txt


# --------------------------------------------------------------------------- figures
def cmd_figure(tests, sims=("paper",), cells=None, mesh=None):
    """m_s^sim / m_s^model against t for several simulations (e.g. the paper's run and finer ones)."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for test in tests:
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for k, sim in enumerate(sims):
            cmp = cmd_compare(test, sim, cells, quiet=True, mesh=mesh)
            t = np.array([r["t_ns"] for r in cmp["rows"]])
            col = f"C{k}"
            ax.plot(t, [r["shock_sim_over_SM"] for r in cmp["rows"]], "-o", color=col, ms=3, label=f"{sim}: S-M")
            ax.plot(t, [r["shock_sim_over_f1+jump"] for r in cmp["rows"]], "--o", color=col, ms=3, mfc="w",
                    label=f"{sim}: first order")
        ax.axhline(1, color="0.5", lw=0.5)
        ax.set_xscale("log"); ax.set_xlabel("t [ns]"); ax.set_ylabel(r"$m_s^{sim}/m_s^{model}$")
        ax.set_title(f"{test}: shock mass, model target {cmp['n_cells']} cells ({cmp.get('mesh', 'single')} mesh)", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        out = FIG_DIR / f"{test}_shock_vs_sims_{cmp.get('mesh', 'single')}.png"
        fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
        print(f"  wrote {out.relative_to(C.REPO)}")


def cmd_paper_figures(outdir, only=()):
    """The paper's figures, drawn by the original script (needs LaTeX for text.usetex)."""
    script = HERE.parent / "paper1_figures.py"
    subprocess.run([sys.executable, str(script), str(outdir), *only], check=True)


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("numbers").add_argument("--cells", type=int)
    sub.add_parser("constants").add_argument("tests", nargs="*")
    p = sub.add_parser("model"); p.add_argument("tests", nargs="+"); p.add_argument("--cells", type=int)
    p.add_argument("--mesh", choices=("single", "per_time"))
    p.add_argument("--drives", nargs="+", choices=("rigid", "f1", "f1+jump")); p.add_argument("--force", action="store_true")
    p = sub.add_parser("sim"); p.add_argument("tests", nargs="+")
    p.add_argument("--refine", type=float); p.add_argument("--chi", type=float)
    p.add_argument("--bc", choices=("Marshak", "Dirichlet")); p.add_argument("--t-end", type=float)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("compare"); p.add_argument("tests", nargs="+")
    p.add_argument("--sim", default="paper", help="'paper' (the paper's run), a tag from `run.py runs`, or r<refine>, e.g. r1.5")
    p.add_argument("--cells", type=int); p.add_argument("--mesh", choices=("single", "per_time"))
    p = sub.add_parser("figure"); p.add_argument("tests", nargs="+"); p.add_argument("--sims", nargs="+", default=["paper"])
    p.add_argument("--cells", type=int); p.add_argument("--mesh", choices=("single", "per_time"))
    sub.add_parser("convergence").add_argument("tests", nargs="+")
    sub.add_parser("runs")
    p = sub.add_parser("paper-figures"); p.add_argument("outdir"); p.add_argument("only", nargs="*")
    a = ap.parse_args(argv)

    if a.cmd == "numbers":
        cmd_numbers(a.cells)
    elif a.cmd == "constants":
        cmd_constants(a.tests or None)
    elif a.cmd == "model":
        for t in a.tests:
            mo = cmd_model(t, a.cells, a.drives, a.force, a.mesh)
            print(json.dumps({k: mo[k] for k in ("times_ns", "patched", *[d for d in C.MODEL["drives"] if d in mo])}))
    elif a.cmd == "sim":
        import sims as S
        for t in a.tests:
            S.run(t, a.refine, a.chi, a.bc, a.t_end, a.force)
    elif a.cmd == "compare":
        for t in a.tests:
            cmd_compare(t, a.sim, a.cells, mesh=a.mesh)
    elif a.cmd == "figure":
        cmd_figure(a.tests, a.sims, a.cells, a.mesh)
    elif a.cmd == "convergence":
        for t in a.tests:
            cmd_convergence(t)
    elif a.cmd == "runs":
        import sims as S
        print("paper (always available)")
        for tag in S.list_runs():
            j = S.RUNS / f"{tag}.json"
            info = json.loads(j.read_text()) if j.exists() else {}
            print(f"{tag:40s} {info.get('cells', '?'):>6} cells  {info.get('wall_s', float('nan')) / 60:6.1f} min")
    elif a.cmd == "paper-figures":
        cmd_paper_figures(a.outdir, a.only)


if __name__ == "__main__":
    main()
