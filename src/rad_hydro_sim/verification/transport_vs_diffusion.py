"""One command for the S_N comparison machine (md/plans/full_plan_sn_comparison.md, S11).

    python -m rad_hydro_sim.verification.transport_vs_diffusion [--tests test1 ...] [--skip-runs]

Regenerates, with every run cached under results/sn/*/runs (reused unless deleted):
  Phase A  kernel verification figures             results/sn/phase_a
  Phase B  radiation-only Tests 1-6, S_N vs diffusion  results/sn/phase_b
  Phase C  full rad-hydro Tests 1-6 (coarse)          results/sn/phase_c
  Phase D  N, mesh/scheme, Newton, dt studies         results/sn/phase_d
  Phase E  fine runs, paper figures with S_N error bands, attribution tables
                                                      results/sn/phase_e
The IMC runs come from rad_hydro_sim.verification.imc_vs_diffusion (results/imc_vs_diffusion).
"""
from __future__ import annotations

import argparse


def main(argv=None):
    from sn.problems.radiation_only import TESTS
    from sn.verification import phase_a, phase_b, phase_c, phase_d, phase_e

    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="*", default=list(TESTS))
    ap.add_argument("--skip-runs", action="store_true", help="figures and tables from cached runs only")
    args = ap.parse_args(argv)
    phase_a.main()
    phase_b.main(["--tests", *args.tests])
    phase_c.main(["--tests", *args.tests] + (["--figures-only"] if args.skip_runs else []))
    if not args.skip_runs:
        for study, tests in (("angle", ["test1", "test4", "test6"]), ("space", ["test1"]),
                             ("newton", ["test1", "test2"]), ("time", ["test1"])):
            phase_d.main(["--study", study, "--tests", *tests])
        phase_e.main(["--stage", "fine", "--tests", *args.tests])
    phase_d.main(["--study", "report"])
    phase_e.main(["--stage", "figures", "--tests", *args.tests])


if __name__ == "__main__":
    main()
