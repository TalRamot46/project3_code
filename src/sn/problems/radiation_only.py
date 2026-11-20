"""Radiation-only (static mesh) versions of the paper's Tests 1-6 (plan milestone S5).

The case and mesh are those of the full rad-hydro comparison
(rad_hydro_sim.verification.imc_vs_diffusion.HYDRO_CASES: preset, cells, mesh
options, domain), with the hydro frozen: scenario="radiation_only".  S_N and
diffusion then run on the identical mesh and dt sequence (dt_ramp_max: the dt
does not depend on the radiation field).
"""
from __future__ import annotations

from dataclasses import replace

TESTS = {f"test{k}": f"test{k}_full" for k in range(1, 7)}
# The plan's mapping of Tests 3-6 (confirmed by the presets): 3 Au omega=+0.5, 4 Au omega=-0.5, 5 Cu, 6 Al.
DESCRIPTION = {"test1": r"Test 1 (Au, $\tau=0$)", "test2": r"Test 2 (Au, $\tau=158/1285$)",
               "test3": r"Test 3 (Au, $\omega=+0.5$)", "test4": r"Test 4 (Au, $\omega=-0.5$)",
               "test5": r"Test 5 (Cu)", "test6": r"Test 6 (Al)"}


def spec(test: str):
    from rad_hydro_sim.verification.imc_vs_diffusion import HYDRO_CASES
    return HYDRO_CASES[TESTS[test]]


def case(test: str, t_end: float = 2e-9, scenario: str = "radiation_only"):
    from rad_hydro_sim.verification.imc_vs_diffusion import _hydro_case
    return replace(_hydro_case(spec(test), t_end), scenario=scenario)


def config_items(test: str) -> dict:
    """SimulationConfig items every solver shares for this test (cells, mesh, dt sequence)."""
    s = spec(test)
    return dict(N=s.N, dt_ramp_max=s.dt_max, **dict(s.config))
