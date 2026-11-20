"""S5/S6: S_N inside rad_hydro_sim (radiation_solver="sn")."""
import os
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("TQDM_DISABLE", "1")

MATCHED = dict(material_update="conservative", right_rad_bc="marshak_vacuum",
               rad_energy_per_mass=True, hydro_energy="compatible")


def _run(case, **cfg):
    from hydro_sim.problems.simulation_config import SimulationConfig
    from rad_hydro_sim.simulation.iterator import simulate_rad_hydro
    return simulate_rad_hydro(case, SimulationConfig(show_plot=False, energy_diagnostics=True,
                                                     store_every=10**9, **cfg))


def test_hydro_only_bit_identical():
    from rad_hydro_sim.problems import presets_config as P
    case = replace(P.PRESET_TEST_CASES[P.PRESET_PAPER_TEST1], scenario="hydro_only", t_sec_end=5e-11,
                   P0_Barye=1e12)
    a = _run(case, N=60, radiation_solver="diffusion", **MATCHED)[1]
    b = _run(case, N=60, radiation_solver="sn", **MATCHED)[1]
    for key in ("x", "u", "rho", "p", "e_material"):
        assert np.array_equal(getattr(a, key), getattr(b, key)), key


@pytest.mark.parametrize("scenario", ["radiation_only", "full_rad_hydro"])
@pytest.mark.parametrize("scheme", ["dd", "ld"])
def test_energy_budget_closes(scenario, scheme):
    from rad_hydro_sim.problems import presets_config as P
    key = P.PRESET_PAPER_TEST1_RADIATION_ONLY if scenario == "radiation_only" else P.PRESET_PAPER_TEST1
    case = replace(P.PRESET_TEST_CASES[key], t_sec_end=1e-10)
    _, state, meta, _ = _run(case, N=80, dt_ramp_max=2e-12, radiation_solver="sn", sn_n_mu=8,
                             sn_scheme=scheme, **MATCHED)
    assert np.max(np.abs(meta["energy_budget"]["relative_error"])) < 1e-11
    assert meta["sn"]["max_ledger_error"] < 1e-12
    assert np.all(state.e_material > 0)


def test_sn_close_to_diffusion_in_thick_test1():
    """Thick-limit consistency (derivation 8.4): radiation-only Test 1 heat fronts within 2%."""
    from rad_hydro_sim.problems import presets_config as P
    case = replace(P.PRESET_TEST_CASES[P.PRESET_PAPER_TEST1_RADIATION_ONLY], t_sec_end=3e-10)
    case = replace(case, x_max=1e-2 / case.rho0)
    fronts = []
    for solver in ("diffusion", "sn"):
        _, st, _, _ = _run(case, N=200, dt_ramp_max=2e-12, radiation_solver=solver, **MATCHED)
        m = np.cumsum(st.m_cells)
        fronts.append(np.interp(0.3 * st.T_material[0], st.T_material[::-1], m[::-1]))
    assert abs(fronts[1] / fronts[0] - 1) < 0.02
