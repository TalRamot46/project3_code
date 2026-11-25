"""The relay start: a run saves its full state at a time, and a second run continues from it."""
from dataclasses import replace

import numpy as np

from hydro_sim.problems.simulation_config import SimulationConfig
from rad_hydro_sim.simulation.iterator import initialize_problem, simulate_rad_hydro
from rad_hydro_sim.verification import imc_vs_diffusion as ivd


def _case_cfg(tmp_path, t_end):
    case = replace(ivd._hydro_case(ivd.HYDRO_CASES["test1_full"]), T_initial_Kelvin=30.0, t_sec_end=t_end)
    cfg = dict(N=60, store_every=50, show_plot=False, dt_ramp_max=2e-12, bath_drive="paper", **ivd.HYDRO_MATCHED)
    return case, cfg


def test_save_and_restart(tmp_path):
    path = tmp_path / "state.npz"
    case, cfg = _case_cfg(tmp_path, 2e-12)
    _, final, _, _ = simulate_rad_hydro(replace(case, chi=1000.0),
                                        SimulationConfig(**cfg, save_state_at=1.999e-12, save_state_path=str(path)))
    st = np.load(path)
    assert st["t"] >= 1.999e-12
    # the restarted state is the saved one
    relay = replace(case, initial_condition="from_state", t_sec_end=3e-12)
    state = initialize_problem(relay, SimulationConfig(**cfg, initial_state_path=str(path)))
    assert state.t == float(st["t"])
    for key in ("x", "u", "rho", "e_material", "T_rad", "E_rad"):
        assert np.array_equal(getattr(state, key), st[key])
    assert np.allclose(state.m_cells, st["m_cells"], rtol=1e-12)
    # and it runs on, with chi = 1
    _, after, _, _ = simulate_rad_hydro(relay, SimulationConfig(**cfg, initial_state_path=str(path)))
    assert after.t >= 3e-12 * (1 - 1e-9)
