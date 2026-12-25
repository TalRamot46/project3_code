import copy
import csv
import os
from functools import lru_cache
from typing import Any, Optional, Tuple
from dataclasses import replace

import numpy as np
from tqdm import tqdm

from menahem_new.subsonic_heat_wave_og import SubsonicHeatWave
from hydro_sim.core.eos import internal_energy_from_prho
from hydro_sim.core.geometry import planar
from hydro_sim.core.grid import cell_volumes, masses_from_initial_rho, make_nodes
from hydro_sim.core.integrator import compute_acceleration_nodes
from hydro_sim.core.state import RadHydroState
from hydro_sim.core.timestep import compute_dt_cfl, update_dt_relchange
from rad_hydro_sim.simulation.integrator import step_rad_hydro
from rad_hydro_sim.simulation.hydro_steps import kinetic_energy
from rad_hydro_sim.problems.RadHydroCase import RadHydroCase
from rad_hydro_sim.plotting.RadHydroHistory import RadHydroHistory
from rad_hydro_sim.simulation.radiation_step import (
    calculate_temperature_from_specific_energy,
    a_Kelvin,
    c as radiation_c,
    eV_to_erg,
    k_B,
)
from rad_hydro_sim.output_paths import get_rad_hydro_results_dir, sanitize_filename
from hydro_sim.problems.simulation_config import SimulationConfig
# from project3_code.verification import _build_mass_grid

def initialize_problem(case: RadHydroCase, config: SimulationConfig) -> RadHydroState:
    """Initialize the problem state based on the case and simulation type."""
    # Unpack parameters from case & config
    geom = case.geom
    d_dim = geom.alpha + 1          # 1 planar, 2 cylindrical, 3 spherical
    omega = case.omega
    # Finite enclosed mass requires omega < d (paper Sec. II), not omega < 1;
    # the tighter bound is only correct for planar symmetry.
    assert omega < d_dim, (
        f"Error: omega must be less than d ({d_dim}) for the enclosed mass to be finite"
    )

    # Spatial grid: refined near x=0 for omega != 0, uniform for omega == 0.
    # A driven ablation surface needs that refinement graded in mass rather
    # than in space; see RadHydroCase.has_ablation_surface.
    mesh = getattr(config, "mesh", "default")
    if mesh == "uniform_mass":
        # Phase C 1/2: every cell the same initial mass, for rho0 x^-omega (planar), as the
        # omega = 0 cases already have.  The default refinement crowds the cells next to
        # m = 0 (omega = -0.5: 628 of 1397 cells in the first 1e-5 g/cm^2, 0.06 mg/cm^2
        # cells across the shock).
        if geom.alpha != 0 or case.x_min != 0.0:
            raise NotImplementedError("mesh='uniform_mass' is implemented for planar x_min = 0 only.")
        m_total = case.rho0 * case.x_max ** (1.0 - omega) / (1.0 - omega)
        m_nodes = np.linspace(0.0, m_total, config.N + 1)
        x_nodes = ((1.0 - omega) * m_nodes / case.rho0) ** (1.0 / (1.0 - omega))
        x_nodes[-1] = case.x_max
    elif mesh == "default":
        x_nodes = make_nodes(
            case.x_min, case.x_max, config.N, omega=omega, d=d_dim,
            refine_by_mass=case.has_ablation_surface,
        )
    elif mesh == "log_mass":
        # A self-similar mesh for a self-similar start (md/misalignment/03_startup.md): the
        # cell mass grows by a fixed factor per cell from a very thin first cell, dm ~ (g - 1) m.
        # The ablated layer of the solution has no scale at t -> 0, so on a mesh with equal
        # surface cells it is thinner than one cell at first and the early shock is overdriven;
        # here it spans ~ln(m_f / m_1) / (g - 1) cells once the first cells are ablated.
        # config.log_mass_segments: (growth, cap, until) per segment, see _log_mass_nodes.
        if geom.alpha != 0 or case.x_min != 0.0:
            raise NotImplementedError("mesh='log_mass' is implemented for planar x_min = 0 only.")
        x_nodes = _log_mass_nodes(case, float(config.log_mass_first), config.log_mass_segments)
    else:
        raise ValueError(f"mesh must be 'default', 'uniform_mass' or 'log_mass', got {mesh!r}")
    max_cell_mass = getattr(config, "max_cell_mass", None)
    if max_cell_mass is not None and mesh != "log_mass":
        x_nodes = _cap_cell_masses(x_nodes, case, geom, float(max_cell_mass))
    x_cells = 0.5 * (x_nodes[:-1] + x_nodes[1:])

    # Cell masses of rho(r) = rho0 r^-omega, integrated over the true volume
    # element of this geometry: m = beta * rho0 * int r^(alpha-omega) dr.
    # For planar (alpha=0, beta=1) this reduces to the 1D expression.
    expo = geom.alpha + 1.0 - omega
    if expo != 0.0:
        m_cells_analytic = (geom.beta * case.rho0 / expo) * (
            x_nodes[1:]**expo - x_nodes[:-1]**expo
        )
    else:
        x_nodes_non_zero = np.where(x_nodes == 0.0, 1e-30, x_nodes)
        m_cells_analytic = geom.beta * case.rho0 * np.log(
            x_nodes_non_zero[1:] / x_nodes_non_zero[:-1]
        )

    rho = m_cells_analytic / cell_volumes(x_nodes, geom)
    p = np.zeros_like(x_cells)
    u = np.zeros_like(x_nodes)
    e = np.zeros_like(x_cells)
    T_material = np.zeros_like(x_cells) # will be changed according to the initial condition!
    T_rad = np.zeros_like(x_cells)
    E_rad= np.zeros_like(x_cells)

    if case.initial_condition == "temperature, density":
        assert case.T_initial_Kelvin is not None
        assert case.rho0 is not None
        T_material = np.full_like(x_cells, case.T_initial_Kelvin)
        e = case.f_Kelvin * T_material**case.beta_Rosen * rho**(-case.mu)
        if getattr(config, "subtract_radiation_energy", False):
            # Manuscript Eq. um_def: Rosen's e is matter + equilibrium radiation.
            e = e - a_Kelvin * T_material**4 / rho
        p = (case.r + 1) * rho * e  # Ideal gas EOS
        T_rad = T_material.copy()
        E_rad = a_Kelvin * T_rad**4
    elif case.initial_condition == "analytic_supersonic_instantaneous":
        # Seed the exact self-similar profile at t = case.t_sec_start. The
        # instantaneous-point-source solution already carries its full energy
        # Q at every t > 0, so a cold start would contradict it.
        from menahem_new.supersonic_instantaneous_analytic import (
            SupersonicInstantaneousAnalytic,
        )
        assert case.t_sec_start > 0.0, (
            "initial_condition='analytic_supersonic_instantaneous' requires "
            "t_sec_start > 0 (the exact profile is a delta function at t = 0)."
        )
        amplitude = (
            {"Q": float(case.Q_point_source)}
            if case.Q_point_source is not None
            else {"T0_Kelvin": case.T0_Kelvin}
        )
        seed_solver = SupersonicInstantaneousAnalytic(
            g=case.g_Kelvin, alpha=case.alpha, lambdap=case.lambda_,
            f=case.f_Kelvin, beta=case.beta_Rosen, mu=case.mu,
            rho0=case.rho0, omega=case.omega,
            d=d_dim, **amplitude,
        )
        T_material = np.asarray(
            seed_solver.temperature_profile(x_cells, case.t_sec_start), dtype=float
        )
        T_material = np.maximum(T_material, case.T_initial_Kelvin)
        e = case.f_Kelvin * T_material**case.beta_Rosen * rho**(-case.mu)
        p = (case.r + 1) * rho * e
        T_rad = T_material.copy()
        E_rad = a_Kelvin * T_rad**4
    elif case.initial_condition == "pressure, velocity, density":
        p = np.full_like(x_cells, case.p0)
        u = np.full_like(x_nodes, case.u0)
        e = internal_energy_from_prho(p, rho, case.r+1)
        T_material = calculate_temperature_from_specific_energy(e, rho, case.f_Kelvin, case.beta_Rosen, case.mu)
        T_rad = T_material.copy()
        E_rad = a_Kelvin * T_rad**4
    elif case.initial_condition == "analytic_ablation":
        # The cold target at T_initial, overwritten up to the shock by the semi-analytic
        # AblationSolver at t_sec_start (see _seed_ablation_profile).
        assert case.T_initial_Kelvin is not None
        e_cold = case.f_Kelvin * case.T_initial_Kelvin**case.beta_Rosen * rho**(-case.mu)
        if getattr(config, "seed_shock_on_face", False):
            case = replace(case, t_sec_start=_start_with_shock_on_face(case, x_nodes))
        smear = config.sigma_visc if getattr(config, "seed_shock_smeared", False) else None
        rho, e, u, x_nodes = _seed_ablation_profile(case, x_nodes, rho, e_cold, smear_shock=smear)
        p = case.r * rho * e
        T_material = calculate_temperature_from_specific_energy(e, rho, case.f_Kelvin, case.beta_Rosen, case.mu)
        T_rad = T_material.copy()
        E_rad = a_Kelvin * T_rad**4

    elif case.initial_condition == "from_state":
        # A state saved by an earlier run (SimulationConfig.save_state_at): mesh, velocities, density,
        # specific energy and radiation as they were; the run continues from its time.
        st = np.load(config.initial_state_path)
        x_nodes = np.asarray(st["x"], dtype=float)
        u = np.asarray(st["u"], dtype=float)
        rho = np.asarray(st["rho"], dtype=float)
        e = np.asarray(st["e_material"], dtype=float)
        T_material = np.asarray(st["T_material"], dtype=float)
        T_rad = np.asarray(st["T_rad"], dtype=float)
        E_rad = np.asarray(st["E_rad"], dtype=float)
        p = case.r_of(T_material) * rho * e
        x_cells = 0.5 * (x_nodes[:-1] + x_nodes[1:])
        case = replace(case, t_sec_start=float(st["t"]))
    if getattr(config, "subtract_radiation_energy", False) and case.initial_condition != "temperature, density":
        raise NotImplementedError("subtract_radiation_energy needs initial_condition='temperature, density'.")

    q = np.zeros_like(x_cells)

    # Initialize mass cells and node positions
    V = cell_volumes(x_nodes, geom)
    m_cells = masses_from_initial_rho(x_nodes, rho, geom)

    a = np.zeros_like(x_nodes)

    state = RadHydroState(
        t=float(case.t_sec_start), x=x_nodes, u=u, a=a, V=V, rho=rho,
        e_material=e, p=p, q=q, m_cells=m_cells,
        T_material=T_material, T_rad=T_rad, E_rad=E_rad,
    )
    return state


def _cap_cell_masses(x_nodes: np.ndarray, case: RadHydroCase, geom, max_cell_mass: float,
                     growth: float = 1.05) -> np.ndarray:
    """Limit the cell mass to max_cell_mass, with a smooth transition (Phase C 1/2).

    The given mesh is kept up to its first cell heavier than the cap: those cells, the default
    graded mesh's thin surface cells, set the time step.  From there the cell mass grows by at
    most `growth` per cell up to the cap, and stays at the cap to the end; the last cell takes
    the remainder.  (Splitting each heavy cell into whole pieces instead left neighbours with
    mass ratios down to 0.5, and the Lagrangian hydro made density spikes at those jumps.)
    Planar, x_min = 0, rho0 x^-omega: m(x) = rho0 x^(1-omega) / (1-omega).
    """
    if geom.alpha != 0 or case.x_min != 0.0:
        raise NotImplementedError("max_cell_mass is implemented for planar x_min = 0 only.")
    w = case.omega
    m_nodes = case.rho0 * x_nodes ** (1.0 - w) / (1.0 - w)
    dm = np.diff(m_nodes)
    heavy = np.flatnonzero(dm > max_cell_mass)
    if not heavy.size:
        return x_nodes
    j = int(heavy[0])                          # keep nodes 0..j
    m_new, size, m_total = list(m_nodes[:j + 1]), dm[j - 1] if j > 0 else max_cell_mass, m_nodes[-1]
    while m_new[-1] < m_total:
        size = min(max_cell_mass, size * growth)
        m_new.append(min(m_new[-1] + size, m_total))
    if len(m_new) > j + 2 and m_new[-1] - m_new[-2] < 0.5 * size:
        m_new.pop(-2)                          # merge a sliver into the last cell
    m_new = np.asarray(m_new)
    x_new = ((1.0 - w) * m_new / case.rho0) ** (1.0 / (1.0 - w))
    x_new[: j + 1] = x_nodes[: j + 1]
    x_new[-1] = x_nodes[-1]
    return x_new


def _log_mass_nodes(case: RadHydroCase, first: float, segments) -> np.ndarray:
    """Nodes of mesh='log_mass'.  The first cell has mass `first`; in each segment
    (growth, cap, until) the cell mass grows by `growth` per cell up to `cap`, until the
    cumulative mass passes `until` (the last segment runs to the end of the domain).
    Planar, x_min = 0, rho0 x^-omega: m(x) = rho0 x^(1-omega) / (1-omega)."""
    if not first > 0.0:
        raise ValueError("mesh='log_mass' needs log_mass_first > 0")
    w = case.omega
    m_total = case.rho0 * case.x_max ** (1.0 - w) / (1.0 - w)
    segments = [tuple(float(v) for v in seg) for seg in segments]
    m_nodes, size = [0.0], first
    for i, (growth, cap, until) in enumerate(segments):
        end = m_total if i == len(segments) - 1 else min(until, m_total)
        while m_nodes[-1] < end:
            m_nodes.append(min(m_nodes[-1] + size, m_total))
            size = min(size * growth, cap)
    if len(m_nodes) > 3 and m_nodes[-1] - m_nodes[-2] < 0.5 * (m_nodes[-2] - m_nodes[-3]):
        m_nodes.pop(-2)                        # merge a sliver into the last cell
    x_nodes = ((1.0 - w) * np.asarray(m_nodes) / case.rho0) ** (1.0 / (1.0 - w))
    x_nodes[-1] = case.x_max
    return x_nodes


def _ablation_cache_key(case: RadHydroCase) -> tuple:
    return (*_subsonic_heat_wave_cache_key(case), float(case.rho0), float(case.omega))


@lru_cache(maxsize=None)
def _get_ablation_solver(cache_key: tuple):
    """The semi-analytic AblationSolver (heat + shock, one EOS) of a case; ~10 s to build."""
    from menahem_new.ablation_solver_og import AblationSolver

    Tb, tau, g, alpha, lambdap, f, beta, mu, r, rho0, omega = cache_key
    return AblationSolver(
        Tb=Tb * (1. / 1e-9)**tau, tau=tau, g=g, alpha=alpha, lambdap=lambdap,
        f_heat=f, beta_heat=beta, mu_heat=mu, gamma_heat=r + 1.0, rho0=rho0, omega=omega,
        f_shock=f, beta_shock=beta, mu_shock=mu, gamma_shock=r + 1.0,
    )


def _start_with_shock_on_face(case: RadHydroCase, x_nodes: np.ndarray) -> float:
    """The start time nearest case.t_sec_start at which the solver's shock is on a cell face.

    A cell that holds the seeded shock starts as a mixture of shocked and cold matter; the
    shock re-forms inside it and the cell keeps a wrong entropy (rho -31% in Test 3).  The
    shocked mass is a power law of time, so the time at which it equals a node's mass is exact.
    """
    t0 = float(case.t_sec_start)
    w = float(case.omega)
    shock = _get_ablation_solver(_ablation_cache_key(case)).shock_solver
    m_nodes = case.rho0 * x_nodes**(1.0 - w) / (1.0 - w)
    m_shock = float(np.ravel(shock.shocked_mass(time=t0))[0])
    power = np.log(float(np.ravel(shock.shocked_mass(time=2.0 * t0))[0]) / m_shock) / np.log(2.0)
    k = int(np.argmin(np.abs(m_nodes - m_shock)))
    # a hair before the node, so the node itself counts as ahead of the shock
    return t0 * (m_nodes[k] * (1.0 - 1e-10) / m_shock) ** (1.0 / power)


def _seed_ablation_profile(case: RadHydroCase, x_nodes: np.ndarray, rho_cold: np.ndarray,
                           e_cold: np.ndarray, n_sub: int = 8, smear_shock=None):
    """(rho, e, u, x_nodes) of the semi-analytic ablation solution at case.t_sec_start.

    initial_condition="analytic_ablation" starts the run from the AblationSolver's profile
    instead of a cold target at t = 0.  The solution is singular at t -> 0 (the ablation
    pressure goes as t^c3 with c3 < 0, and so does the bath), and while the ablated layer
    is thinner than a surface cell no mesh can follow it: the first cell is heated as a
    block, the early shock is overdriven, and the entropy it leaves is carried with the
    mass for the rest of the run (md/misalignment/04_analytic_start.md).  Seeding at a t0
    where the layer spans many cells skips that start.

    The mesh keeps its cells' masses (the nodes of the cold mesh, in mass).  The nodes behind
    the analytic shock move to the solution's positions and velocities (the surface node to
    its boundary), so every cell's volume, and with its mass its density, is the solution's
    exactly; ahead of the shock the cold target is untouched.  The specific energy is the
    solution's average over the cell's mass, sampled at n_sub points, so the cell holds the
    solution's internal energy; in the cell that holds the shock, the sub-points ahead of it
    take the cold target's.  The cell that holds the heat front mixes the hot layer and the
    dense shocked matter; for this EOS (p V = r E) the mixture keeps their common pressure.
    smear_shock (the viscosity coefficient, or None): spread the shock over the scheme's own
    shock width, see _smear_seeded_shock; needs the shock on a cell face.
    Planar, x_min = 0.
    """
    if case.geom.alpha != 0 or case.x_min != 0.0:
        raise NotImplementedError("initial_condition='analytic_ablation' is implemented for planar x_min = 0 only.")
    t0 = float(case.t_sec_start)
    assert t0 > 0.0, "initial_condition='analytic_ablation' requires t_sec_start > 0"
    w = float(case.omega)
    solver = _get_ablation_solver(_ablation_cache_key(case))
    m_nodes = case.rho0 * x_nodes**(1.0 - w) / (1.0 - w)
    dm = np.diff(m_nodes)
    m_heat = float(solver.heat_solver.ablated_mass(time=t0))
    m_shock = float(np.ravel(solver.shock_solver.shocked_mass(time=t0))[0])

    def solve(mass):
        # AblationSolver.solve needs > 2 points past the heat front; pad with some, then drop them
        lo = max(float(mass[-1]), m_heat)
        pad = lo + (m_shock - lo) * np.array([0.25, 0.5, 0.75])
        out = solver.solve(mass=np.concatenate((mass, pad)), time=t0)
        return {key: (np.asarray(val)[:mass.size] if np.ndim(val) else val) for key, val in out.items()}

    # nodes: 0..k-1 lie behind the shock
    k = int(np.searchsorted(m_nodes, m_shock))
    x_new = x_nodes.copy()
    if k > 1:
        sol = solve(m_nodes[1:k])
        x_new[1:k] = sol["position"]
    else:
        sol = solve(np.array([0.5 * dm[0]]))
    if k > 0:
        # boundary_position is in the heat solution's frame; its positions are shifted by heat_position
        x_new[0] = sol["boundary_position"] + sol["heat_position"]
    rho = dm / np.diff(x_new)
    rho[k:] = rho_cold[k:]                     # cells wholly ahead of the shock: the cold target as it was

    # sub-cell points (n_sub per cell, equal masses); the cold target ahead of the shock
    assert n_sub % 2 == 0
    m_sub = m_nodes[:-1, None] + dm[:, None] * ((np.arange(n_sub) + 0.5) / n_sub)[None, :]
    behind = m_sub < m_shock
    seeded = behind.any(axis=1)
    x_sub = ((1.0 - w) * m_sub / case.rho0)**(1.0 / (1.0 - w))
    e_sub = case.f_Kelvin * case.T_initial_Kelvin**case.beta_Rosen * (case.rho0 * x_sub**(-w))**(-case.mu)
    u_sub = np.zeros_like(m_sub)
    s = solve(m_sub[behind])
    e_sub[behind] = s["pressure"] / (case.r * s["density"])
    u_sub[behind] = s["velocity"]

    # specific energy: the mass average over each cell
    e = e_cold.copy()
    e[seeded] = np.mean(e_sub[seeded], axis=1)
    # node velocity: the mass average over the node's half-cells, which keeps the momentum.
    # Point values would overweight the fast blow-off at the surface, where u falls steeply
    # across the first cells.  The surface node carries the whole first cell in the momentum
    # update (hydro_steps.node_masses) but stands for its first half only, so it takes the
    # velocity that gives that half's kinetic energy instead.
    half = n_sub // 2
    left_half = u_sub[:, :half].mean(axis=1) * 0.5 * dm        # momentum in each cell's left half
    right_half = u_sub[:, half:].mean(axis=1) * 0.5 * dm
    u = np.zeros_like(x_nodes)
    u[0] = np.sign(left_half[0]) * np.sqrt(0.5 * np.mean(u_sub[0, :half]**2))
    u[1:-1] = (right_half[:-1] + left_half[1:]) / (0.5 * (dm[:-1] + dm[1:]))
    u[-1] = right_half[-1] / (0.5 * dm[-1])
    if smear_shock is not None:
        rho, e, u, x_new = _smear_seeded_shock(case, k, dm, rho, e, u, x_new, rho_cold, e_cold, float(smear_shock))
    return rho, e, u, x_new


def _smear_seeded_shock(case, k, dm, rho, e, u, x_nodes, rho_cold, e_cold, sigma_visc):
    """Spread the seeded shock (on the face of node k) over the cells the scheme itself uses.

    A sharp jump is not a state the scheme can carry: the artificial viscosity
    q = sigma rho (du)^2 holds a steady shock as half a sine in the specific volume, of width
    pi sqrt(2 sigma / (gamma + 1)) cells (2.96 for sigma = 1, gamma = 1.25).  Seeded sharp, the
    shock relaxes to that shape in its first steps and the cells it crosses meanwhile keep
    ~50% too much entropy.  Here the cells within that width take the sine's specific volume,
    V = eta V_cold with eta from V_shocked / V_cold to 1, and the energy and velocity of a
    steady shock at that compression (mass flux j, with the viscous stress in the momentum):
        e = e_cold + p_cold (V_cold - V) + j^2 (V_cold - V)^2 / 2,    u = j (V_cold - V).
    The sine is centred on the shock's face, so the zone keeps its width, mass and (to the
    cells' mass ratio) its momentum.
    """
    gamma = case.r + 1.0
    V1, V2 = 1.0 / rho_cold[k], 1.0 / rho[k - 1]
    c = V2 / (1.0 / rho_cold[k - 1])                         # the shocked compression, ~ (gamma-1)/(gamma+1)
    p1, p2 = case.r * rho_cold[k] * e_cold[k], case.r * rho[k - 1] * e[k - 1]
    j2 = (p2 - p1) / (V1 - V2)
    kappa = np.sqrt((gamma + 1.0) / (2.0 * sigma_visc))      # phase per cell

    def eta(offset):                                         # V / V_cold at `offset` cells from the face
        return 0.5 * (1.0 + c) + 0.5 * (1.0 - c) * np.sin(np.clip(kappa * offset, -0.5 * np.pi, 0.5 * np.pi))

    rho, e, u, x = rho.copy(), e.copy(), u.copy(), x_nodes.copy()
    reach = int(np.ceil(0.5 * np.pi / kappa + 0.5))
    cells = [i for i in range(k - reach, k + reach) if c < eta(i - k + 0.5) < 1.0]
    u2 = u[cells[0]]                                         # the solution's velocity behind the zone
    for i in cells:
        V_cold = 1.0 / rho_cold[i]
        V = eta(i - k + 0.5) * V_cold
        e[i] = e_cold[i] + p1 * (V_cold - V) + 0.5 * j2 * (V_cold - V)**2
        if i != cells[-1]:
            x[i + 1] = x[i] + V * dm[i]                      # the last cell takes what is left
    for n in range(cells[0], cells[-1] + 2):
        if c < eta(n - k) < 1.0:
            u[n] = u2 * (1.0 - eta(n - k)) / (1.0 - c)
    zone = slice(cells[0], cells[-1] + 1)
    rho[zone] = dm[zone] / np.diff(x)[zone]
    assert np.all(np.diff(x) > 0.0)
    return rho, e, u, x


def _subsonic_heat_wave_cache_key(case: RadHydroCase) -> tuple[float, float, float, float, float, float, float, float, float]:
    return (
        float(case.T0_Kelvin if case.T0_Kelvin is not None else 0.0),
        float(case.tau),
        float(case.g_Kelvin),
        float(case.alpha),
        float(case.lambda_),
        float(case.f_Kelvin),
        float(case.beta_Rosen),
        float(case.mu),
        float(case.r),
    )


@lru_cache(maxsize=None)
def _get_subsonic_heat_wave_solver(cache_key: tuple[float, float, float, float, float, float, float, float, float]) -> SubsonicHeatWave:
    Tb, tau, g, alpha, lambdap, f, beta, mu, r = cache_key
    solver = SubsonicHeatWave(
        Tb=Tb * (1./1e-9)**tau,
        tau=tau,
        g=g,
        alpha=alpha,
        lambdap=lambdap,
        f=f,
        beta=beta,
        mu=mu,
        gamma=r + 1.0,
    )
    solver.find_xsi_f()
    return solver

def get_dimensionless_boundary_flux(case) -> Tuple[SubsonicHeatWave, float]:
    """Compute dimensionless boundary flux using only the SubsonicHeatWave dimensionless flux S.

    This function creates a `SubsonicHeatWave` solver, finds the correct
    self-similar front, evaluates the dimensionless profiles on a Lagrangian
    mass grid, extracts the dimensionless boundary flux `S[0]` and converts
    it to the physical bath temperature via
    `calc_T_bath_from_dimensionless_boundary_flux`.
    """
    solver = _get_subsonic_heat_wave_solver(_subsonic_heat_wave_cache_key(case))
    assert solver.xsi_f != None
    assert solver.Pf != None

    xsi_vec = solver.get_xsi_grid(xsi_f=solver.xsi_f, fac=20.)    
    result= solver.get_self_similar_profiles(xsi_vec=xsi_vec)
    V, P, U, S = result["V"], result["P"], result["U"], result["S"]
    if S is None:
        dimensionless_boundary_flux = 0.0
    else:
        S_arr = np.asarray(S)
        dimensionless_boundary_flux = float(S_arr[0]) if S_arr.size > 0 else 0.0
    return solver, dimensionless_boundary_flux

def check_marshak(E_rad: np.ndarray, T_bath: float, F0_solver: float, F0_sim: float) -> dict[str, float]:
    """Return Marshak boundary quantities for monitoring."""
    E_bath = a_Kelvin * T_bath**4
    E_rad0 = float(E_rad[0]) if len(E_rad) > 0 else np.nan
    rhs = 0.5 * radiation_c * (E_bath - E_rad0)
    residual_solver = F0_solver - rhs
    residual_sim = F0_sim - rhs
    residual_solver_pct = 100.0 * abs(residual_solver) / max(abs(rhs), 1e-300)
    residual_sim_pct = 100.0 * abs(residual_sim) / max(abs(rhs), 1e-300)
    return {
        "F0_solver": float(F0_solver),
        "F0_sim": float(F0_sim),
        "E_bath": float(E_bath),
        "E_rad0": E_rad0,
        "residual_solver_pct": float(residual_solver_pct),
        "residual_sim_pct": float(residual_sim_pct),
    }


class MarshakMonitor:
    """Helper context manager for optional logging of Marshak boundary condition metrics."""

    def __init__(
        self,
        case_name: str,
        enabled: bool = False,
        full_diagnostics: bool = False,
    ):
        self.enabled = enabled
        self.full_diagnostics = full_diagnostics
        self._file = None
        self._writer = None

        if self.enabled:
            monitor_dir = get_rad_hydro_results_dir() / "monitor"
            monitor_dir.mkdir(parents=True, exist_ok=True)
            safe_case_name = sanitize_filename(case_name)
            monitor_path = monitor_dir / f"{safe_case_name}_marshak_monitor.csv"
            self._file = open(monitor_path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)

            if self.full_diagnostics:
                self._writer.writerow([
                    "time",
                    "T_left",
                    "T_surface",
                    "F0_solver",
                    "F0_sim",
                    "E_bath",
                    "E_rad0",
                    "residual_solver_pct",
                    "residual_sim_pct",
                    "LHS",
                ])
            else:
                self._writer.writerow(["time", "T_bath", "T_surface"])

    def record(
        self,
        t: float,
        T_bath: float,
        T_surface: float,
        *,
        state: Optional[RadHydroState] = None,
        solver: Optional[Any] = None,
        dimensionless_boundary_flux: float = 0.0,
        LHS: float = 0.0,
    ) -> None:
        if not self.enabled or self._writer is None or self._file is None:
            return

        if self.full_diagnostics and state is not None and solver is not None:
            F0_solver, _, _, _, _, _ = solver.get_boundary_flux(
                dimensionless_boundary_flux=dimensionless_boundary_flux, time=t
            )
            F0_sim = state.F_rad[1] if state.F_rad is not None and len(state.F_rad) > 0 else 0.0
            marshak = check_marshak(state.E_rad, T_bath, F0_solver, F0_sim)
            self._writer.writerow([
                f"{t:.16e}",
                f"{T_bath:.16e}",
                f"{T_surface:.16e}",
                f"{marshak['F0_solver']:.16e}",
                f"{marshak['F0_sim']:.16e}",
                f"{marshak['E_bath']:.16e}",
                f"{marshak['E_rad0']:.16e}",
                f"{marshak['residual_solver_pct']:.16e}",
                f"{marshak['residual_sim_pct']:.16e}",
                f"{LHS:.16e}",
            ])
        else:
            self._writer.writerow([
                f"{t:.16e}",
                f"{T_bath:.16e}",
                f"{T_surface:.16e}",
            ])
        self._file.flush()

    def close(self) -> None:
        if self._file is not None and not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def compute_adaptive_dt(
    step: int,
    t: float,
    t_end: float,
    dt_prev: float,
    state: RadHydroState,
    scenario: str,
    CFL: float,
    gamma: float,
    E_rad_last: np.ndarray,
    T_rad_last: np.ndarray,
    dt_ramp_max: Optional[float] = None,
    dt_first_frac: float = 1e-10,
) -> float:
    """Compute adaptive timestep for hydro, radiation, or coupled rad-hydro simulation steps.

    All bounds are expressed as fractions of ``t_end`` rather than absolute
    times. The previous absolute constants (1e-12 s here, 2e-15 s inside
    ``update_dt_relchange``) were chosen for nanosecond-scale problems and
    silently dominate on any case running far from that scale, pinning dt to
    a pure ``dt_prev * 1.1`` ramp regardless of how the solution is evolving.
    """
    dt_abs_cap = 1e-3 * t_end       # was 1e-12 s (== 1e-3 * t_end at t_end = 1 ns)
    dt_floor = 1e-6 * t_end         # was 2e-15 s (~2e-6 * t_end at t_end = 1 ns)

    if step <= 2:
        # Start far enough below t_end to resolve a singular initial layer.
        # For a power-law drive T(0,t) = T0 t^tau with tau < 0 the drive
        # diverges as t -> 0+, and that limit is what deposits the wave's
        # entire energy budget (the exact solution carries zero energy flux
        # at the origin for t > 0). Starting at 1e-6 * t_end misses ~9% of
        # the energy and leaves the heat front correspondingly short; ~10
        # decades captures it to a few tenths of a percent.
        dt0 = dt_first_frac * t_end
        if t > 0.0:
            # Restarting from a seeded profile at t > 0: a self-similar wave
            # advances as r ~ t^(1/p), so the step must be small against the
            # *current* time, not against t_end. When t << t_end the t_end
            # scaling alone can hand back a first step larger than t itself,
            # which lurches the front forward and loses energy on step one.
            dt0 = min(dt0, 1e-3 * t)
        return min(dt0, t_end - t)

    if dt_ramp_max is not None and scenario != "hydro_only":
        # Phase B: a dt sequence that does not depend on E_rad / T_rad, so the
        # diffusion and IMC solvers step identically (IMC's E_rad is noisy).
        dt = min(dt_prev * 1.1, dt_ramp_max, t_end - t)
        if scenario == "full_rad_hydro":
            dt_cfl = compute_dt_cfl(state, gamma, CFL)
            if not np.isnan(dt_cfl):
                dt = min(dt, dt_cfl)
        return dt

    if scenario == "hydro_only":
        dt_cfl = compute_dt_cfl(state, gamma, CFL)
        if np.isnan(dt_cfl):
            dt_cfl = min(0.05 * t_end, dt_prev * 1.1, t_end - t, dt_abs_cap)
        dt = min(dt_cfl, 0.05 * t_end, dt_prev * 1.1, t_end - t)
    elif scenario == "radiation_only":
        dt_rel = update_dt_relchange(
            dt_prev, state.E_rad, E_rad_last, state.T_rad, T_rad_last, dtmin=dt_floor
        )
        dt = min(dt_rel, 0.05 * t_end, dt_prev * 1.1, t_end - t, dt_abs_cap)
    elif scenario == "full_rad_hydro":
        dt_cfl = compute_dt_cfl(state, gamma, CFL)
        dt_rel = update_dt_relchange(
            dt_prev, state.E_rad, E_rad_last, state.T_rad, T_rad_last, dtmin=dt_floor
        )
        dt = min(dt_cfl, dt_rel, 0.05 * t_end, dt_prev * 1.1, t_end - t)
        if np.isnan(dt):
            dt = min(0.05 * t_end, dt_prev * 1.1, t_end - t, dt_abs_cap)
    else:
        dt = min(0.05 * t_end, dt_prev * 1.1, t_end - t, dt_abs_cap)

    return dt


@lru_cache(maxsize=None)
def _bath_table(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """(t [s], T [K]) of a two-column bath table in ns and eV, padded to t = 0."""
    data = np.loadtxt(path)
    order = np.argsort(data[:, 0])
    t = data[order, 0] * 1e-9
    T = data[order, 1] * (eV_to_erg / k_B)
    if t[0] > 0.0:
        t = np.insert(t, 0, 0.0)
        T = np.insert(T, 0, T[0])
    return t, T


def tabulated_bath_temperature(path: str, t):
    """Bath temperature [K] at time t [s], linearly interpolated (Phase B)."""
    t_tab, T_tab = _bath_table(str(path))
    return np.interp(t, t_tab, T_tab)


@lru_cache(maxsize=None)
def _bath_correction_table(path: str, mtime: float) -> Tuple[np.ndarray, np.ndarray]:
    """(log10 t [s], factor) of a two-column bath correction file in ns.

    Cached by path and modification time: the calibration rewrites the same file each iteration.
    """
    data = np.loadtxt(path)
    order = np.argsort(data[:, 0])
    return np.log10(data[order, 0] * 1e-9), data[order, 1]


def bath_correction(path: str):
    """The calibration factor c(t) of a bath correction file, t in seconds (Phase C 1/2).

    Interpolated linearly in log t, and held constant before the first and after
    the last entry.
    """
    log_t, factor = _bath_correction_table(str(path), os.path.getmtime(path))

    def c(t):
        return np.interp(np.log10(np.maximum(t, 1e-30)), log_t, factor)
    return c


def bath_correction_for(case: RadHydroCase, config: SimulationConfig):
    """c(t) for config.bath_drive, or None for "paper" (the manuscript's bath).

    "calibrated" reads case.bath_correction (the surface temperature follows T_s(t));
    "calibrated_flux" reads the same path with the suffix _flux (the net energy flux into
    the slab follows the semi-analytic s(0, t)).
    """
    drive = getattr(config, "bath_drive", "paper")
    if drive == "paper":
        return None
    if drive not in ("calibrated", "calibrated_flux"):
        raise ValueError(f"bath_drive must be 'paper', 'calibrated' or 'calibrated_flux', got {drive!r}")
    path = bath_correction_path(case, drive)
    if path is None or not os.path.exists(path):
        raise ValueError(f"bath_drive={drive!r} but case {case.title!r} has no table at {path}; make one with "
                         "`python -m rad_hydro_sim.verification.imc_vs_diffusion --calibrate-bath --cases <case>`.")
    return bath_correction(path)


def bath_correction_path(case: RadHydroCase, drive: str):
    """The calibration table of a case for bath_drive "calibrated" or "calibrated_flux"."""
    base = getattr(case, "bath_correction", None)
    if base is None:
        return None
    if drive == "calibrated_flux":
        root, ext = os.path.splitext(base)
        return root + "_flux" + ext
    return base


def compute_boundary_temperatures(
    state: RadHydroState,
    rad_hydro_case: RadHydroCase,
    solver: Optional[SubsonicHeatWave] = None,
    correction=None,
) -> Tuple[float, float, float, RadHydroCase]:
    """Compute boundary conditions and surface temperatures for current simulation step.

    correction: optional c(t) multiplying the self-similar bath (bath_drive="calibrated").
    Returns (T_left, T_surface, T_bath, updated_rad_hydro_case).
    """
    T_bath = 0.0

    if (rad_hydro_case.scenario != "hydro_only" and rad_hydro_case.bc_type in ["Marshak", "Marshak_Menahem"]
            and getattr(rad_hydro_case, "bath_table", None)):
        # Phase B: tabulated bath (t [ns], T [eV]) instead of the self-similar relation.
        T_bath = float(tabulated_bath_temperature(rad_hydro_case.bath_table, state.t))
        T_surface = (state.E_rad[0] / a_Kelvin) ** 0.25
        T_left = T_bath
        updated_case = replace(rad_hydro_case, T_left=T_left)
    elif rad_hydro_case.scenario != "hydro_only" and rad_hydro_case.bc_type in ["Marshak", "Marshak_Menahem"]:
        assert solver is not None, "SubsonicHeatWave solver required for Marshak BC"
        T_bath = solver.Tbath(time=state.t + 1e-20)
        if correction is not None:
            T_bath = T_bath * float(correction(state.t + 1e-20))
        T_surface = (state.E_rad[0] / a_Kelvin) ** 0.25
        T_left = T_bath
        updated_case = replace(rad_hydro_case, T_left=T_left)
    else:  # Dirichlet or hydro_only
        if rad_hydro_case.T0_Kelvin is None or rad_hydro_case.T0_Kelvin == 0.0:
            T_surface = 0.0
        else:
            t_ns = state.t / 1e-9
            if t_ns == 0.0:
                T_surface = 0.0
            else:
                T_surface = rad_hydro_case.T0_Kelvin * (t_ns) ** rad_hydro_case.tau
        T_left = T_surface
        updated_case = rad_hydro_case

    return T_left, T_surface, T_bath, updated_case


def simulate_rad_hydro(
    rad_hydro_case: RadHydroCase,
    simulation_config: SimulationConfig,
    *,
    tqdm_line: int | None = None,
    tqdm_desc: str | None = None,
    mp_progress: Any = None,
    mp_progress_index: int | None = None,
    enable_monitoring: bool = False,
    full_monitoring: bool = False,
) -> tuple:
    """Activates the rad-hydro integrator for a given problem case and simulation type.

    Initializes the problem, executes the time integration loop, and returns final state and history.

    Parameters:
        rad_hydro_case: Physical case specification.
        simulation_config: Solver configuration parameters.
        tqdm_line: Line offset for multi-progress bars.
        tqdm_desc: Description for progress bar.
        mp_progress: Multiprocessing array for parallel progress updates.
        mp_progress_index: Index slot in mp_progress array.
        enable_monitoring: Flag to enable Marshak boundary monitoring file export (default False).
        full_monitoring: Flag to compute full diagnostics (residuals, fluxes) when monitoring is enabled.
    """
    state = initialize_problem(rad_hydro_case, simulation_config)
    state.a = compute_acceleration_nodes(
        state.x, state.p, state.q, state.m_cells, rad_hydro_case.geom, p_left=state.p[0], p_right=state.p[-1]
    )
    t_end = rad_hydro_case.t_sec_end

    solver = None
    dimensionless_boundary_flux = 0.0
    if (rad_hydro_case.scenario != "hydro_only" and rad_hydro_case.bc_type in ["Marshak", "Marshak_Menahem"]
            and not getattr(rad_hydro_case, "bath_table", None)):
        solver, dimensionless_boundary_flux = get_dimensionless_boundary_flux(rad_hydro_case)
        extrapolation = getattr(simulation_config, "bath_extrapolation", 2.0 / 3.0)
        if abs(extrapolation - 2.0 / 3.0) > 1e-12:      # the solver object is cached: change a copy
            solver = copy.copy(solver)
            solver.bath_B = solver.bath_B * extrapolation / (2.0 / 3.0)

    case_name = rad_hydro_case.title or rad_hydro_case.scenario or "rad_hydro_run"

    # Phase C 1/2: the manuscript's bath, or that bath times a calibration c(t).
    bath_factor = bath_correction_for(rad_hydro_case, simulation_config) if solver is not None else None

    # Phase B: optional IMC radiation solver and energy budget.
    # imc_solver holds the persistent transport solver: IMC, or S_N (same interface).
    imc_solver = None
    radiation_solver = getattr(simulation_config, "radiation_solver", "diffusion")
    if radiation_solver == "imc" and rad_hydro_case.scenario != "hydro_only":   # hydro_only has no radiation
        from imc.coupling.rad_hydro import IMCSolver
        imc_solver = IMCSolver(rad_hydro_case, simulation_config, state, bath_solver=solver,
                               bath_factor=bath_factor)
    elif radiation_solver == "sn" and rad_hydro_case.scenario != "hydro_only":
        from sn.hydro_step import SNSolver
        imc_solver = SNSolver(rad_hydro_case, simulation_config, state, bath_solver=solver,
                              bath_factor=bath_factor)
    track_energy = getattr(simulation_config, "energy_diagnostics", False)
    imc_E_rad_track = []          # IMC track-length E_rad at each stored frame
    budget = {k: [] for k in ("t", "E_material", "E_kinetic", "E_radiation",
                              "rad_in_left", "rad_out_right", "work_boundary",
                              "max_v_over_c", "tau_v_over_c")}
    cumulative = {"rad_in_left": 0.0, "rad_out_right": 0.0, "work_boundary": 0.0}

    def record_budget():
        budget["t"].append(state.t)
        budget["E_material"].append(float(np.sum(state.m_cells * state.e_material)))
        budget["E_kinetic"].append(kinetic_energy(state.u, state.m_cells))
        budget["E_radiation"].append(float(np.sum(state.E_rad * state.V)))
        for key, value in cumulative.items():
            budget[key].append(value)
        v_over_c, tau_v_over_c = relativistic_diagnostic(state, rad_hydro_case)
        budget["max_v_over_c"].append(v_over_c)
        budget["tau_v_over_c"].append(tau_v_over_c)

    # ---- history buffers ----
    times = []
    x_history, m_history = [], []
    RHOs, Ps, u_history, Es = [], [], [], []
    T_material_history, T_rad_history, E_rad_history = [], [], []

    def store_frame():
        x_cells = 0.5 * (state.x[:-1] + state.x[1:])
        u_cells = 0.5 * (state.u[:-1] + state.u[1:])
        m_coordinate = np.cumsum(state.m_cells)
        times.append(state.t)
        x_history.append(x_cells.copy())
        m_history.append(m_coordinate.copy())
        RHOs.append(state.rho.copy())
        Ps.append(state.p.copy())
        u_history.append(u_cells.copy())
        Es.append(state.e_material.copy())
        T_material_history.append(state.T_material.copy() if state.T_material is not None else np.zeros_like(state.rho))
        T_rad_history.append(state.T_rad.copy() if state.T_rad is not None else np.zeros_like(state.rho))
        E_rad_history.append(state.E_rad.copy() if state.E_rad is not None else np.zeros_like(state.rho))
        if imc_solver is not None:
            imc_E_rad_track.append(imc_solver.E_rad_track.copy())

    store_frame()
    if track_energy:
        record_budget()
    dt_prev = np.inf
    step = 0
    prev_E_rad, prev_T_rad = state.E_rad, state.T_rad

    use_mp_progress = mp_progress is not None and mp_progress_index is not None
    prog_slot = int(mp_progress_index) if use_mp_progress and mp_progress_index is not None else -1

    pbar_kw: dict = {"total": t_end}
    if use_mp_progress or os.environ.get("TQDM_DISABLE", "0") == "1":
        pbar_kw["disable"] = True
    if tqdm_line is not None and not use_mp_progress:
        pbar_kw["position"] = int(tqdm_line)
        pbar_kw["leave"] = True
        pbar_kw["mininterval"] = 0.25
        if tqdm_desc:
            pbar_kw["desc"] = tqdm_desc

    state_saved = False
    with MarshakMonitor(case_name, enabled=enable_monitoring, full_diagnostics=full_monitoring) as monitor, tqdm(**pbar_kw) as pbar:
        while state.t < t_end:
            dt = compute_adaptive_dt(
                step=step,
                t=state.t,
                t_end=t_end,
                dt_prev=dt_prev,
                state=state,
                scenario=rad_hydro_case.scenario,
                CFL=simulation_config.CFL,
                gamma=max(rad_hydro_case.r, getattr(rad_hydro_case, 'r_cold', None) or rad_hydro_case.r) + 1.0,
                E_rad_last=prev_E_rad,
                T_rad_last=prev_T_rad,
                dt_ramp_max=getattr(simulation_config, "dt_ramp_max", None),
                dt_first_frac=getattr(simulation_config, "dt_first_frac", 1e-10),
            )
            dt_prev = dt

            T_left, T_surface, T_bath, current_case = compute_boundary_temperatures(
                state=state, rad_hydro_case=rad_hydro_case, solver=solver, correction=bath_factor
            )

            step_diag = {} if track_energy else None
            new_state, LHS = step_rad_hydro(state, dt, current_case, simulation_config, T_left,
                                            imc_solver=imc_solver, diagnostics=step_diag)

            monitor.record(
                t=state.t,
                T_bath=T_bath,
                T_surface=T_surface,
                state=state,
                solver=solver,
                dimensionless_boundary_flux=dimensionless_boundary_flux,
                LHS=LHS,
            )

            pbar.update(new_state.t - state.t)
            prev_E_rad, prev_T_rad = state.E_rad, state.T_rad
            state = new_state
            if (getattr(simulation_config, "save_state_at", None) is not None and not state_saved
                    and state.t >= simulation_config.save_state_at):
                np.savez(simulation_config.save_state_path, t=state.t, x=state.x, u=state.u, rho=state.rho,
                         e_material=state.e_material, T_material=state.T_material, T_rad=state.T_rad,
                         E_rad=state.E_rad, m_cells=state.m_cells)
                state_saved = True
            if track_energy:
                cumulative["rad_in_left"] += dt * step_diag["F_left"]
                cumulative["rad_out_right"] += dt * step_diag["F_right"]
                cumulative["work_boundary"] += step_diag["W_boundary"]
                record_budget()
            if use_mp_progress:
                mp_progress[prog_slot] = min(1.0, float(state.t) / float(t_end))

            step += 1
            if (step % simulation_config.store_every) == 0:
                store_frame()

        if use_mp_progress:
            mp_progress[prog_slot] = 1.0

    if times[-1] != state.t:
        store_frame()

    history = RadHydroHistory(
        t=np.array(times),
        x=np.stack(x_history, axis=0),
        m=np.stack(m_history, axis=0),
        rho=np.stack(RHOs, axis=0),
        p=np.stack(Ps, axis=0),
        u=np.stack(u_history, axis=0),
        e=np.stack(Es, axis=0),
        T=np.stack(T_rad_history, axis=0),
        E_rad=np.stack(E_rad_history, axis=0),
        T_material=np.stack(T_material_history, axis=0),
    )

    x_cells = 0.5 * (state.x[:-1] + state.x[1:])
    meta = dict(case=rad_hydro_case, sim_type=simulation_config, geometry=rad_hydro_case.geom)
    if track_energy:
        meta["energy_budget"] = energy_budget_summary(budget)
    if imc_solver is not None:
        meta["sn" if radiation_solver == "sn" else "imc"] = imc_solver.summary()
        meta["imc_E_rad_track"] = np.stack(imc_E_rad_track, axis=0)   # same frames as history

    return x_cells, state, meta, history



def relativistic_diagnostic(state: RadHydroState, case: RadHydroCase, hot_fraction: float = 0.1):
    """(max |u|/c, sum of tau_j |u_j|/c over the heated cells): plan item A9.

    The O(v/c) terms that neither the manuscript nor the codes include matter
    only in the dynamic-diffusion regime, tau v/c >~ 1 (Mihalas & Mihalas).
    tau_j = rho kappa_R dx_j; the heated cells are those with T > hot_fraction
    T_max (the ablated region and its front).  u_j is the cell-averaged node
    velocity.
    """
    u_cell = 0.5 * np.abs(state.u[:-1] + state.u[1:])
    v_over_c = float(np.max(np.abs(state.u))) / radiation_c
    T = state.T_material
    if T is None or not np.any(T > 0.0):
        return v_over_c, 0.0
    T_safe = np.maximum(T, 1.0)
    tau = state.rho ** (1.0 + case.lambda_) / (case.g_Kelvin * T_safe**case.alpha) * np.diff(state.x)
    hot = T > hot_fraction * T.max()
    return v_over_c, float(np.sum(tau[hot] * u_cell[hot]) / radiation_c)


def energy_budget_summary(budget: dict) -> dict:
    """Arrays of the per-step energy budget and its relative error (Phase B, M3e).

    total(t) = material + kinetic + radiation energy (per unit area);
    expected(t) = total(0) + radiation in at the left - radiation out at the
    right + work done by the boundary pressures; the error is relative to the
    largest of total(0) and the energy that crossed the boundaries.
    """
    out = {k: np.asarray(v, dtype=float) for k, v in budget.items()}
    out["total"] = out["E_material"] + out["E_kinetic"] + out["E_radiation"]
    out["expected"] = out["total"][0] + out["rad_in_left"] - out["rad_out_right"] + out["work_boundary"]
    scale = np.maximum.accumulate(np.maximum(np.abs(out["total"]), np.abs(out["rad_in_left"])
                                             + np.abs(out["rad_out_right"]) + np.abs(out["work_boundary"])))
    out["relative_error"] = (out["total"] - out["expected"]) / np.maximum(scale, 1e-300)
    return out
