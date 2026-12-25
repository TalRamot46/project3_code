# problems/simulation_config.py
"""
Simulation configuration - parameters for the numerical solver.

This module separates numerical/solver parameters from physical problem parameters.
Physical parameters belong in ProblemCase subclasses (e.g., RiemannCase, SedovExplosionCase).

Structure mirrors comparison/comparison_config.py:
  - SimulationConfig: Numerical solver parameters (N, CFL, etc.)
  - SIMULATION_CONFIGS: Predefined numerical configurations
"""
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple, Dict
from pathlib import Path
from enum import Enum


class ProblemType(str, Enum):
    """Supported physical problem types."""
    RIEMANN = "riemann"
    DRIVEN_SHOCK = "driven_shock"
    SEDOV = "sedov"


# ============================================================================
# Output Path Generation (all outputs under results/)
# ============================================================================

def get_results_dir() -> Path:
    """Base directory for simulation outputs (figures, data). All runs write under results/."""
    root = Path(__file__).resolve().parents[3]  # repo root (parents[2] is src/: it wrote to src/results)
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_figures_dir() -> Path:
    """Get the base figures directory for hydro_sim outputs (under results/)."""
    base = get_results_dir() / "hydro_sim"
    base.mkdir(parents=True, exist_ok=True)
    return base


def make_output_paths(case_name: str) -> Tuple[Path, Path]:
    """
    Generate output paths for PNG and GIF files based on case name.
    
    Parameters:
        case_name: Name or title of the simulation case
        
    Returns:
        (png_path, gif_path) tuple with full paths
    """
    base_dir = get_figures_dir()
    png_dir = base_dir / "png"
    gif_dir = base_dir / "gif"
    
    # Ensure directories exist
    png_dir.mkdir(parents=True, exist_ok=True)
    gif_dir.mkdir(parents=True, exist_ok=True)
    
    # Clean case name for filename
    safe_name = (case_name
                 .replace(" ", "_")
                 .replace("=", "")
                 .replace("(", "")
                 .replace(")", "")
                 .replace(",", "")
                 .replace(":", ""))
    
    return png_dir / f"{safe_name}.png", gif_dir / f"{safe_name}.gif"


# ============================================================================
# Simulation Configuration
# ============================================================================

@dataclass
class SimulationConfig:
    """Configuration parameters for hydrodynamic simulations."""
    # Numerical parameters
    N: int = 1000
    CFL: float = 1/3
    sigma_visc: float = 1.0
    store_every: int = 100
    
    # Output parameters
    save_path: Optional[str] = None
    gif_path: Optional[str] = None
    show_plot: bool = True
    show_slider: bool = False
    # Fraction of t_end at which to take the PNG snapshot (0.0..1.0)
    png_time_frac: float = 0.5

    # --- IMC plan, Phase B (md/phase_b/phase_b_diffusion_changes.md). Every default
    # reproduces the original behaviour; rad_hydro_sim reads these. ---
    # Material update after the gray diffusion solve: "u_r" sets
    # aT^4 = (A E + aT*^4)/(1+A) (original); "conservative" adds exactly the
    # energy the radiation lost, F&C (1.18).
    material_update: str = "u_r"
    # Store the material energy as u_m = f T^beta rho^(1-mu) - a T^4, reading
    # Rosen's e as matter + equilibrium radiation (manuscript Eq. um_def).
    subtract_radiation_energy: bool = False
    # Carry E_rad per unit mass through the hydro step (manuscript d(vE_r)/dt):
    # E_rad <- E_rad V_old / V_new.  Original: E_rad unchanged.
    rad_energy_per_mass: bool = False
    # Right face of the radiation solve: "ghost" (original: E = 0 in a ghost
    # cell one face-spacing away) or "marshak_vacuum" (outgoing flux c E / 2).
    right_rad_bc: str = "ghost"
    # Hydro energy update: "standard" (original predictor) or "compatible"
    # (cell work equals the nodes' kinetic-energy change: total energy is
    # conserved to round-off; planar only).
    hydro_energy: str = "standard"
    # Record the total-energy budget every step in meta["energy_budget"].
    energy_diagnostics: bool = False
    # If set, dt ignores the E_rad / T_rad relative-change control and ramps
    # by 1.1 per step up to this cap (s); CFL still applies with hydro.  Gives
    # identical dt sequences to the diffusion and IMC solvers.
    dt_ramp_max: Optional[float] = None
    # First steps (step <= 2) of rad-hydro, as a fraction of t_end.  They are not CFL-limited
    # (the drive is singular at t -> 0); a very thin, dense surface cell (rho0 x^-omega with
    # omega >~ 0.6) needs a smaller one, or the first step's heating breaks the compatible
    # energy update.
    dt_first_frac: float = 1e-10
    # Relay start (md/misalignment, final results): save the full state the first time t >= save_state_at
    # (npz at save_state_path), and start a run from such a file (initial_condition="from_state",
    # initial_state_path).  A cold start in the one-temperature limit (chi = 1000) relayed at t0 to the
    # physical coupling, or to IMC, keeps the hydro self-consistent where an analytic seed carries the
    # patched profile's steps.
    save_state_at: Optional[float] = None
    save_state_path: Optional[str] = None
    initial_state_path: Optional[str] = None
    # Radiation solver: "diffusion" (original), "imc" (src/imc; radiation_only
    # and, since Phase C, full_rad_hydro) or "sn" (src/sn, deterministic S_N).
    radiation_solver: str = "diffusion"
    imc_n_emission: int = 20000      # target emission packets per step
    imc_n_bath: int = 20000          # bath packets per step
    imc_max_census: int = 200000     # comb trigger
    imc_seed: int = 1
    imc_absorption: str = "analog"  # "implicit": implicit capture (imc/core/transport_implicit.py)
    imc_census_comb: str = "global"  # "cells": per-cell comb (imc/core/population_cells.py)
    # S_N radiation solver (radiation_solver="sn", src/sn/hydro_step.py; md/plans/full_plan_sn_comparison.md).
    sn_n_mu: int = 16                    # number of ordinates (even)
    sn_quadrature: str = "double-gauss"  # or "gauss"
    sn_scheme: str = "dd"                # "dd" (diamond difference + fixup) or "ld" (lumped linear discontinuous)
    sn_bath_norm: str = "current"        # "current" (exact discrete inflow) or "naive" (psi_b = 4 F)
    sn_tol: float = 1e-10                # source-iteration tolerance (the energy ledger is exact for any)
    sn_max_iters: int = 2000
    sn_newton_outer: int = 0             # re-linearizations per step (0 = the F&C lag, as IMC)

    # --- IMC plan, Phase C (md/phase_c/phase_c_changes.md). ---
    # Radiation-hydro coupling in full_rad_hydro: "matched" (the manuscript's
    # equations: no radiation pressure, E_rad carried per unit mass) or
    # "physical" (plan item A7: P_rad = E_rad/3 in the momentum update and its
    # p dV work on the radiation; needs hydro_energy="compatible" and
    # rad_energy_per_mass=True).
    rad_coupling: str = "matched"
    # The Marshak bath of the self-similar cases: "paper" (the manuscript's
    # relation T_bath(t), exact only if radiation and matter are in equilibrium
    # at the surface) or "calibrated" (that relation times the case's
    # bath_correction table c(t), made so the simulated surface temperature
    # follows the T_s(t) the semi-analytic solution imposes), or "calibrated_flux"
    # (a table made so the net energy flux into the slab follows the solution's s(0, t)).
    bath_drive: str = "paper"
    # Distance [mean free paths] outside the surface at which E_r extrapolates to the value of the bath.  2/3 is the
    # Marshak condition (diffusion codes: they apply the same condition at the boundary).  A transport code (IMC, S_N)
    # solves the layer near the surface exactly and needs the constant of the Milne problem, MILNE = 0.710446:
    # B_bath is multiplied by bath_extrapolation / (2/3) = 1.0657.  Paper, App. C and G.
    bath_extrapolation: float = 2.0 / 3.0
    # Lagrangian mesh: "default" (make_nodes: uniform for omega = 0, graded for
    # omega != 0) or "uniform_mass" (every cell the same initial mass; planar).
    mesh: str = "default"
    # If set (g/cm^2), every cell heavier than this is split into equal-mass cells
    # (planar).  Refines the heavy cells only; the thinnest cells, which set dt, stay.
    max_cell_mass: Optional[float] = None
    # mesh="log_mass" (planar): the first cell's mass (g/cm^2) and the segments
    # (growth per cell, largest cell mass, cumulative mass where the segment ends); the last
    # segment runs to the end of the domain.  max_cell_mass is not used with this mesh.
    log_mass_first: float = 1e-8
    log_mass_segments: tuple = ((1.02, 3e-4, float("inf")),)
    # initial_condition="analytic_ablation": move the start time to the nearest one at which
    # the solver's shock lies on a cell face (no half-shocked seam cell).
    seed_shock_on_face: bool = False
    # ... and seed that shock spread over the artificial viscosity's own shock width instead
    # of as a sharp jump (iterator._smear_seeded_shock); needs seed_shock_on_face.
    seed_shock_smeared: bool = False

    def with_output_paths(self, case_name: str) -> "SimulationConfig":
        """
        Return a new config with auto-generated output paths based on case name.

        Parameters:
            case_name: Name/title of the case for generating filenames

        Returns:
            New SimulationConfig with save_path and gif_path set
        """
        png_path, gif_path = make_output_paths(case_name)
        # replace() keeps every other field, including the Phase B options.
        return replace(self, save_path=str(png_path), gif_path=str(gif_path))
    
    def _get_parameters(self) -> Tuple[int, float, float, int, Optional[str], Optional[str], bool, bool]:
        """Return parameters as a tuple (for easy unpacking)."""
        return (
            self.N,
            self.CFL,
            self.sigma_visc,
            self.store_every,
            self.save_path,
            self.gif_path,
            self.show_plot,
            self.show_slider,
        )


# ============================================================================
# Predefined Simulation Configurations
# ============================================================================
# Lightweight: all_outputs = slider + PNG at png_time_frac * t_end.
# Override N, store_every, png_time_frac manually when running a test.
# gif_only = hydro_sim presets that only need GIF output.
# ============================================================================

SIMULATION_CONFIGS: Dict[str, SimulationConfig] = {
    # All outputs: slider + PNG at png_time_frac * t_end (default 0.5)
    "all_outputs": SimulationConfig(
        N=100,
        CFL=1/3,
        sigma_visc=1.0,
        store_every=10,
        show_plot=True,
        show_slider=True,
        png_time_frac=0.5,
    ),
    # GIF output only (used by hydro_sim presets)
    "gif_only": SimulationConfig(
        N=500,
        CFL=1/3,
        sigma_visc=1.0,
        store_every=50,
        show_plot=False,
    ),
}


def get_config(name: str) -> SimulationConfig:
    """
    Get a predefined simulation configuration by name.
    
    Parameters:
        name: Configuration name (see SIMULATION_CONFIGS)
        
    Returns:
        SimulationConfig instance
        
    Raises:
        ValueError: If name not found
    """
    if name not in SIMULATION_CONFIGS:
        available = ", ".join(sorted(SIMULATION_CONFIGS.keys()))
        raise ValueError(f"Unknown config '{name}'. Available: {available}")
    return SIMULATION_CONFIGS[name]