# problems/base_problem.py
"""
Base class for all hydrodynamic problem cases.
Provides a common interface that specific problem types inherit from.

Physical parameters (what physics to simulate) belong here.
Numerical parameters (how to run the solver) belong in SimulationConfig.
"""
from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Tuple

import numpy as np

from hydro_sim.core.geometry import Geometry, planar


@dataclass(frozen=True)
class RadHydroCase(ABC):
    """
    Abstract base class for radiation hydrodynamic problem configurations.
    
    All problem types (Riemann, DrivenShock, Sedov, etc.) inherit from this
    base class to ensure a consistent interface.
    """
    # Rosen's opacity parameters
    g_Kelvin: float # defined such that e = g_Kelvin * T_Kelvin^alpha * rho^lambda_
    alpha: float
    lambda_: float

    # Rosen's specific energy parameters
    f_Kelvin: float # defined such that e = f_Kelvin * T_Kelvin^gamma * mu^mu * rho^rho
    beta_Rosen: float
    mu: float

    # coupling factor
    chi: float

    # Boundary conditions
    T0_Kelvin: float | Optional[float]
    P0_Barye: float | Optional[float]
    tau: float

    # initial conditions
    rho0: float | Optional[float]
    p0: float | Optional[float]
    u0: float | Optional[float]

    T_initial_Kelvin: float | Optional[float]

    # adiabatic index
    r: float # r = \gamma_adiabatic - 1

    # Initial conditions0
    
    # grid parameters
    x_min: float
    x_max: float
    t_sec_end: float

    # for flags
    initial_condition: str # e.g. "pressure, velocity, density", 
    scenario: str # "hydro_only", "radiation_only", "full_rad_hydro"
    
    # Optional fields with defaults
    title: str = ""

    # Geometry
    geom: Geometry = planar()  # Default to planar geometry
    force_black: Literal["gray", "black", "conduction"] | None = None
    times_for_png: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=float)
    )

    # Left boundary bath temperature (used when `bc_type == "Marshak"`).
    # Updated dynamically during simulation using `dataclasses.replace`.
    T_left: float | None = None

    # Boundary condition type for the radiation solve at the left boundary.
    # - "Marshak": Marshak (P1) boundary condition using a bath temperature drive
    # - "Marshak_Menahem": Equivalent Dirichlet implementation of Marshak
    # - "Dirichlet": classical Dirichlet style (fixed left face temperature)
    bc_type: Literal["Marshak", "Dirichlet"] = "Dirichlet"
    omega: float = 0.0

    # Start time [s] for the integration. Non-zero only for self-similar
    # verification cases whose exact solution is singular at t = 0: the
    # instantaneous point source carries its full energy Q at every t > 0
    # (zero flux at the origin), so a cold start at t0 > 0 contradicts the
    # solution while a cold start at t = 0 hides Q in an unresolvable initial
    # layer. Seeding the exact profile at t_sec_start avoids both and still
    # tests that the power-law drive keeps the simulation on that solution.
    t_sec_start: float = 0.0

    # Total energy of the instantaneous point source (erg for d=3, erg/cm^2 for
    # d=1). Used instead of T0_Kelvin to pin the self-similar solution, which is
    # the only option for omega >= omega_c where the origin temperature diverges.
    Q_point_source: float | None = None

    # Optional tabulated bath for bc_type="Marshak" (Phase B): a two-column
    # file of t [ns] and T_bath [eV].  When set, the bath temperature comes
    # from this table instead of the subsonic self-similar Marshak relation
    # (SubsonicHeatWave.Tbath), e.g. for the SiO2 benchmark of the IMC plan.
    bath_table: str | None = None
    # Optional calibration of the self-similar Marshak bath (Phase C 1/2): a
    # two-column file of t [ns] and a factor c(t), so T_bath = c(t) T_bath,law(t).
    # It is used only with SimulationConfig.bath_drive="calibrated"; made by
    # verification.imc_vs_diffusion --calibrate-bath (md/phase_c/phase_c_results.md).
    bath_correction: str | None = None

    # Optional separate Planck (absorption) opacity for the radiation-matter coupling (continuation Paper II):
    # sigma_P = rho^(1 + planck_lambda) / (planck_g_Kelvin T^planck_alpha) [1/cm]; the Rosseland law above keeps
    # setting the diffusion coefficient.  None -> the coupling uses the Rosseland opacity (the original model).
    planck_g_Kelvin: float | None = None
    planck_alpha: float | None = None
    planck_lambda: float | None = None

    # Optional binary equation of state (continuation Paper III; Heizler, Shussman & Malka 2016): the Gruneisen-like
    # coefficient r = p/(rho e) is `r` for matter hotter than T_switch_Kelvin (the ablated plasma) and `r_cold` below
    # it (the shocked target).  The specific energy e(T, rho) is unchanged.  None -> one r everywhere (the original).
    r_cold: float | None = None
    T_switch_Kelvin: float | None = None

    def r_of(self, T_material):
        """Cell-wise r = p/(rho e): `r`, or the binary EOS when r_cold is set."""
        if self.r_cold is None or T_material is None:
            return self.r
        return np.where(np.asarray(T_material) > self.T_switch_Kelvin, self.r, self.r_cold)


    @property
    def has_ablation_surface(self) -> bool:
        """True when a radiatively driven surface at ``x_min`` ablates the medium.

        Only then does the solution carry a thin ablation layer at the boundary
        -- ~1e-3 g/cm^2 of mass for gold at 2 ns -- whose mass fixes the
        ablation pressure that drives the shock. That layer is what the
        Lagrangian mesh has to resolve *in mass* rather than in space (see
        ``make_nonuniform_nodes``), and for rho ~ r^-omega the two are very
        different things.

        The two families that lack such a layer both need the ordinary spatial
        refinement instead:

        - ``hydro_only``: a piston drives the boundary, with no heat front.
        - an instantaneous point source: the origin carries the symmetry
          (zero-flux) condition and the structure sits at the expanding front,
          so mass grading would starve the front of cells.
        """
        return (
            self.scenario != "hydro_only"
            and self.initial_condition != "analytic_supersonic_instantaneous"
            and self.T0_Kelvin is not None
        )

    def _get_params(
        self,
    ) -> Tuple[float, float, float, float, float, float, float]:
        """Returns the parameters as a tuple for radiation step"""
        return self.alpha, self.beta_Rosen, self.mu, self.f_Kelvin, self.chi, self.lambda_, self.g_Kelvin