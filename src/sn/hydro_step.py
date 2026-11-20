"""S_N as a drop-in radiation solver for rad_hydro_sim (plan milestones S5, S6).

SNSolver.step(state, dt, case, T_left) has radiation_step's signature and return
tuple (T_material, e_material, T_rad, E_rad, F, LHS), exactly as imc.coupling.
rad_hydro.IMCSolver, so the integrator switches with
SimulationConfig.radiation_solver = "sn".  The solver keeps what diffusion does
not need: the angular census psi and the bath integrator.

Conventions (the IMC's, so all three solvers solve one problem):
  * CGS, rad_hydro_sim's c and a; the shared PowerLawMaterial (imc.core.material);
  * k_t = rho kappa_R, k_a = chi k_t, k_s = (1 - chi) k_t;
  * left: the isotropic Marshak bath, step energy integrated exactly (analytic for
    the power law), inflow normalized so the discrete current is exact
    (sn_bath_norm="current"; double-Gauss makes "naive" exact too);
  * right: vacuum;
  * F: net current at faces 0..N-1 at the end of the step (backward Euler).

Lagrangian coupling (S6).  Each cell keeps its mass, and in the matched mode
(the manuscript's d(v E_r)/dt) the radiation energy per unit mass rides through
the hydro step: psi_m,i <- psi_m,i V_old / V_new for every ordinate.  With
rad_coupling="physical" the integrator adds -P_rad dV to the census
(add_radiation_work), as for IMC.
"""
from __future__ import annotations

import numpy as np

from imc.core.material import PowerLawMaterial

from .bath import left_inflow, power_law_bath, tabulated_bath
from .kernels import cell_average, scalar_flux
from .quadrature import make_quadrature
from .thermal import sn_thermal_step


class SNSolver:
    """Persistent S_N radiation solver for one rad_hydro_sim run."""

    def __init__(self, case, config, state, bath_solver=None, bath_factor=None):
        if case.geom.alpha != 0:
            raise NotImplementedError("The S_N coupling is planar only.")
        if case.scenario not in ("radiation_only", "full_rad_hydro"):
            raise NotImplementedError(f"S_N has no radiation to solve in {case.scenario!r}.")
        if case.bc_type not in ("Marshak", "Marshak_Menahem"):
            raise NotImplementedError("S_N needs an incident bath (bc_type='Marshak').")
        if case.scenario == "full_rad_hydro" and not getattr(config, "rad_energy_per_mass", False):
            raise ValueError("S_N carries the census with the mass; set rad_energy_per_mass=True so that "
                             "diffusion, which it is compared with, does the same.")
        self.material = PowerLawMaterial.from_case(
            case, subtract_radiation=getattr(config, "subtract_radiation_energy", False), T_floor=1.0)
        a, c = self.material.a, self.material.c
        if getattr(case, "bath_table", None):
            self.bath = tabulated_bath(case.bath_table, a, c)
        elif bath_solver is not None:
            self.bath = power_law_bath(bath_solver, a, c, factor=bath_factor)
        else:
            raise ValueError("bc_type='Marshak' needs the SubsonicHeatWave bath solver or case.bath_table.")
        self.n_mu = int(getattr(config, "sn_n_mu", 16))
        self.mu, self.w = make_quadrature(self.n_mu, getattr(config, "sn_quadrature", "double-gauss"))
        self.scheme = getattr(config, "sn_scheme", "dd")
        self.bath_norm = getattr(config, "sn_bath_norm", "current")
        self.tol = float(getattr(config, "sn_tol", 1e-10))
        self.max_iters = int(getattr(config, "sn_max_iters", 2000))
        self.newton_outer = int(getattr(config, "sn_newton_outer", 0))
        N = state.rho.size
        E0 = np.maximum(np.asarray(state.E_rad, dtype=float), 0.0) if state.E_rad is not None else np.zeros(N)
        iso = np.broadcast_to(c * E0, (self.n_mu, N)).copy()       # isotropic census, phi = c E_rad
        self.psi = iso if self.scheme == "dd" else np.repeat(iso[:, :, None], 2, axis=2)
        self.edges = np.asarray(state.x, dtype=float).copy()
        self.E_rad_track = E0.copy()
        # diagnostics
        self.steps = self.sweeps = self.max_sweeps = self.fixups = 0
        self.max_ledger_error = 0.0
        self.work_total = self.work_to_matter = 0.0
        self.surface = {k: [] for k in ("t", "mu1", "mu2", "J_in", "J_out", "T_s", "E_s")}

    # ---------------------------------------------------------------- remap
    def _remap(self, edges):
        """Matched mode: radiation energy per unit mass unchanged by the hydro step."""
        if np.array_equal(edges, self.edges):
            return
        factor = np.diff(self.edges) / np.diff(edges)              # V_old / V_new (planar, unit area)
        self.psi *= factor[None, :] if self.psi.ndim == 2 else factor[None, :, None]
        self.edges = edges.copy()

    def E_rad(self):
        return scalar_flux(cell_average(self.psi), self.w) / self.material.c

    # ---------------------------------------------------------------- step
    def step(self, state, dt, case, T_left, diagnostics=None):
        edges = np.asarray(state.x, dtype=float)
        self._remap(edges)
        dx = np.diff(edges)
        rho = np.asarray(state.rho, dtype=float)
        u_n = rho * np.asarray(state.e_material, dtype=float)
        T = self.material.temperature(u_n, rho)
        t0 = float(state.t)
        psi_left, e_bath = left_inflow(self.bath, t0, t0 + dt, self.mu, self.w, self.bath_norm)
        E_before = float(np.sum(self.E_rad() * dx) + np.sum(u_n * dx))
        r = sn_thermal_step(self.material, T, rho, dx, self.psi, dt, psi_left, np.zeros(self.n_mu),
                            self.mu, self.w, tol=self.tol, max_iters=self.max_iters, scheme=self.scheme,
                            newton_outer=self.newton_outer)
        il, ol, ir, orr = r.currents
        # the material energy from the exact ledger (u^n + deposited), its T by inversion
        u_new = u_n + r.deposited
        E_rad = self.E_rad()
        E_after = float(np.sum(E_rad * dx) + np.sum(u_new * dx))
        err = (E_after - E_before - dt * (il - ol + ir - orr)) / max(E_after, 1e-300)
        self.max_ledger_error = max(self.max_ledger_error, abs(err))
        self.steps += 1
        self.sweeps += r.sweeps
        self.max_sweeps = max(self.max_sweeps, r.sweeps)
        self.fixups += r.fixups
        self.E_rad_track = E_rad
        T_rad = (np.maximum(E_rad, 0.0) / self.material.a) ** 0.25
        F = r.J[:-1].copy()
        # surface angular shape (the S_N-only diagnostic of S11)
        f0 = r.face0
        s0 = np.sum(self.w * f0)
        self.surface["t"].append(t0 + dt)
        self.surface["mu1"].append(float(np.sum(self.w * self.mu * f0) / s0) if s0 > 0 else np.nan)
        self.surface["mu2"].append(float(np.sum(self.w * self.mu**2 * f0) / s0) if s0 > 0 else np.nan)
        self.surface["J_in"].append(il)
        self.surface["J_out"].append(ol)
        self.surface["T_s"].append(float(r.T[0]))
        self.surface["E_s"].append(float(E_rad[0]))
        if diagnostics is not None:
            diagnostics["F_left"] = il - ol
            diagnostics["F_right"] = orr - ir
        return r.T, u_new / rho, T_rad, E_rad, F, 0.0

    def add_radiation_work(self, work: np.ndarray, max_fraction: float = 0.5):
        """Add -P_rad dV (energy per area, per cell) to the census, as IMCSolver does."""
        dx = np.diff(self.edges)
        C = self.E_rad() * dx
        ok = (C > 0.0) & (np.abs(work) <= max_fraction * C)
        factor = np.where(ok, 1.0 + work / np.where(C > 0.0, C, 1.0), 1.0)
        self.psi *= factor[None, :] if self.psi.ndim == 2 else factor[None, :, None]
        to_matter = np.where(ok, 0.0, work)
        self.work_total += float(np.abs(work).sum())
        self.work_to_matter += float(np.abs(to_matter).sum())
        self.E_rad_track = self.E_rad()
        return self.E_rad_track.copy(), to_matter

    def summary(self) -> dict:
        return {
            "steps": self.steps, "n_mu": self.n_mu, "scheme": self.scheme,
            "mean_sweeps": self.sweeps / max(self.steps, 1), "max_sweeps": self.max_sweeps,
            "fixups": self.fixups, "max_ledger_error": self.max_ledger_error,
            "radiation_work_total": self.work_total, "radiation_work_to_matter": self.work_to_matter,
            "surface": {k: np.asarray(v) for k, v in self.surface.items()},
        }
