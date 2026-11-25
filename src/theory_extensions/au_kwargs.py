"""Gold, constant 1 HeV bath (Tests 1/3/4 preset values), in SubsonicHeatWave kwargs."""
import _paths  # noqa
KELVIN_PER_HEV = 100 * 1.60218e-12 / 1.380649e-16   # as rad_hydro_sim.simulation.radiation_step
def au_heat_kwargs(tau=0.0, T_hev=1.0):
    # T_s = T_hev * (t/ns)^tau  (same ns rescaling as menahem_comparison._ns_amplitude_rescale)
    return dict(Tb=T_hev * KELVIN_PER_HEV / (1e-9) ** tau, tau=tau, g=1.0 / (7200 * KELVIN_PER_HEV ** 1.5), alpha=1.5, lambdap=0.2,
                f=3.4e13 / (KELVIN_PER_HEV ** 1.6), beta=1.6, mu=0.14, gamma=1.25)
