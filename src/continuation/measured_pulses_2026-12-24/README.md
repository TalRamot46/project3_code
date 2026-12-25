# Measured drive pulses against the united theory (24 Dec 2026)
Units: cm, g, ns, heV. Paths point to the cloud workspace. Older modules: ../united_2026-12-23 and ../thin_to_thick_2026-12-23.

- data.py: digitized data (Huo 2012, Li Sanwei 2009, Zhang 2010)
- real.py: main result. Patched solution for a measured pulse (equilibrium diffusion on a wall at rest + piston), then the two corrections
- gsh.py: the same with one power law for the pulse, and the version with the surface at the hohlraum temperature
- rth3.c/.py: simulation code with a tabulated drive; onet.py, alp.py: simulations of the aluminum experiments; zh.py, foamp.py: foam
- paper3_figs.py, paper3_fill.py, template.tex: current versions for the united paper
