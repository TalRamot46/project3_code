# Test of the shock inversion on published experiments (24 Dec 2026)

nova/  aluminum, 23 breakout points, HELIOS benchmark PDF of Prism (data of R. E. Olson).
       FROZEN_prediction.json = temperature from the shock alone, saved before the measured temperature was read.
       compare.py, control.py = comparison and controls.
nif/   five plastic (CH) capsules, Baker et al., Phys. Plasmas 22, 052702 (2015).
       data_nif.py velocities, dante_nif.py temperatures (both read from figures), ch.c spherical hydro
       (gcc -O3 -march=native -shared -fPIC ch.c -o libch.so -lm), infer.py inference.
       FROZEN_*.json = drives saved before the temperatures were read.
       nif_final.json = used in the paper: AS LF 1 redone with t > 5.5 ns only (choice made after the comparison).
       base.py = fair comparison with a constant drive; redo.py = final numbers.
Paths in the scripts are those of the cloud session.
