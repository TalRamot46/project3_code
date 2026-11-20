# Convergence

Halved cell masses (h/2) against the base mesh: difference of the ratios to the solution (h/2 minus h). Seeds: standard deviation of single-seed ratios (relay_imc1..3).

| test | t [ns] | runs | Δ heat front | Δ shock | Δ ρ shocked | Δ entropy shocked |
|---|---|---|---|---|---|---|
| test5 | 2 | cold_chi1000 vs h/2 | +0.0003 | -0.0001 | +0.0004 | -0.0004 |
| test5 | 2 | seeded_2T vs h/2 | -0.0008 | +0.0001 | -0.0008 | -0.0000 |
| test5 | 50 | cold_chi1000 vs h/2 | +0.0001 | +0.0002 | -0.0000 | -0.0006 |
| test5 | 50 | seeded_2T vs h/2 | -0.0004 | -0.0003 | +0.0002 | -0.0010 |
| test6 | 2 | cold_chi1000 vs h/2 | -0.0010 | +0.0002 | +0.0012 | -0.0007 |
| test6 | 2 | seeded_2T vs h/2 | +0.0010 | -0.0001 | -0.0000 | -0.0000 |
| test6 | 50 | cold_chi1000 vs h/2 | -0.0000 | +0.0004 | +0.0002 | -0.0016 |
| test6 | 50 | seeded_2T vs h/2 | -0.0004 | +0.0001 | -0.0010 | +0.0011 |
