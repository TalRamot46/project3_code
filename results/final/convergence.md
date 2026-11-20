# Convergence

Halved cell masses (h/2) against the base mesh: difference of the ratios to the solution (h/2 minus h). Seeds: standard deviation of single-seed ratios (relay_imc1..3).

| test | t [ns] | runs | Δ heat front | Δ shock | Δ ρ shocked | Δ entropy shocked |
|---|---|---|---|---|---|---|
| test1 | 2 | cold_chi1000 vs h/2 | +0.0007 | +0.0004 | -0.0003 | -0.0010 |
| test1 | 2 | seeded_2T vs h/2 | -0.0026 | -0.0019 | +0.0057 | -0.0086 |
| test1 | 2 | seeded_imc1 vs h/2 | -0.0061 | -0.0008 | +0.0042 | -0.0071 |
| test1 | 2 | relay IMC, 3 seeds (σ) | 0.0006 | 0.0001 | 0.0007 | 0.0011 |
| test1 | 20 | cold_chi1000 vs h/2 | +0.0001 | +0.0005 | -0.0006 | -0.0006 |
| test1 | 20 | seeded_2T vs h/2 | -0.0006 | -0.0000 | -0.0004 | -0.0012 |
| test1 | 20 | seeded_imc1 vs h/2 | -0.0038 | -0.0003 | +0.0003 | -0.0009 |
| test1 | 20 | relay IMC, 3 seeds (σ) | 0.0018 | 0.0002 | 0.0033 | 0.0010 |
| test4 | 2 | cold_chi1000 vs h/2 | +0.0000 | +0.0011 | -0.0061 | +0.0018 |
| test4 | 2 | seeded_2T vs h/2 | -0.0016 | +0.0007 | -0.0021 | -0.0022 |
| test4 | 2 | seeded_imc1 vs h/2 | -0.0026 | +0.0008 | -0.0007 | +0.0070 |
| test4 | 2 | relay IMC, 3 seeds (σ) | 0.0015 | 0.0004 | 0.0016 | 0.0037 |
| test4 | 50 | cold_chi1000 vs h/2 | +0.0001 | +0.0006 | -0.0036 | +0.0038 |
| test4 | 50 | seeded_2T vs h/2 | -0.0003 | +0.0003 | -0.0056 | +0.0052 |
| test4 | 50 | seeded_imc1 vs h/2 | -0.0011 | -0.0007 | +0.0027 | -0.0039 |
| test4 | 50 | relay IMC, 3 seeds (σ) | 0.0025 | 0.0003 | 0.0010 | 0.0023 |
