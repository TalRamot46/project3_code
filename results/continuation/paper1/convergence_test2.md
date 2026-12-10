**test2**, (a) simulation mesh (model target 3000 cells). Each cell: S-M / first order.

| simulation | cells | 0.5 ns | 1 ns | 1.5 ns | 2 ns |
|---|---|---|---|---|---|
| paper | paper | 0.9958 / 1.0026 | 0.9969 / 1.0023 | 0.9963 / 1.0011 | 0.9965 / 1.0009 |

**test2**, (b) model target resolution (paper's simulation): first order, sim/model.

| target cells | mesh | 0.5 ns | 1 ns | 1.5 ns | 2 ns |
|---|---|---|---|---|---|
| 3000 | single | 1.0026 | 1.0023 | 1.0011 | 1.0009 |
| 3000 | per_time | 1.0013 | 1.0019 | 1.0009 | 1.0009 |
| 6000 | per_time | 1.0011 | 1.0016 | 1.0006 | 1.0006 |
