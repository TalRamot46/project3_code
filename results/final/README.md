# results/final — the paper's final comparison

One folder per test (`test1` … `test6`):

- `runs/<run>.npz` — cached run (profiles + front series); `runs/<run>.json` — its configuration, command, wall time, steps and energy error (tracked in git; the npz files are not). `runs/<run>.skip` — run deliberately deferred (reason inside). `runs/relay_state.npz` — the χ = 1000 state at the relay time.
- `figures/` — `final_<test>.png/pdf`, `fronts.png`, `table.md` (all numbers), `README.md` (what the test needs and why), `slider/` (interactive page; `slider_data.json` is regenerated, not tracked).
- `logs/` — stdout of each queued run.

`paper/` — the paper's figures (`paper_figures.py`). `convergence.md` — halved-mesh and seed-spread table.

Explanation of the protocol and results: `md/misalignment/07_final_results.md`.

## Slider artifacts (claude.ai, private to Tal until shared)

| test | slug | link |
|---|---|---|
| 1 | c5e64339-6889-496d-8093-ab923dd4aa66 | https://claude.ai/artifact/RSNeXskpr7GChb4LuecDPs |
| 2 | a1bce7fb-3ebd-478e-8cf4-242798dcca24 | https://claude.ai/artifact/LyP6tMumfGcW1v5sBtVtjd |
| 3 | bc2ff6cf-3e6e-4e63-bcf4-63d7b0ae31b0 | https://claude.ai/artifact/QEpEHP7mTKYsKynZxXGKEX |
| 4 | 155e5658-461d-4e51-a2db-6a4db4137c97 | https://claude.ai/artifact/3e3Vyt1qgRDRLiq4r4qJhL |
| 5 | 4c44effa-45f5-4999-a315-03f904a830bc | https://claude.ai/artifact/ARFLsnef9PPLuGSj5mybJT |
| 6 | d7241b74-7470-4cb9-9f17-305bcaefe411 | https://claude.ai/artifact/TZrpSpd6Aassd1KuoGeRdJ |

Republish after new runs: `final_figures <test> --only slider`, then publish `figures/slider/{index.html, slider_data.json}` to the slug above.

## Reproduce

```
cd src
uv run python -m test_misalignment.final_results --status
uv run python -m test_misalignment.final_results --queue test1 test2 test4 test5 test6 --jobs 2
uv run python -m test_misalignment.final_figures test1 test2 test3 test4 test5 test6
uv run python -m test_misalignment.paper_figures coupling memory patch structure test1 test2 test3 test4 test5 test6
```
