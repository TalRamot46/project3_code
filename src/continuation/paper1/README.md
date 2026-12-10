# Paper I (generalized patching): the organized code

Start with `md/continuation/README.md`: what the code computes, in plain words, plus how to run and change it.
`md/continuation/paper1_code_map.md` traces every figure, table and number to its script, data and simulation.

    python src/continuation/paper1/run.py numbers                 # every number of the paper
    python src/continuation/paper1/run.py sim test1 --refine 1.5  # a rad-hydro run with 1.5x finer cells
    python src/continuation/paper1/run.py compare test1 --sim test1_Marshak_chi1000_r1.5

config.py = all knobs; model.py = the physics (S-M + first order); sims.py = rad-hydro runs; run.py = command line.
