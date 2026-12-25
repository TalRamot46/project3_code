"""absorption="implicit" and census_comb="cells": same expectation as the analog kernel and the global comb, less noise."""
import numpy as np

from imc.core import population_cells, transport, transport_implicit
from imc.core.particles import Particles


def _slab():
    """Thin hot cells next to a thick cold one, like the foot of the ablation front."""
    edges = np.concatenate((np.linspace(0.0, 1.0, 11), [1.2]))
    k_a = np.concatenate((np.full(10, 3.0), [500.0]))
    return edges, k_a, np.full(11, 0.4), np.full(11, 0.8)


def _packets(rng, n=4000):
    x = rng.random(n)
    return x, rng.uniform(-1, 1, n), np.full(n, 1.0 / n), np.zeros(n), np.minimum((x * 10).astype(np.int64), 9)


def test_implicit_capture_matches_analog_and_conserves_energy():
    edges, k_a, k_s, f = _slab()
    dep = {}
    for name, kernel in (("analog", transport.transport_step), ("implicit", transport_implicit.transport_step)):
        rng = np.random.default_rng(3)
        transport.seed(7)
        reps = []
        for _ in range(300):
            q = kernel(*_packets(rng), edges, k_a, k_s, f, 1.0, 0.5, 0, 0, 10**6)
            assert abs(q[2].sum() + q[4].sum() + q[8] + q[9] - 1.0) < 1e-12
            reps.append(np.r_[q[4], q[7], q[8]])          # deposition, track length, left escape
        dep[name] = np.array(reps)
    a, b = dep["analog"], dep["implicit"]
    z = (a.mean(0) - b.mean(0)) / np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 300)
    assert np.abs(z).max() < 4.0, z
    assert b[:, :10].std(0).mean() < 0.7 * a[:, :10].std(0).mean()       # the rest is the sampling of the packets themselves


def test_cell_comb_conserves_every_cell_and_is_unbiased():
    rng = np.random.default_rng(6)
    n, cells = 5000, 12
    cell = np.minimum(rng.exponential(2.0, n).astype(np.int64), cells - 1)
    census = Particles(cell + rng.random(n), rng.uniform(-1, 1, n), rng.exponential(1.0, n), np.zeros(n), cell)
    census.w[::50] = 0.0                                                  # faded packets
    E = census.energy_per_cell(cells)
    flux = np.bincount(cell, weights=census.w * census.mu, minlength=cells)
    np.random.seed(0)
    acc = np.zeros((400, cells))
    for r in range(400):
        out = population_cells.comb_cells(census, cells, 1200)
        assert 1200 - cells <= out.size <= 1200 + cells
        np.testing.assert_allclose(out.energy_per_cell(cells), E, rtol=1e-12)
        acc[r] = np.bincount(out.cell, weights=out.w * out.mu, minlength=cells)
    z = (acc.mean(0) - flux) / (acc.std(0, ddof=1) / 20 + 1e-300)
    assert np.abs(z).max() < 4.0, z
    lightest = np.bincount(out.cell, minlength=cells)[E > 0].min()
    assert lightest >= 1200 // (2 * cells)                                # the faintest cell is well represented


def test_faded_census():
    empty = Particles(np.array([0.5]), np.array([0.1]), np.array([0.0]), np.zeros(1), np.zeros(1, dtype=np.int64))
    assert population_cells.comb_cells(empty, 1, 10).size == 0
