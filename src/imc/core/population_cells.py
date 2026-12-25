"""Comb the census cell by cell (plan milestone M7a): every cell that holds radiation gets its own number of packets, so
that the thin cells at the heat front are represented by many light packets instead of, now and then, one heavy packet.

Half of the packets are shared out by energy (as the global comb does) and half equally between the cells that hold
radiation.  Within a cell the comb is systematic with a random offset: unbiased, and the energy of every cell is
conserved exactly."""
import numpy as np
from numba import njit

from imc.core.particles import Particles


@njit(cache=True)
def _comb_cells(x, mu, w, t, cell, n_cells, target, frac_equal):
    E = np.zeros(n_cells); cnt = np.zeros(n_cells, dtype=np.int64)
    for p in range(w.size):
        E[cell[p]] += w[p]; cnt[cell[p]] += 1
    tot = E.sum(); hot = (E > 0.0).sum()
    m = np.zeros(n_cells, dtype=np.int64)
    for j in range(n_cells):
        if E[j] > 0.0:
            m[j] = max(1, int((1.0 - frac_equal) * target * E[j] / tot + frac_equal * target / hot))
    start = np.zeros(n_cells + 1, dtype=np.int64)
    for j in range(n_cells):
        start[j + 1] = start[j] + m[j]
    N = start[n_cells]
    ox = np.empty(N); om = np.empty(N); ow = np.empty(N); ot = np.empty(N); oc = np.empty(N, dtype=np.int64)
    cum = np.zeros(n_cells); k = np.zeros(n_cells, dtype=np.int64); off = np.random.random(n_cells)
    for p in range(w.size):
        j = cell[p]
        if m[j] == 0:                                      # the packets of this cell have faded to zero weight
            continue
        cum[j] += w[p]; d = E[j] / m[j]
        while k[j] < m[j] and (k[j] + off[j]) * d < cum[j]:
            i = start[j] + k[j]
            ox[i] = x[p]; om[i] = mu[p]; ow[i] = d; ot[i] = t[p]; oc[i] = j
            k[j] += 1
        cnt[j] -= 1
        if cnt[j] == 0:                                    # round-off: the last packet of the cell fills what is left
            while k[j] < m[j]:
                i = start[j] + k[j]
                ox[i] = x[p]; om[i] = mu[p]; ow[i] = d; ot[i] = t[p]; oc[i] = j
                k[j] += 1
    return ox, om, ow, ot, oc


def comb_cells(census: Particles, n_cells: int, target: int, frac_equal: float = 0.5) -> Particles:
    if census.size == 0:
        return census
    return Particles(*_comb_cells(census.x, census.mu, census.w, census.t, census.cell, n_cells, target, frac_equal))
