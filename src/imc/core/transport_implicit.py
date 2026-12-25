"""IMC random-walk kernel with implicit capture (continuous absorption along the path); same signature and tallies as
imc.core.transport.transport_step.

Between effective scatterings (opacity k_s + (1-f) k_a) the weight falls as exp(-f k_a d) and the loss is deposited in
the cell where it happens, instead of all at once at a random absorption.  Same expectation, smaller variance: a packet
that crosses the hot side of the heat front reaches the cold cell behind it with only what it has left.
Below w_cut of its weight at the start of the step a history continues with analog absorption, so that it ends without
a bias and the energy is conserved exactly."""
import numpy as np
from numba import njit

W_CUT = 0.01


@njit(cache=True)
def transport_step(x, mu, w, t, cell, edges, k_a, k_s, fleck, c, t1, left_bc, right_bc, max_events):
    n = x.size
    n_cells = edges.size - 1
    cx = np.empty(n); cmu = np.empty(n); cw = np.empty(n); ccell = np.empty(n, dtype=np.int64)
    n_census = 0
    deposited = np.zeros(n_cells); face_plus = np.zeros(n_cells + 1); face_minus = np.zeros(n_cells + 1); track = np.zeros(n_cells)
    escaped_left = 0.0; escaped_right = 0.0; n_collisions = 0; n_capped = 0
    for p in range(n):
        xp = x[p]; mup = mu[p]; wp = w[p]; tp = t[p]; j = cell[p]
        if wp <= 0.0:
            continue
        w_low = W_CUT * wp
        events = 0
        while True:
            events += 1
            if events > max_events:
                cx[n_census] = xp; cmu[n_census] = mup; cw[n_census] = wp; ccell[n_census] = j
                n_census += 1; n_capped += 1
                break
            analog = wp < w_low
            k_ab = fleck[j] * k_a[j]                                   # effective absorption
            k_sc = k_s[j] + (1.0 - fleck[j]) * k_a[j]                  # effective + physical scattering
            k_col = k_sc + k_ab if analog else k_sc
            d_col = -np.log(1.0 - np.random.random()) / k_col if k_col > 0.0 else np.inf
            if mup > 0.0:
                d_face = (edges[j + 1] - xp) / mup
            elif mup < 0.0:
                d_face = (edges[j] - xp) / mup
            else:
                d_face = np.inf
            if d_face < 0.0:
                d_face = 0.0
            d_census = c * (t1 - tp)
            if d_census < 0.0:
                d_census = 0.0
            d = min(d_census, d_face, d_col)
            # fly d
            if analog or k_ab <= 0.0:
                track[j] += wp * d / c
            else:
                loss = -wp * np.expm1(-k_ab * d)
                deposited[j] += loss
                track[j] += loss / (k_ab * c)
                wp -= loss
            if d_census <= d_face and d_census <= d_col:
                xp += mup * d
                xp = min(max(xp, edges[j]), edges[j + 1])
                cx[n_census] = xp; cmu[n_census] = mup; cw[n_census] = wp; ccell[n_census] = j
                n_census += 1
                break
            tp += d / c
            if d_face <= d_col:
                if mup > 0.0:
                    face_plus[j + 1] += wp
                    if j == n_cells - 1:
                        if right_bc == 1:
                            xp = edges[n_cells]; mup = -mup; face_minus[n_cells] += wp
                            continue
                        escaped_right += wp
                        break
                    j += 1; xp = edges[j]
                else:
                    face_minus[j] += wp
                    if j == 0:
                        if left_bc == 1:
                            xp = edges[0]; mup = -mup; face_plus[0] += wp
                            continue
                        escaped_left += wp
                        break
                    j -= 1; xp = edges[j + 1]
                continue
            xp += mup * d
            n_collisions += 1
            if analog and np.random.random() * k_col < k_ab:
                deposited[j] += wp
                break
            mup = 2.0 * np.random.random() - 1.0
    return (cx[:n_census], cmu[:n_census], cw[:n_census], ccell[:n_census], deposited, face_plus, face_minus, track,
            escaped_left, escaped_right, n_collisions, n_capped)
