"""POC-3: the inner 2T precursor layer at the heat front (T_m << T_r), solved exactly, and tested on the rad-hydro runs.

Steady flow through the front at mass flux j (= dm_f/dt), pressure ~ P_f (j^2 V << P):
   energy conservation   F = -j h,          h = e + P V = (1 + 1/r) P_f V  (matter enthalpy; e = P V / r)
   radiation diffusion   dE/dm = 3 kappa_R j h / c
   matter heating        j dh/dm = chi c kappa_P (E - a T_m^4)
With kappa_P = kappa_R (the code's gray law) the opacity cancels in the phase plane:
   dE/dh = B h / (E - a T_m(h)^4),     B = 3 j^2 / (chi c^2),     T_m(h) from the EOS at P_f.
E(0) = 0: one curve E(T_m) per B, no free parameter.  For small h, E = sqrt(B) h >> a T_m^4 (radiation precursor);
for large h, E -> a T_m^4 + B h / (d aT^4/dh) (the slaved interior gap).
Test: (T_r, T_m) pairs near the front in the Garnier chi sweep, with j, P_f from the 1T coupled solution."""
import _paths, json, glob  # noqa
import numpy as np, scipy.integrate
A, C = 7.5646e-15, 2.99792458e10
KPH = 100 * 1.60218e-12 / 1.380649e-16
f, beta, mu, r = 3.4e13 / KPH ** 1.6, 1.6, 0.14, 0.25

def T_of_h(h, P):
    V = h / ((1 + 1 / r) * P)                              # P V^(1-mu) = r f T^beta
    return np.maximum(P * V ** (1 - mu) / (r * f), 0.0) ** (1 / beta)

def precursor_curve(j, P, chi, h_max, n=4000):
    B = 3 * j * j / (chi * C * C)
    def rhs(h, y):
        E = y[0]; g = E - A * T_of_h(h, P) ** 4
        return [B * h / g] if g > 0 else [0.0]
    h0 = 1e-12 * h_max
    sol = scipy.integrate.solve_ivp(rhs, (h0, h_max), [np.sqrt(B) * h0], method="LSODA", rtol=1e-9, atol=1e-30,
                                    dense_output=True, t_eval=np.geomspace(h0, h_max, n))
    h = sol.t; E = sol.y[0]; Tm = T_of_h(h, P); Tr = (E / A) ** 0.25
    return dict(h=h, E=E, T_m=Tm, T_r=Tr, B=B)

if __name__ == "__main__":
    S = _paths.RESULTS / "poc1" / "sim"
    js = json.load(open(_paths.RESULTS / "poc1" / "runs" / "tau0.4348_rho0_2.json")); Cc = js["coupled"]
    t = 0.25e-9; mf = Cc["m_f"] * 0.25 ** (31 / 23); j = (31 / 23) * mf / t; P = Cc["p_f_heat"] * 0.25 ** (16 / 23)
    Ts = KPH * 0.25 ** (10 / 23)
    out = {}
    for chi in (10, 1):
        d = np.load(S / f"rho2_N300_chi{chi:g}_0.250ns.npz")
        Tm_s, Tr_s = d["T_material"], d["T_rad"]
        cur = precursor_curve(j, P, chi, h_max=(1 + 1 / r) * P * 5.0)
        # compare T_r/T_m at given T_m/T_s over the front region (cold side of the heat front)
        mc = d["m"] - 0.5 * np.diff(d["m"], prepend=0.0); mh = float(d["m_heat"])
        sel = (mc > 0.5 * mh) & (mc < 1.0 * mh) & (Tm_s > 0.02 * Ts)
        levels = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
        rows = []
        for L in levels:
            k = np.flatnonzero(sel & (np.abs(Tm_s / Ts - L) < 0.25 * L))
            if not k.size: continue
            sim_ratio = float(np.median(Tr_s[k] / Tm_s[k]))
            th = float(np.interp(L * Ts, cur["T_m"], cur["T_r"] / np.maximum(cur["T_m"], 1e-30)))
            rows.append((L, sim_ratio, th))
        out[chi] = dict(B=cur["B"], rows=rows)
        print(f"chi={chi:<3g} B={cur['B']:.3e}  T_r/T_m at T_m/T_s = " + "  ".join(f"{L:.2f}: sim {a:.3f} theory {b:.3f}" for L, a, b in rows), flush=True)
    json.dump(out, open(_paths.RESULTS / "poc3" / "inner_precursor_test.json", "w"), indent=1)

    # figure: phase curve T_r/T_m vs T_m/T_s, theory (lines) and the runs' cells behind the heat front (dots)
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4), constrained_layout=True)
    for chi, col in ((10, "#2f6fd0"), (1, "#d9822b")):
        d = np.load(S / f"rho2_N300_chi{chi:g}_0.250ns.npz"); mc = d["m"] - 0.5 * np.diff(d["m"], prepend=0.0); mh = float(d["m_heat"])
        sel = (mc > 0.5 * mh) & (mc < 1.0 * mh)
        ax.plot(d["T_material"][sel] / Ts, d["T_rad"][sel] / d["T_material"][sel], "o", ms=4, color=col, alpha=0.6, label=f"rad-hydro $\\chi$={chi}")
        cur = precursor_curve(j, P, chi, h_max=(1 + 1 / r) * P * 5.0)
        ax.plot(cur["T_m"] / Ts, cur["T_r"] / cur["T_m"], "-", color=col, lw=1.8, label=f"inner layer, $B=3j^2/\\chi c^2$")
    ax.set_xlim(0.05, 1); ax.set_ylim(0.95, 3); ax.set_xlabel("$T_m/T_s$"); ax.set_ylabel("$T_r/T_m$")
    ax.set_title("2T precursor at the heat front (Garnier point, 0.25 ns)", fontsize=9, loc="left"); ax.legend(fontsize=7, frameon=False)
    ax.grid(True, color="#e6e6e6"); fig.savefig(_paths.RESULTS / "poc3" / "figures" / "poc3_inner_precursor.png", dpi=170)
