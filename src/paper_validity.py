"""Paper Sec. V: the two parameters that decide how well the self-similar solution agrees with a simulation.

    python3 paper_validity.py                 # from src/: figure validity_parameters.pdf
    python3 paper_validity.py --table         # the numbers of the table and of the text of Sec. V

Patching parameter        Pi - 1    Pi = p_sh(m_f) / p_sh(0) of the shocked solution
Equilibration parameter   t / t_eq  t_eq = (de/dT)_rho / (4 a c kappa_R T^3) of the ablated solution, at y = m/m_f = 0.05
                          t / t_eq > 7 is the condition for equilibrium (at y = 0.05 it equals the median over the hot
                          plasma that md/misalignment uses: 7.0 in gold at 0.1 ns, 7.5 in aluminum at 2 ns)

Both are evaluated with the solution alone: the profiles of the ablated region from the supplementary CSV files of the
paper, the shocked region integrated here.  The errors come from the stored cold-start runs: gray diffusion with the
coupling multiplied by 1000 (chi1000, one temperature), and gray diffusion (2T), S_8 and IMC at the physical coupling.
See md/misalignment/README.md (causes B and C), 01 (t/t_eq) and 09 (why omega does not enter t_eq).
Output: PAPER_FIGS (default ../../subsonic_self_similar_paper/figs)/validity_parameters.pdf; PNG=1 also writes a png.
"""
import os, sys, warnings
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.normpath(os.path.join(HERE, "..", "..", "subsonic_self_similar_paper"))
OUT = os.environ.get("PAPER_FIGS", os.path.join(PAPER, "figs"))
CSV = os.path.join(PAPER, "supplementary")
R = os.path.join(HERE, "..", "results")
C, NS, HEV_K = 2.99792458e10, 1e-9, 1.160451812e6
SIG = 5.670374419e-5 * HEV_K**4                                   # erg/cm^2/s/HeV^4
Y_REF = 0.05                                                      # the element at which t_eq is evaluated
T_EQ_MIN = 7                                                      # t/t_eq of an equilibrated ablated region

AU = dict(g=1.25, f=3.4e13, be=1.6, mu=0.14, k0=7200, al=1.5, la=0.2, tau=0.0, rho0=19.32, om=0.0)
TESTS = {1: AU, 2: dict(AU, tau=158 / 1285), 3: dict(AU, om=0.5), 4: dict(AU, om=-0.5),
         5: dict(g=1.4, f=5.7e13, be=1.35, mu=0.14, k0=2237, al=2.21, la=0.29, tau=0.0, rho0=8.96, om=0.0),
         6: dict(g=1.3, f=9.04e13, be=1.2, mu=0.0, k0=1487, al=3.1, la=0.3685, tau=0.0, rho0=2.78, om=0.0)}
XIF = {1: .4277887, 2: .3503042, 3: .4277887, 4: .4277887, 5: .4265481, 6: .3823835}      # Table II of the paper
PF = {1: .3871722, 2: .4372363, 3: .3871722, 4: .3871722, 5: .4336261, 6: .3947419}
S0 = {1: 1.67159, 2: 2.01648, 3: 1.67159, 4: 1.67159, 5: 1.44741, 6: 1.18548}
I_OD = {1: 1.2568, 2: 1.2942, 3: 1.2568, 4: 1.2568, 5: 1.2279, 6: 1.0902}                  # integral of Eq. (68)
FILE = {1: "ablated_test1_3_4.csv", 2: "ablated_test2.csv", 3: "ablated_test1_3_4.csv", 4: "ablated_test1_3_4.csv",
        5: "ablated_test5.csv", 6: "ablated_test6.csv"}

T3 = "misalignment/test3_on_the_solver/runs/cold_2T_30K%s.npz"    # to 2 ns, with the time series of the shock
T3L = "misalignment/test3_photon_leakage/runs/long_cold_"         # to 50 ns, profiles only
RUNS = {1: "final/test1/runs/cold_%s.npz", 2: "final/test2/runs/cold_%s.npz", 4: "final/test4/runs/cold_%s.npz",
        5: "misalignment/cu_long/runs/cold_%s.npz", 6: "misalignment/al_long/runs/cold_%s.npz"}


class Solution:
    """The patched solution of one test, t in ns, m in g/cm^2 (exponents and scales of App. A and B of the paper)."""

    def __init__(s, i):
        s.i, P = i, TESTS[i]; s.P = P; al, la, be, mu, tau, om = (P[k] for k in ("al", "la", "be", "mu", "tau", "om")); s.r = r = P["g"] - 1
        D, D2 = 4 + 2 * la - 4 * mu, 2 + la - 2 * mu
        s.am, s.bm, s.cm = (2*be - be*la - 8 - 2*al + mu*(4+al))/D, (mu-2)/D, (3*mu - 2*la - 2 + tau*(2*(be-al-4) - be*la + mu*(4+al)))/D
        s.av, s.bv, s.cv = (4 + al - 2*be)/D2, 1/D2, (tau*(4 + al - 2*be) - 1)/D2
        s.au, s.bu, s.cu = (mu*(4+al) - be*(2+la))/D, mu/D, (tau*(mu*(4+al) - be*(2+la)) - mu)/D
        s.ap, s.bp, s.cp = (mu*(4+al) - be*la - 4 - al)/D2, (mu-1)/D2, (tau*(mu*(4+al) - be*la - 4 - al) + 1 - mu)/D2
        s.eta = (tau*(3*be*la + 2*be + 2*al - 8 - 8*la + 4*mu - 3*al*mu) + 3*mu - 2)/D
        n = (4 + al)/be; A = 1e9**tau*(r*P["f"])**(1/be); B = 16*SIG/P["k0"]/(3*be*(r*P["f"])**n)
        sc = lambda a, b, c: A**-a * B**-b * NS**-c
        s.mf1, s.vst, s.ust, s.pst = XIF[i]*sc(s.am, s.bm, s.cm), sc(s.av, s.bv, s.cv), sc(s.au, s.bu, s.cu), sc(s.ap, s.bp, s.cp)
        s.E1 = -S0[i]/(2*s.cu + s.cm)*sc(2*s.au + s.am, 2*s.bu + s.bm, 2*s.cu + s.cm)
        y, V, U, Pp, T = np.loadtxt(os.path.join(CSV, FILE[i]), delimiter=",", skiprows=1).T
        s.y, s.V, s.T, ly = y, V, T, np.log(y); s.fV, s.fU, s.fP, s.fT = (CubicSpline(ly, q) for q in (np.log(V), U, np.log(Pp), T))
        # shocked region: the piston problem
        ts = s.ts = -s.cp; s.a = a = (ts+2)*(1-om)/(2-om); b = (1+r)*a; c1 = s.c1 = om*(ts+2)/(2-om); c2 = s.c2 = (om+ts)/(2-om); c3 = ts + (1+r)*c1

        def rhs(x, q):
            v, u, p = q; d = a**3*x**2*v - b*p
            return [v*(c1*a**2*x*v - c2*a*u - c3*p/x)/d, v*(c3*a*p - c1*b*p + c2*a**2*x*u)/d, p*(-c1*a*b*x*v + c2*b*u + c3*a**2*x*v)/d]

        def shot(xs, full=False):
            v = r/(r+2)*((1-om)*xs)**(om/(1-om)); u = 2/r*a*xs*v
            q = solve_ivp(rhs, [xs, xs*1e-9], [v, u, r*u*u/(2*v)], rtol=1e-11, atol=1e-14, method="LSODA", dense_output=full)
            return q.sol if full else q.y[2, -1] - 1
        s.xs = brentq(shot, 0.5, 4, xtol=1e-13); s.sh = shot(s.xs, True)
        p0, v0 = s.pst/NS**-s.cp*PF[i], 1/P["rho0"]
        s.ms1 = s.xs*v0**(-1/(2-om))*p0**((1-om)/(2-om))*NS**a
        s.vsh, s.ush, s.psh = v0**(2/(2-om))*p0**(om/(2-om))*NS**c1, (v0*p0)**(1/(2-om))*NS**c2, p0*NS**ts

    mf = lambda s, t: s.mf1*t**-s.cm
    ms = lambda s, t: s.ms1*t**s.a
    Pi = lambda s, t: s.sh(s.mf(t)/s.ms(t)*s.xs)[2]

    def prefactor(s):
        """t_eq = prefactor T^(alpha+beta-4) rho^-(lambda+mu), T in HeV, rho in g/cm^3; [s]"""
        P = s.P; return P["be"]*P["f"]/(16*SIG*P["k0"])

    def teq_over_t(s, t, y=Y_REF):
        P = s.P; v = np.exp(s.fV(np.log(y)))*s.vst*t**-s.cv; T = s.fT(np.log(y))*t**P["tau"]
        return s.prefactor()*T**(P["al"]+P["be"]-4)*v**(P["la"]+P["mu"])/(t*NS)

    def equil(s, t, y=Y_REF):
        """the equilibration parameter t/t_eq"""
        return 1/s.teq_over_t(t, y)

    def time_of(s, q):
        """time [ns] at which t/t_eq = q"""
        return (q/s.equil(1.))**(-1/(2*s.eta))

    def G(s, y=Y_REF):
        """E_r/(a T^4) - 1 = G(y) t_eq/t, from the similarity profiles"""
        P = s.P; l = np.log(y)
        return 4/P["be"]*(P["be"]*(P["tau"] + s.cm*s.fT(l, 1)/s.fT(l)) + (P["mu"]+s.r)*(-s.cv + s.cm*s.fV(l, 1)))

    def depth(s, t):
        P = s.P; return P["k0"]*t**(-P["al"]*P["tau"])*(s.vst*t**-s.cv)**-P["la"]*s.mf(t)*I_OD[s.i]

    def xfdot(s, t):
        v, u, _ = s.sh(s.mf(t)/s.ms(t)*s.xs); return s.ush*t**s.c2*u - s.cm*s.mf(t)/(t*NS)*s.vsh*t**s.c1*v

    def profile(s, m, t):
        """rho, u, p (cgs) in the laboratory frame"""
        rho, u, p = (np.full(m.shape, np.nan) for _ in range(3)); mf, ms = s.mf(t), s.ms(t)
        a = (m < mf) & (m > 1e-6*mf) & (m < 0.99999*mf); l = np.log(m[a]/mf)
        rho[a], u[a], p[a] = np.exp(-s.fV(l))/(s.vst*t**-s.cv), s.ust*t**-s.cu*s.fU(l) + s.xfdot(t), s.pst*t**-s.cp*np.exp(s.fP(l))
        k = (m >= mf) & (m <= ms); q = s.sh(m[k]/ms*s.xs); rho[k], u[k], p[k] = 1/(s.vsh*t**s.c1*q[0]), s.ush*t**s.c2*q[1], s.psh*t**s.ts*q[2]
        return rho, u, p


def frame(path, t):
    """cells of a stored run at t [ns]: time, mass of the cell centers, cell masses, rho, u, p (None if not stored)"""
    if not os.path.exists(path): return None
    d = np.load(path); k = int(np.argmin(abs(np.log(np.maximum(d["t"], 1e-30)/(t*NS))))); t0 = d["t"][k]/NS
    if abs(np.log(t0/t)) > 0.03: return None
    n = int(d["ncell"][k]) if "ncell" in d.files else d["m"].shape[-1]; m = (d["m"][k][:n] if d["m"].ndim == 2 else d["m"]).astype(float)
    dm = np.diff(m, prepend=0.0); return (t0, m - dm/2, dm) + tuple(d[q][k][:n].astype(float) for q in ("rho", "u", "p"))


def run_files(i, phys, t):
    """the stored run(s) behind the paper; transport (sn8, imc1) with B_bath x 1.066, the bath of the Milne problem"""
    j = lambda x: os.path.join(R, x); b = "_milne" if phys in ("sn8", "imc1") else ""
    if i != 3: return [j(RUNS[i] % (phys + b))]
    if phys == "chi1000": return [j(T3 % "_chi1000")]
    if phys == "imc1" and t >= 50: return [j(T3L + "imc_keepab_milne_ic_s%d.npz" % k) for k in (51, 52)]
    return [j(T3L + phys + "_keepab" + b + ".npz")]


def errors(s, f, t):
    """shock lag, median entropy deficit of the shocked matter, density and velocity error at y = 0.1, energy ratio"""
    q = frame(f, t)
    if q is None: return None
    t0, m, dm, rho, u, p = q; ra, ua, pa = s.profile(m, t0); mf, ms, g = s.mf(t0), s.ms(t0), s.P["g"]
    h = 0.5*np.median(p[(m > .6*ms) & (m < .8*ms)]); j = np.where(p > h)[0][-1]; front = np.interp(h, [p[j+1], p[j]], [m[j+1], m[j]])
    k = (m > 1.5*mf) & (m < .97*ms); w = (m > .08*mf) & (m < .125*mf); a = m < 1.02*front
    E = np.sum(dm[a]*(p[a]/(s.r*rho[a]) + u[a]**2/2))/(s.E1*t0**(-2*s.cu - s.cm))
    return 1 - front/ms, 1 - np.median((p*rho**-g/(pa*ra**-g))[k]), np.mean(rho[w]/ra[w]) - 1, np.mean(u[w]/ua[w]) - 1, E


def table():
    names = ("chi1000", "2T", "sn8", "imc1")
    for i in TESTS:
        s = Solution(i); K = s.equil(1.)/s.depth(1.)**2
        print("Test %d: t_eq = %.1f ps T^%.2f rho^-%.4f; G = %.2f; t/t_eq = %.3f OD^2 ~ t^%.4f; t/t_eq = 7 at %.3f ns (OD %.2f), 25 at %.2f ns (OD %.1f), 100 at %.2f ns (OD %.1f); memory exponent (1+tau_s)/(-2 eta) = %.2f"
              % ((i, s.prefactor()*1e12, s.P["al"]+s.P["be"]-4, s.P["la"]+s.P["mu"], s.G(), K, -2*s.eta) + tuple(z for q in (T_EQ_MIN, 25, 100) for z in (s.time_of(q), (q/K)**.5)) + ((1+s.ts)/(-2*s.eta),)))
        for t in ((2, 20) if i < 3 else (2, 50)):
            row = "   %3g ns: y^ %.3f  Pi-1 %+.4f  OD %.1f  t/t_eq %.1f" % (t, s.mf(t)/s.ms(t), s.Pi(t)-1, s.depth(t), s.equil(t))
            for n in names:
                e = [x for x in (errors(s, f, t) for f in run_files(i, n, t)) if x]
                row += " | %s " % n + ("--" if not e else "lag %.4f ent %+.3f rho %+.3f u %+.3f E %.3f" % tuple(np.mean(e, axis=0)))
            print(row, "| estimate %.4f" % estimate(s, t))


def estimate(s, t): return 0.6*(s.Pi(t)-1) + 0.25*s.equil(t)**(-2/3)


def lag_series(s, phys, times):
    """shock lag from the stored time series of the shock mass, smoothed over +-15% in time"""
    f = os.path.join(R, T3 % ("_chi1000" if phys == "chi1000" else "") if s.i == 3 else RUNS[s.i] % phys); d = np.load(f)
    t, m = d["series_t"]/NS, d["m_shock"]; out = []
    for x in times:
        w = (t > x/1.15) & (t < x*1.15) & np.isfinite(m) & (m > 0)
        out.append(np.nan if x > t[-1]*1.001 or w.sum() < 4 else 1 - np.exp(np.polyval(np.polyfit(np.log(t[w]/x), np.log(m[w]), 1), 0))/s.ms(x))
    return np.array(out)


COL = {1: "#2a78d6", 2: "#1baf7a", 3: "#c98500", 4: "#d03b3b", 5: "#4a3aa7", 6: "#111111"}
MARK = {1: "o", 2: "s", 3: "^", 4: "v", 5: "D", 6: "p"}
NAME = {1: "1 (Au)", 2: "2 (Au, constant flux)", 3: r"3 (Au, $\omega=1/2$)", 4: r"4 (Au, $\omega=-1/2$)", 5: "5 (Cu)", 6: "6 (Al)"}


def mark(ax, i, x, y):
    """open marker at 2 ns, filled marker at the late time (20 ns in Tests 1 and 2, 50 ns in Tests 3-6)"""
    for n, (u, v) in enumerate(zip(x, y)):
        ax.plot([u], [v], MARK[i], ms=5, color=COL[i] if n else "white", mec="white" if n else COL[i], mew=0.5 if n else 1.2, zorder=5)


def figure():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import paper_style as ps
    sol = {i: Solution(i) for i in TESTS}
    span = {1: (.1, 20), 2: (.5, 20), 3: (.1, 2), 4: (.5, 50), 5: (.1, 50), 6: (.1, 50)}
    with plt.rc_context(dict(ps.RC, **{"lines.linewidth": 1.3, "axes.grid": False})):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.0, 5.5))
        for ax in (a, b, d): ax.set_xscale("log"); ax.set_yscale("log")
        x = np.geomspace(1e-4, 1, 50)
        a.fill_between(x, .5*x, x, color="0.88", lw=0, zorder=0); a.text(.55, .30, r"$(0.5$–$1)\,|\Pi-1|$", transform=a.transAxes, fontsize=8.5, color="0.35", rotation=0)
        z = np.geomspace(1, 3000, 50); b.plot(z, .25*z**(-2/3), color="0.55", lw=1.0, zorder=0); b.text(.42, .82, r"$0.25\,(t/t_{\mathrm{eq}})^{-2/3}$", transform=b.transAxes, fontsize=8.5, color="0.35")
        for i, s in sol.items():
            t = np.geomspace(*span[i], 36); one = lag_series(s, "chi1000", t); two = lag_series(s, "2T", t)
            P = np.abs(np.array([s.Pi(q)-1 for q in t])); q = s.equil(t); at = [2.0] + ([] if i == 3 else [20.0 if i < 3 else 50.0])
            k = [int(np.argmin(abs(np.log(t/z)))) for z in at]
            a.plot(P, one, color=COL[i]); mark(a, i, P[k], one[k])
            b.plot(q, two-one, color=COL[i]); mark(b, i, q[k], (two-one)[k])
            tt = np.geomspace(.1 if i != 4 else .3, 100, 60); d.plot([abs(s.Pi(z)-1) for z in tt], s.equil(tt), color=COL[i])
            z = 20. if i < 3 else 50.; mark(d, i, [abs(s.Pi(q)-1) for q in (2., z)], [s.equil(q) for q in (2., z)])
        a.set_xlim(2e-4, .7); a.set_ylim(6e-4, .3); a.set_xlabel(r"patching parameter $|\Pi-1|$"); a.set_ylabel("shock lag, one temperature")
        b.axvline(T_EQ_MIN, color="0.55", lw=.8, ls=(0, (1.5, 2)), zorder=0); b.text(6.2, 1.25e-3, r"$t/t_{\mathrm{eq}}=7$", fontsize=8, color="0.35", ha="right")
        b.set_xlim(.6, 2000); b.set_ylim(1e-3, .2); b.set_xlabel(r"equilibration parameter $t/t_{\mathrm{eq}}$"); b.set_ylabel("additional shock lag, diffusion")
        for i in (1, 3, 4):                                                    # (c) the same t/t_eq, three density profiles
            s = sol[i]
            for ph, ls in (("chi1000", "-"), ("2T", (0, (3.2, 1.8)))):
                f = os.path.join(R, T3 % ("_chi1000" if ph == "chi1000" else "")) if i == 3 else os.path.join(R, RUNS[i] % ph)
                t0, m, dm, rho, u, p = frame(f, 2.); ra, ua, pa = s.profile(m, t0); mf, mss = s.mf(t0), s.ms(t0); g = s.P["g"]; k = (m > 1.15*mf) & (m < (.86 if i == 4 else .965)*mss)
                q = (p*rho**-g/(pa*ra**-g))[k]; w = 9; q = np.convolve(np.pad(q, w//2, mode="edge"), np.ones(w)/w, "valid")   # mean over 9 cells
                c.plot(m[k]/mss, q, color=COL[i], ls=ls)
        c.axhline(1, color="0.55", lw=.7, zorder=0); c.set_xlim(0, 1); c.set_ylim(.62, 1.06); c.set_xlabel(r"$m/m_s(t)$ at $2$ ns"); c.set_ylabel(r"$\Sigma^{\mathrm{sim}}/\Sigma$ of the shocked matter")
        for y, z, i in ((.30, 1.022, 3), (.90, .922, 1), (.58, .797, 4)): c.text(y, z, "Test %d" % i, color="black", fontsize=8.5, ha="center")
        c.legend([Line2D([], [], color="0.2"), Line2D([], [], color="0.2", ls=(0, (3.2, 1.8)))], ["one temperature", "physical coupling"], loc="lower right", fontsize=8)
        X, Y = np.meshgrid(np.geomspace(1e-4, 1, 200), np.geomspace(.3, 1e4, 200)); Z = .6*X + .25*Y**(-2/3)
        cs = d.contour(X, Y, Z, levels=[.01, .03, .1], colors="0.6", linewidths=.8, zorder=0)
        d.set_xlim(2e-4, .7); d.set_ylim(.6, 3000); d.set_xlabel(r"patching parameter $|\Pi-1|$"); d.set_ylabel(r"equilibration parameter $t/t_{\mathrm{eq}}$")
        d.axhline(T_EQ_MIN, color="0.55", lw=.8, ls=(0, (1.5, 2)), zorder=0); d.text(.62, 7.7, r"$t/t_{\mathrm{eq}}=7$", fontsize=8, color="0.35", ha="right", va="bottom")
        for lev, (px, py) in {.01: (8e-4, 132), .03: (8e-4, 25), .1: (8e-4, 2.4)}.items(): d.text(px, py, r"$%g\%%$" % (100*lev), fontsize=8, color="0.35", va="bottom")
        for ax, l in zip((a, b, c, d), "abcd"): ax.text(-.005, 1.025, "(%s)" % l, transform=ax.transAxes, fontsize=ps.LETTER_SIZE)
        h = [Line2D([], [], color=COL[i], marker=MARK[i], ms=5, mec="white", mew=.5) for i in TESTS]
        fig.legend(h, ["Test " + NAME[i] for i in TESTS], loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(.5, 1.005), frameon=False, columnspacing=1.6)
        fig.subplots_adjust(left=.09, right=.99, bottom=.08, top=.885, wspace=.24, hspace=.33)
        os.makedirs(OUT, exist_ok=True); fig.savefig(os.path.join(OUT, "validity_parameters.pdf"))
        if os.environ.get("PNG"): fig.savefig(os.path.join(os.environ["PNG"], "validity_parameters.png"), dpi=170)


if __name__ == "__main__":
    table() if "--table" in sys.argv else figure()
