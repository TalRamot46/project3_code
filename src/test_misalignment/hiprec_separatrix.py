"""High-precision shooting of the subsonic heat-wave solution down to the ablation surface.

    uv run python -m test_misalignment.hiprec_separatrix test6 [--prec 200] [--y-end 1e-7] [--xsi-f-method scaling|shooting] [--verify-xsi-f]

Why.  The self-similar subsonic solution (menahem_new.subsonic_heat_wave_og) is shot from the heat front inward with
the free-surface condition P(0) = 0.  Near the surface the exact solution is isothermal (T -> 1) with
V ~ V1/xi, P ~ P1 xi and U ~ U1 ln xi (the infinite escape speed of an isothermal free surface).  Integrated inward,
this solution is a separatrix: a shot with P_f above the root P_f* leaves it at some xi* and ends with a finite P(0)
(the analytic density then flattens), one below it ends with P < 0 (the integration crashes), and
xi* ~ (P_f - P_f*)^p with p ~ 0.2-0.3.  In double precision the ODE round-off (~1e-13) sets a floor on how close the
shot can follow the separatrix: for Al it leaves it at xi ~ 1e-2 xi_f whatever P_f is.

How.  Same ODE (fode) and front asymptotics, evaluated in arb ball arithmetic (python-flint, `prec` bits; radii are
dropped after every step, so this is plain multiprecision), integrated with an adaptive Bulirsch-Stoer
(modified midpoint + polynomial extrapolation in h^2) in w = ln(xi_f - xi) near the front and s = ln xi beyond
xi_f/2.  P_f is bisected on the departure direction (d ln P / d ln xi -> 0 above the root, > 1.5 or P <= 0 below),
until a shot follows the separatrix to y_end = xi/xi_f.  That shot is tabulated (V, V', P, P', U on a log grid)
and saved as results/patching_poc/separatrix_<label>.npz, used by final_tests_figures.analytic_on_grid.
xi_f is then refined to T(surface) = 1 (the double-precision xi_f carries the shooting noise), either
  --xsi-f-method scaling (default): one separatrix at the double-precision xi_f, then the exact scaling symmetry of
      the ODE (SubsonicHeatWave.scaling_exponents: T -> lam^theta T, P -> lam^bP P, y = xi/xi_f invariant) gives
      xi_f = lam xi_f0 with lam = T_s^(-1/theta), and P_f ~ lam^bP P_f0 as the bisection guess; or
  --xsi-f-method shooting: a secant on T_s(xi_f) = 1 (one separatrix bisection per secant step).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import flint
from flint import arb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_misalignment import final_figures as FF  # noqa: E402
from test_misalignment import final_tests_figures as M  # noqa: E402

CACHE = M.SOLVER_CACHE

# The shot starts at xi_f (1 - EPS_FRONT) from the leading-order front asymptotics.  The neglected next order shifts xi_f
# and P_f by ~ EPS_FRONT^delta, delta = 1/q.  With the former 1e-6 the shift was 4e-5 in gold (delta = 0.46), 5e-4 in copper
# (0.31) and 6e-3 in aluminum (0.19).  At 1e-60 it is below 1e-11 in all tests; the precision must exceed 60 digits.
EPS_FRONT = "1e-60"


class HiPrecHeatWave:
    def __init__(self, h, prec=320, tol=1e-40):
        flint.ctx.prec = prec
        self.prec = prec
        A = lambda v: arb(float(v))
        self.c, self.c1, self.c2, self.c3 = A(h.c), A(h.c1), A(h.c2), A(h.c3)
        self.n, self.k, self.q, self.r, self.beta = A(h.n), A(h.k), A(h.q), A(h.r), A(h.beta)
        self.tol = arb(tol)
        self.nstep = self.nrej = 0
        self.nfev = 0

    # ---- the ODE of SubsonicHeatWave.fode, x = (V, V', P, P', U)
    def f(self, xsi, x):
        self.nfev += 1
        c, c1, c2, c3, n, k, q, r = self.c, self.c1, self.c2, self.c3, self.n, self.k, self.q, self.r
        V, Vp, P, Pp, U = x
        cxsi = c * xsi
        Up = cxsi * Vp + c1 * V
        com = (c1 + c) * cxsi * Vp + (c2 + c) * Up
        cxsi2 = cxsi * cxsi
        Vpp = (V ** (-q) * P ** (1 - n)) * (cxsi * ((1 + 1 / r) * P * Vp + 1 / r * V * Pp) + P * V * ((1 + 1 / r) * c1 + c3 / r)) \
            - k * q / V * P * Vp * Vp - (n - 1) * V / P * Pp * Pp - (q + k * n + 1) * Pp * Vp + V * com
        Vpp = Vpp / (k * P - cxsi2 * V)
        Ppp = -cxsi2 * Vpp - com
        return [Vp, Vpp, Pp, Ppp, Up]

    def front(self, xsi, xsi_f, Pf):
        """SubsonicHeatWave.get_asymptotic_solution_near_front in arb."""
        delta = 1 / self.q
        Vstar = (-(1 + 1 / self.r) * self.q * self.c / self.k * xsi_f * Pf ** (1 - self.n)) ** delta
        dxsi = xsi_f - xsi
        cxsif2 = (self.c * xsi_f) ** 2
        V = Vstar * dxsi ** delta
        Vp = -delta * V / dxsi
        return [V, Vp, Pf - V * cxsif2, -Vp * cxsif2, V * self.c * xsi_f]

    # ---- Bulirsch-Stoer in an arbitrary independent variable t, xi = X(t), dx/dt = f(X(t), x) X'(t)
    def _rhs(self, t, y, X, dX):
        xi = X(t)
        d = dX(t)
        return [v * d for v in self.f(xi, y)]

    def _mmid(self, t, y, H, nsub, X, dX):
        h = H / nsub
        z0 = y
        f0 = self._rhs(t, z0, X, dX)
        z1 = [a + h * b for a, b in zip(z0, f0)]
        for m in range(1, nsub):
            fm = self._rhs(t + m * h, z1, X, dX)
            z0, z1 = z1, [a + 2 * h * b for a, b in zip(z0, fm)]
        fn = self._rhs(t + H, z1, X, dX)
        return [(a + b + h * g) / 2 for a, b, g in zip(z1, z0, fn)]

    def bs_step(self, t, y, H, X, dX, kmax=16):
        """One extrapolated step; returns (y_new, relative error estimate)."""
        seq = [2 * (j + 1) for j in range(kmax)]
        T = []
        err = None
        for j, nj in enumerate(seq):
            row = [self._mmid(t, y, H, nj, X, dX)]
            for i in range(1, j + 1):
                fac = (arb(seq[j]) / seq[j - i]) ** 2 - 1
                row.append([a + (a - b) / fac for a, b in zip(row[i - 1], T[j - 1][i - 1])])
            T.append(row)
            if j >= 3:
                e = max(abs(float((a - b) / (abs(a) + arb(1e-300)))) for a, b in zip(row[j], row[j - 1]))
                err = e
                if e < float(self.tol) * 1e-2:
                    break
        return [v.mid() for v in T[-1][-1]], err, len(T)

    def integrate(self, t0, t1, y, X, dX, H, stop=None, record=None):
        """Adaptive BS from t0 to t1 (either direction).  stop(t, y) -> None to go on or a verdict to return.
        record: sorted list of t values (in the direction of integration) at which y is stored."""
        t = t0
        sgn = 1 if t1 > t0 else -1
        H = (abs(H) * sgn).mid()
        rec_i = 0
        out = []
        tol = float(self.tol)
        while (t1 - t) * sgn > 0:
            target = t1
            if record is not None and rec_i < len(record):
                target = record[rec_i]
            hit = (t + H - target) * sgn >= 0
            Hs = (target - t).mid() if hit else H
            try:
                ynew, err, used = self.bs_step(t, y, Hs, X, dX)
            except (ValueError, ZeroDivisionError):
                return "fail", t, y, out
            bad = any(not v.is_finite() for v in ynew) or ynew[2] <= 0 or ynew[0] <= 0
            if err is None or err > tol or bad:
                if abs(float(Hs)) < 1e-20:          # a singular point (sonic, k P = (c xi)^2 V, or P = 0)
                    return "fail", t, y, out
                H = (Hs / 3).mid()
                self.nrej += 1
                continue
            t, y = (t + Hs).mid(), ynew
            self.nstep += 1
            if hit and record is not None and rec_i < len(record):
                out.append((t, y))
                rec_i += 1
                if (t1 - t) * sgn <= 0:
                    break
            fac = 0.9 * (tol / max(err, 1e-300)) ** (1.0 / (2 * used + 1))
            H = (Hs * min(4.0, max(0.2, fac))).mid()
            if stop is not None:
                v = stop(t, y)
                if v is not None:
                    return v, t, y, out
        return "end", t, y, out

    # ---- one shot from the front to y_end = xi_end / xi_f
    def shot(self, Pf, xsi_f, y_end, record_y=None, eps=EPS_FRONT):
        # exact midpoints throughout: arb trims a midpoint's precision to its radius, which would add noise
        Pf, xsi_f, eps = Pf.mid(), xsi_f.mid(), arb(eps)
        xi_star = (xsi_f * (1 - eps)).mid()
        y0 = [v.mid() for v in self.front(xi_star, xsi_f, Pf)]
        half = xsi_f / 2
        # segment A: w = ln(xi_f - xi), xi from xi_f(1-eps) to xi_f/2
        XA = lambda w: xsi_f - w.exp()
        dXA = lambda w: -w.exp()
        wa0, wa1 = (xsi_f - xi_star).log().mid(), (xsi_f - half).log().mid()
        recA = recB = None
        if record_y is not None:
            ys = [arb(float(v)) for v in record_y]
            eps_f = max(float(eps), 1e-13)
            recA = sorted(((xsi_f - v * xsi_f).log().mid() for v in ys if float(v) > 0.5 and float(v) < 1 - 2 * eps_f), key=float)
            recB = sorted(((v * xsi_f).log().mid() for v in ys if float(v) < 0.5), key=float, reverse=True)
        verdict, t, y, outA = self.integrate(wa0, wa1, y0, XA, dXA, H=arb("0.1"), record=recA)
        if verdict != "end":
            return "below", None, []
        # segment B: s = ln xi, from ln(xi_f/2) down to ln(y_end xi_f)
        XB = lambda s: s.exp()
        dXB = lambda s: s.exp()
        sb0, sb1 = half.log().mid(), (arb(float(y_end)) * xsi_f).log().mid()

        def stop(s, y):
            xi = s.exp()
            if y[2] <= 0:
                return "below"
            L = float(xi * y[3] / y[2])
            if float(self.k * y[2] / ((self.c * xi) ** 2 * y[0])) < 1.02:   # heading into the sonic singularity
                return "below"
            if float(xi / xsi_f) < 0.05:
                if L < 0.5:
                    return "above"
                if L > 1.5:
                    return "below"
            return None

        verdict, t, y, outB = self.integrate(sb0, sb1, y, XB, dXB, H=arb("-0.05"), stop=stop, record=recB)
        if verdict in ("fail",):
            verdict = "below"
        rows = [(XA(w), v) for w, v in outA] + [(XB(s), v) for s, v in outB]
        return verdict, (t, y), rows


def separatrix(test, prec=320, y_end=1e-8, y_class=1e-10, verbose=True, xsi_f=None, width=None, Pf_guess=None):
    """Bisect P_f until the two bracketing shots leave the separatrix only below y_class, then tabulate both down to
    y_end and return the upper one; their difference is the error estimate."""
    h = M.tight_solver(test).heat_solver
    hp = HiPrecHeatWave(h, prec=prec)
    xsi_f = arb(float(h.xsi_f) if xsi_f is None else xsi_f)
    Pf0 = arb(float(h.Pf) if Pf_guess is None else Pf_guess)
    t0 = time.time()
    depart = {}
    width = 2.0 ** (-(prec - 30)) if width is None else width

    def classify(Pf):
        v, last, _ = hp.shot(Pf, xsi_f, y_class)
        depart[float(Pf)] = float(last[0].exp() / xsi_f) if last else 1.0
        return v

    lo = hi = None
    for e in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
        a, b = (Pf0 * (1 - arb(e))).mid(), (Pf0 * (1 + arb(e))).mid()
        va, vb = classify(a), classify(b)
        if verbose:
            print(f"  bracket +-{e:g}: {va} / {vb}  ({time.time()-t0:.0f}s)", flush=True)
        if va == "below" and vb == "above":
            lo, hi = a, b
            break
    assert lo is not None, "no bracket"
    it = 0
    while float((hi - lo) / Pf0) > width:
        mid = ((lo + hi) / 2).mid()
        v = classify(mid)
        it += 1
        if v == "end":
            lo = hi = mid
            break
        if v == "above":
            hi = mid
        else:
            lo = mid
        if verbose and it % 10 == 0:
            print(f"  it {it:3d}: (hi-lo)/Pf = {float((hi-lo)/Pf0):.2e}, shots leave the separatrix at y = "
                  f"{depart[float(lo)]:.1e} (below) / {depart[float(hi)]:.1e} (above)  ({time.time()-t0:.0f}s)", flush=True)
    if verbose:
        print(f"  final: (hi-lo)/Pf = {float((hi-lo)/Pf0):.2e}, departures at y = {depart[float(lo)]:.1e} / {depart[float(hi)]:.1e}")
    ygrid = np.unique(np.r_[np.geomspace(y_end, 0.5, 1600), 1 - np.geomspace(0.5, 1e-9, 700)])

    def table(Pf):
        _, _, rows = hp.shot(Pf, xsi_f, y_end, record_y=ygrid)
        xi = np.array([float(r[0]) for r in rows])
        Y = np.array([[float(c) for c in r[1]] for r in rows])
        o = np.argsort(xi)
        return xi[o], Y[o]

    xi, Y = table(hi)
    xi2, Y2 = table(lo)
    n = min(len(xi), len(xi2))
    rel = np.max(np.abs(Y[-n:, [0, 2, 4]] / Y2[-n:, [0, 2, 4]] - 1))
    T = (Y[:, 2] * Y[:, 0] ** float(h.k)) ** (1 / float(h.beta))
    L = xi * Y[:, 3] / Y[:, 2]
    res = dict(test=test, xsi_f=float(xsi_f), Pf=float(hi), Pf_str=hi.str(45, radius=False),
               Pf_double=float(h.Pf), xi=xi, V=Y[:, 0], Vp=Y[:, 1], P=Y[:, 2], Pp=Y[:, 3], U=Y[:, 4], T=T,
               prec=prec, y_end=y_end, y_class=y_class, depart_lo=depart[float(lo)], depart_hi=depart[float(hi)],
               lo_hi_maxrel=rel, seconds=time.time() - t0)
    if verbose:
        print(f"  {test}: P_f* = {res['Pf_str']}  (double {float(h.Pf)!r}, rel diff {float(hi/Pf0)-1:+.2e})")
        print(f"  table: {xi.size} points, y in [{xi[0]/float(xsi_f):.1e}, {xi[-1]/float(xsi_f):.6f}]; "
              f"upper vs lower shot max rel diff (V, P, U) = {rel:.1e}")
        for yy in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
            i = int(np.argmin(np.abs(np.log(xi / float(xsi_f) / yy))))
            print(f"    y={xi[i]/float(xsi_f):.1e}: T={T[i]:.8f}  dlnP/dlnxi={L[i]:+.4f}  "
                  f"-dlnV/dlnxi={-xi[i]*Y[i,1]/Y[i,0]:+.4f}  U={Y[i,4]:+.4f}")
    return res


def surface_T(test, xsi_f, Pf_guess, prec=320):
    """T on the separatrix at y = 1e-5 (where it has levelled off), for a given xi_f; P_f bisected to 1e-32."""
    r = separatrix(test, prec=prec, y_end=1e-5, y_class=1e-7, verbose=False, xsi_f=xsi_f, width=1e-32,
                   Pf_guess=Pf_guess)
    return float(r["T"][0]), r["Pf"]


def scaling_exponents(h):
    """(aV, bP, theta) of the scaling symmetry of the ablated-region ODE; same as SubsonicHeatWave.scaling_exponents
    (recomputed here so that solvers pickled before that method existed also work)."""
    aV = 2.0 * (float(h.n) - 2.0) / (1.0 - float(h.n) - float(h.q))
    bP = aV + 2.0
    return aV, bP, (bP + float(h.k) * aV) / float(h.beta)


def refine_xsi_f(test, prec=320, tol=1e-10, verbose=True, method="scaling", verify=False):
    """xi_f such that T_surface = 1 (the condition SubsonicHeatWave.find_xsi_f imposes in double precision).
    method="scaling": one separatrix at the double-precision xi_f, then the exact rescaling (verify=True re-shoots
    at the rescaled xi_f and repeats while |T_s - 1| > tol; Test 1 lands at T_s - 1 = 7e-13 after one step);
    method="shooting": secant on T_surface(xi_f) = 1."""
    assert method in ("scaling", "shooting"), method
    h = M.tight_solver(test).heat_solver
    if method == "scaling":
        return _refine_xsi_f_scaling(test, h, prec=prec, tol=tol, verbose=verbose, verify=verify)
    x0 = float(h.xsi_f)
    T0, P0 = surface_T(test, x0, float(h.Pf), prec)
    x1 = x0 * (1 + 1e-5)
    T1, P1 = surface_T(test, x1, P0, prec)
    if verbose:
        print(f"  xi_f = {x0!r}: T_s - 1 = {T0-1:+.3e};  {x1!r}: {T1-1:+.3e}", flush=True)
    for _ in range(8):
        x2 = x1 - (T1 - 1) * (x1 - x0) / (T1 - T0)
        P2g = P1 + (P1 - P0) * (x2 - x1) / (x1 - x0)
        T2, P2 = surface_T(test, x2, P2g, prec)
        if verbose:
            print(f"  xi_f = {x2!r}: T_s - 1 = {T2-1:+.3e}", flush=True)
        x0, T0, P0, x1, T1, P1 = x1, T1, P1, x2, T2, P2
        if abs(T2 - 1) < tol:
            break
    return x1, P1


def _refine_xsi_f_scaling(test, h, prec=320, tol=1e-10, verbose=True, verify=False, maxit=4):
    aV, bP, theta = scaling_exponents(h)
    x, Pg = float(h.xsi_f), float(h.Pf)
    for it in range(maxit):
        T, P = surface_T(test, x, Pg, prec)
        if verbose:
            print(f"  xi_f = {x!r}: T_s - 1 = {T-1:+.3e}", flush=True)
        if abs(T - 1) < tol:
            break
        lam = T ** (-1.0 / theta)
        x, Pg = x * lam, P * lam ** bP
        if verbose:
            print(f"  scaling (theta = {theta:.6g}, bP = {bP:.6g}): lam = {lam!r} -> xi_f = {x!r}", flush=True)
        if not verify:
            break
    return x, Pg


def rescale(res, h):
    """The separatrix table at an arbitrary xi_f, mapped by the exact scaling symmetry onto the one with T(surface) = 1
    (T is taken at the first table point, y = y_end, where T - 1 < 1e-9)."""
    aV, bP, theta = scaling_exponents(h)
    lam = float(res["T"][0]) ** (-1.0 / theta)
    out = dict(res)
    for key, p in (("xsi_f", 1.0), ("xi", 1.0), ("Pf", bP), ("P", bP), ("Pp", bP - 1), ("V", aV), ("Vp", aV - 1), ("U", aV + 1)):
        out[key] = res[key] * lam ** p
    out["T"] = res["T"] / res["T"][0]
    out["Pf_str"] = repr(out["Pf"])
    out["lam"] = lam
    return out


def path_for(test):
    return CACHE / f"separatrix_{FF.SOLVER_PKL[test]}.npz"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="+")
    ap.add_argument("--prec", type=int, default=320)
    ap.add_argument("--y-end", type=float, default=1e-8)
    ap.add_argument("--xsi-f-method", choices=("rescale", "scaling", "shooting"), default="rescale",
                    help="rescale: one shooting at the double-precision xi_f, mapped by the scaling symmetry")
    ap.add_argument("--verify-xsi-f", action="store_true", help="scaling: re-shoot at the rescaled xi_f to confirm T_s = 1")
    a = ap.parse_args(argv)
    for test in a.tests:
        if a.xsi_f_method == "rescale":
            res = rescale(separatrix(test, prec=a.prec, y_end=a.y_end), M.tight_solver(test).heat_solver)
        else:
            xf, Pg = refine_xsi_f(test, prec=a.prec, method=a.xsi_f_method, verify=a.verify_xsi_f)
            res = separatrix(test, prec=a.prec, y_end=a.y_end, xsi_f=xf, Pf_guess=Pg)
        res["xsi_f_double"] = float(M.tight_solver(test).heat_solver.xsi_f)
        np.savez(path_for(test), **res)
        print(f"  wrote {path_for(test)}  ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
