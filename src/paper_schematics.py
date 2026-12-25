"""Schematic figures of the paper (Introduction, statement of the problem, patching method).

    uv run python paper_schematics.py            # from src/
Output in PAPER_FIGS (default ../../subsonic_self_similar_paper/figs):
  schematic_regimes.pdf   supersonic and subsonic heat waves: T, rho and p versus the Lagrangian mass (a, b) and versus the
                          position (c, d) (drawn, not to scale)
  schematic_setup.pdf     the driven slab: bath, blow-off, heat front, shock and unperturbed material (drawn, not to scale)
  schematic_xt.pdf        the regions of the subsonic flow in the x-t plane, with paths of mass elements (drawn, not to scale)
  schematic_patching.pdf  the two self-similar solutions of Test 1 at 2 ns and the patched solution (computed)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
import paper_style as ps

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("PAPER_FIGS", os.path.normpath(os.path.join(HERE, "..", "..", "subsonic_self_similar_paper", "figs")))
C_T, C_R, C_P = "#c81e1e", "#1f4fb4", "#1a7f37"
HOT, SHK, COLD = "#fbe3d6", "#d5e4f3", "#ececec"
RC = dict(ps.RC, **{"axes.grid": False, "xtick.minor.visible": False, "ytick.minor.visible": False})


def _arrow(ax, a, b, color="black", lw=1.3, ms=9, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0, **kw))


def _wave(ax, x0, x1, y, color=C_T, amp=0.018, n=4):
    """An incoming photon: a wavy line that ends in an arrow head."""
    x = np.linspace(x0, x1 - 0.035 * abs(x1 - x0) - 0.012, 200)
    ax.plot(x, y + amp * np.sin(2 * np.pi * n * (x - x0) / (x1 - x0)), color=color, lw=1.2, solid_capstyle="round")
    _arrow(ax, (x[-1], y), (x1, y), color=color, lw=1.2, ms=8)


def _axes(ax, title, var="m", x_axis=0.0):
    """Frame of one panel: the axes (the vertical one at x_axis), the title and the incoming radiation."""
    ax.set_xlim(-0.24, 1.08); ax.set_ylim(-0.2, 1.16); ax.axis("off")
    _arrow(ax, (0, 0), (1.05, 0), lw=1.0); _arrow(ax, (x_axis, 0), (x_axis, 1.12), lw=1.0)
    ax.text(1.05, -0.045, f"${var}$", ha="center", va="top", fontsize=11); ax.text(0.5, 1.13, title, ha="center", va="bottom", fontsize=10)
    ax.text(-0.13, 0.565, "Incoming\nradiation", ha="center", va="bottom", fontsize=8.5, linespacing=1.1)
    for y in (0.50, 0.41, 0.32): _wave(ax, -0.225, -0.015, y, amp=0.012, n=3)


def regimes():
    with plt.rc_context(RC):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.0, 5.0), gridspec_kw=dict(wspace=0.06, hspace=0.05))
        # (a) supersonic: the density stays rho_0
        _axes(a, "Supersonic"); mf = 0.62
        a.add_patch(Rectangle((0, 0), mf, 1.0, color=HOT, lw=0, zorder=0)); a.add_patch(Rectangle((mf, 0), 0.36, 1.0, color=COLD, lw=0, zorder=0))
        y = np.r_[np.linspace(0, 0.98, 200), 1 - np.geomspace(0.02, 1e-6, 60)]
        a.plot(mf * y, 0.86 * (1 - y) ** 0.25, color=C_T, lw=1.9); a.plot([0, 0.98], [0.33, 0.33], color=C_R, lw=1.9)
        a.plot([mf, mf], [0, 1.0], color="0.3", lw=0.9, ls=(0, (4, 3)))
        a.text(-0.02, 0.88, "$T_s(t)$", color=C_T, ha="right", va="center", fontsize=10); a.text(0.30, 0.86, "$T$", color=C_T, fontsize=11, ha="center")
        a.text(0.80, 0.37, r"$\rho=\rho_0$", color=C_R, fontsize=10.5, ha="center"); a.text(mf, -0.045, "$m_f(t)$", ha="center", va="top", fontsize=10)
        a.text(mf / 2, 0.06, "heated", ha="center", fontsize=9, style="italic"); a.text(mf + 0.18, 0.06, "cold", ha="center", fontsize=9, style="italic")
        # (b) subsonic: ablation and a shock
        _axes(b, "Subsonic"); mf, ms = 0.42, 0.78
        for x0, x1, col in ((0, mf, HOT), (mf, ms, SHK), (ms, 0.98, COLD)): b.add_patch(Rectangle((x0, 0), x1 - x0, 1.0, color=col, lw=0, zorder=0))
        # T and rho are continuous at the heat front: T falls to the temperature of the shocked matter, rho rises to its density
        x = mg = np.linspace(0, ms, 1600); yb = np.clip(x / mf, 0, 1); z = np.clip((x - mf) / (ms - mf), 0, 1)
        g = np.exp(-0.5 * (np.linspace(-4, 4, 81))**2); g /= g.sum(); smooth = lambda f: np.convolve(np.pad(f, 40, mode="edge"), g, "same")[40:-40]
        Tb = np.where(x < mf, 0.115 + 0.745 * (1 - yb)**0.30, 0.115 - 0.045 * z)
        rb = np.where(x < mf, 0.02 + 0.10 * yb + 0.055 * (np.maximum(1 - yb, 1e-9)**-0.32 - 1), 0.72 + 0.20 * z**1.2); rb = np.minimum(rb, np.where(x < mf, 0.72, 1.0))
        near = np.abs(x - mf) < 0.06; Tb[near], rb[near] = smooth(Tb)[near], smooth(rb)[near]
        b.plot(np.r_[x, ms, 0.98], np.r_[Tb, 0.012, 0.012], color=C_T, lw=1.9, zorder=3)
        b.plot(np.r_[x, ms, 0.98], np.r_[rb, 0.33, 0.33], color=C_R, lw=1.9); z = np.linspace(0, 1, 60)
        pf, psk = 0.44, 0.60
        p_abl = lambda y: pf * (0.62 * y**0.95 + 0.38 * (1 - (1 - y) ** 0.46))
        b.plot(np.r_[mf * y, mf + (ms - mf) * z, ms, 0.98], np.r_[p_abl(y), pf + (psk - pf) * z**1.05, 0.0, 0.0], color=C_P, lw=1.9, zorder=2)
        for x, l in ((mf, "$m_f(t)$"), (ms, "$m_s(t)$")):
            b.plot([x, x], [0, 1.0], color="0.3", lw=0.9, ls=(0, (4, 3)), zorder=1); b.text(x, -0.045, l, ha="center", va="top", fontsize=10)
        b.plot(mf, pf, "o", ms=4, color=C_P, zorder=4); b.annotate("$p_f$", (mf, pf), xytext=(mf + 0.05, pf - 0.12), color=C_P, fontsize=10.5, arrowprops=dict(arrowstyle="-", color=C_P, lw=0.7))
        b.text(-0.02, 0.88, "$T_s(t)$", color=C_T, ha="right", va="center", fontsize=10); b.text(0.21, 0.85, "$T$", color=C_T, fontsize=11, ha="center")
        b.text(0.60, 0.865, r"$\rho$", color=C_R, fontsize=12, ha="center"); b.text(0.88, 0.37, r"$\rho_0$", color=C_R, fontsize=10.5, ha="center")
        b.text(0.66, 0.57, "$p$", color=C_P, fontsize=11, ha="center")
        for x, l in ((mf / 2, "ablated"), ((mf + ms) / 2, "shocked"), ((ms + 0.98) / 2, "cold")): b.text(x, 1.015, l, ha="center", va="bottom", fontsize=9, style="italic")
        _regimes_eulerian(c, d, mg, Tb, rb, p_abl, mf, ms, pf, psk)
        for ax, l in ((a, "(a)"), (b, "(b)"), (c, "(c)"), (d, "(d)")): ax.text(-0.235, 1.13, l, fontsize=ps.LETTER_SIZE, va="bottom")
        fig.savefig(os.path.join(OUT, "schematic_regimes.pdf")); _png(fig, "schematic_regimes"); plt.close(fig)


def _regimes_eulerian(c, d, m, Tb, rb, p_abl, mf, ms, pf, psk):
    """The profiles of (a) and (b) versus the position.  In (c) the matter is at rest, so x = m/rho_0.  In (d) the element
    y = m/m_f of the blow-off is at x_f - L ln(1/y), as in an isothermal rarefaction, and every field keeps its value.  The
    widths exaggerate the contrast with (b): a long dilute blow-off, and a thin compressed layer behind the shock."""
    xf = 0.62
    _axes(c, "", "x")
    c.add_patch(Rectangle((0, 0), xf, 1.0, color=HOT, lw=0, zorder=0)); c.add_patch(Rectangle((xf, 0), 0.36, 1.0, color=COLD, lw=0, zorder=0))
    y = np.r_[np.linspace(0, 0.98, 200), 1 - np.geomspace(0.02, 1e-6, 60)]
    c.plot(xf * y, 0.86 * (1 - y) ** 0.25, color=C_T, lw=1.9); c.plot([0, 0.98], [0.33, 0.33], color=C_R, lw=1.9)
    c.plot([xf, xf], [0, 1.0], color="0.3", lw=0.9, ls=(0, (4, 3)))
    c.text(-0.02, 0.88, "$T_s(t)$", color=C_T, ha="right", va="center", fontsize=10); c.text(0.30, 0.86, "$T$", color=C_T, fontsize=11, ha="center")
    c.text(0.80, 0.37, r"$\rho=\rho_0$", color=C_R, fontsize=10.5, ha="center"); c.text(xf, -0.045, "$x_f(t)$", ha="center", va="top", fontsize=10)
    c.text(0, -0.045, "$0$", ha="center", va="top", fontsize=10)
    c.text(xf / 2, 0.06, "heated", ha="center", fontsize=9, style="italic"); c.text(xf + 0.18, 0.06, "cold", ha="center", fontsize=9, style="italic")
    # a thin brace over the whole panel: nothing moves
    yb = 1.045
    for x0, x1 in ((0.035, 0.225), (0.785, 0.98)): c.plot([x0, x1], [yb, yb], color="0.35", lw=0.8)
    for x0 in (0.035, 0.98): c.plot([x0, x0], [yb - 0.02, yb + 0.02], color="0.35", lw=0.8)
    c.text(0.505, yb, "no material motion", ha="center", va="center", fontsize=9.5, style="italic")

    x0, xf, xs, L = 0.575, 0.69, 0.82, 0.105                         # initial surface, heat front, shock, length of the blow-off
    _axes(d, "", "x", x_axis=x0)
    grad = LinearSegmentedColormap.from_list("b", ["#ffffff", HOT, HOT])
    d.imshow(np.linspace(0, 1, 300)[None, :], extent=(0, xf, 0, 1.0), cmap=grad, aspect="auto", zorder=0); d.set_xlim(-0.24, 1.08); d.set_ylim(-0.2, 1.16)
    for u, v, col in ((xf, xs, SHK), (xs, 0.98, COLD)): d.add_patch(Rectangle((u, 0), v - u, 1.0, color=col, lw=0, zorder=0))
    q = np.linspace(0, xs, 2400); yy = np.where(q < xf, np.exp(-(xf - q) / L), 1.0)
    at = np.where(q < xf, yy * mf, mf + (ms - mf) * (q - xf) / (xs - xf))        # the mass coordinate of the element at x = q
    T, r = np.interp(at, m, Tb), np.interp(at, m, rb) - 0.008 * (1 - yy)
    d.plot(np.r_[q, xs, 0.98], np.r_[T, 0.012, 0.012], color=C_T, lw=1.9, zorder=3); d.plot(np.r_[q, xs, 0.98], np.r_[r, 0.33, 0.33], color=C_R, lw=1.9, zorder=3)
    z = np.linspace(0, 1, 60); w = q < xf
    d.plot(np.r_[q[w], xf, xf + (xs - xf) * z, xs, 0.98], np.r_[np.maximum(p_abl(yy[w]), 0.0), pf, pf + (psk - pf) * z**1.05, 0.0, 0.0], color=C_P, lw=1.9, zorder=2)
    for v, l, dv in ((xf, "$x_f(t)$", -0.010), (xs, "$x_s(t)$", 0.020)):
        d.plot([v, v], [0, 1.0], color="0.3", lw=0.9, ls=(0, (4, 3)), zorder=1); d.text(v + dv, -0.045, l, ha="center", va="top", fontsize=10)
    d.text(x0, -0.045, "$0$", ha="center", va="top", fontsize=10)
    d.plot(xf, pf, "o", ms=4, color=C_P, zorder=4); d.annotate("$p_f$", (xf, pf), xytext=(xf - 0.098, pf + 0.03), color=C_P, fontsize=10.5, arrowprops=dict(arrowstyle="-", color=C_P, lw=0.7))
    d.text(-0.02, 0.88, "$T_s(t)$", color=C_T, ha="right", va="center", fontsize=10); d.text(0.30, 0.885, "$T$", color=C_T, fontsize=11, ha="center")
    d.text((xf + xs) / 2 - 0.012, 0.86, r"$\rho$", color=C_R, fontsize=12, ha="center"); d.text(0.90, 0.37, r"$\rho_0$", color=C_R, fontsize=10.5, ha="center")
    d.text((xf + xs) / 2 + 0.005, 0.565, "$p$", color=C_P, fontsize=11, ha="center")
    for v, l in ((0.30, "ablated"), (0.705, "shocked"), (0.94, "cold")): d.text(v, 1.015, l, ha="center", va="bottom", fontsize=9, style="italic")
    _arrow(d, (0.18, 1.045), (0.0, 1.045), lw=1.0, ms=7, color="0.25"); _arrow(d, (0.812, 1.045), (0.865, 1.045), lw=1.0, ms=7, color="0.25")


def xt():
    """The regions in the x-t plane.  The paths follow from the conservation of mass with a compressed layer between the two
    fronts, and from the blow-off profile of Test 1; the scales are chosen for clarity."""
    a_s, a_f, mf1, C, Lb = 0.776, 33 / 64, 0.26, 1.75, 0.62              # x_s = m_s = t^a_s, m_f = mf1 t^a_f, compression, blow-off
    ys = np.r_[np.geomspace(1e-4, 0.5, 1500), 1 - np.geomspace(0.5, 1e-7, 1500)[1:]]; v = ys**-1.038 * (1 - ys) ** 0.4638
    g = np.r_[np.cumsum((0.5 * (v[1:] + v[:-1]) * np.diff(ys))[::-1])[::-1], 0.0]       # distance behind the front, in units of Lb t
    XS, MF = (lambda t: t**a_s), (lambda t: mf1 * t**a_f); XF = lambda t: XS(t) - (XS(t) - MF(t)) / C
    def path(m, t):
        """x(t) of the element that starts at x = m (rho_0 = 1)."""
        y = m / MF(t)
        return np.where(m > XS(t), m, np.where(y > 1, XF(t) + (m - MF(t)) / C, XF(t) - Lb * t ** (199 / 192) * np.interp(np.minimum(y, 1), ys, g)))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(3.4, 3.15)); t = np.linspace(1e-9, 1, 4000) ** 1.6; x_lo, x_hi, top = -0.76, 1.22, 1.0
        ax.set_xlim(x_lo - 0.02, x_hi + 0.10); ax.set_ylim(-0.115, 1.17); ax.axis("off")
        ts = np.maximum(t, (mf1 * 1.0) ** (1 / (a_s - a_f)))                      # before this time m_f > m_s: drawn as one point
        xf, xs = XF(ts), XS(ts); xf[t < ts], xs[t < ts] = np.nan, np.nan; ok = np.isfinite(xf); xf, xs, tt = np.r_[0, xf[ok]], np.r_[0, xs[ok]], np.r_[0, t[ok]]
        n = 300; grad = LinearSegmentedColormap.from_list("b", ["#ffffff", HOT, "#f7cdb6"])
        im = ax.imshow(np.linspace(0, 1, n)[None, :], extent=(x_lo, 1.0, 0, top), cmap=grad, aspect="auto", zorder=0)
        ax.set_xlim(x_lo - 0.02, x_hi + 0.10); ax.set_ylim(-0.115, 1.17)
        from matplotlib.patches import Polygon
        hot = Polygon(np.r_[np.c_[xf, tt], [[x_lo, top], [x_lo, 0]]], closed=True, transform=ax.transData, fc="none", ec="none"); ax.add_patch(hot); im.set_clip_path(hot)
        ax.fill(np.r_[xf, xs[::-1]], np.r_[tt, tt[::-1]], color=SHK, lw=0, zorder=0.5); ax.fill(np.r_[xs, x_hi, x_hi], np.r_[tt, top, 0], color=COLD, lw=0, zorder=0.4)
        for m in (0.007, 0.018, 0.038, 0.070, 0.165, 0.225, 0.34, 0.47, 0.61, 0.76, 0.92, 1.08):
            X = path(m, np.maximum(t, 1e-7)); w = X >= x_lo; ax.plot(X[w], t[w], color="0.5", lw=0.7, zorder=1.5)
        m = 0.116; X = path(m, np.maximum(t, 1e-7)); w = X >= x_lo; ax.plot(X[w], t[w], color="black", lw=1.5, zorder=3.5)      # one element
        t1, t2 = m ** (1 / a_s), (m / mf1) ** (1 / a_f)
        ax.plot([XS(t1), XF(t2)], [t1, t2], "o", ms=3.6, mfc="white", mec="black", mew=1.0, zorder=5)
        ax.plot(xf, tt, color=C_T, lw=2.0, zorder=3); ax.plot(xs, tt, color=C_R, lw=2.0, zorder=3)
        _arrow(ax, (x_lo, 0), (x_hi + 0.09, 0), lw=1.0); _arrow(ax, (0, 0), (0, 1.10), lw=1.0, zorder=2)
        ax.text(x_hi + 0.06, -0.04, "$x$", ha="center", va="top", fontsize=11); ax.text(-0.045, 1.085, "$t$", ha="right", va="center", fontsize=11); ax.text(0, -0.035, "$0$", ha="center", va="top", fontsize=10)
        ax.text(xf[-1], top + 0.025, "$x_f(t)$", color=C_T, ha="center", va="bottom", fontsize=10); ax.text(xs[-1] + 0.03, top + 0.025, "$x_s(t)$", color=C_R, ha="center", va="bottom", fontsize=10)
        for y in (0.30, 0.235, 0.17): _wave(ax, x_lo + 0.02, x_lo + 0.33, y, amp=0.010, n=3)
        ax.text(x_lo + 0.17, 0.335, r"$T_{\mathrm{bath}}(t)$", color=C_T, ha="center", va="bottom", fontsize=9.5)
        ax.text(-0.235, 0.095, "ablated", ha="center", va="center", fontsize=9, style="italic"); ax.text(1.0, 0.235, "cold", ha="center", va="center", fontsize=9, style="italic", bbox=dict(facecolor=COLD, edgecolor="none", pad=1.0))
        i = int(np.argmin(np.abs(tt - 0.80))); xy = ax.transData.transform(np.c_[[xf[i - 200] + xs[i - 200], xf[i + 200] + xs[i + 200]], [2 * tt[i - 200], 2 * tt[i + 200]]] / 2); dx, dy = xy[1] - xy[0]
        ax.text(0.5 * (xf[i] + xs[i]), tt[i], "shocked", ha="center", va="center", fontsize=9, style="italic", rotation=np.degrees(np.arctan2(dy, dx)), rotation_mode="anchor", zorder=4, bbox=dict(facecolor=SHK, edgecolor="none", pad=0.4))
        fig.savefig(os.path.join(OUT, "schematic_xt.pdf")); _png(fig, "schematic_xt"); plt.close(fig)


def setup():
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7.0, 2.75)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.93); ax.axis("off"); ax.set_aspect("equal")
        y0, y1 = 0.72, 3.05; x0, xf, xsh, xe = 4.15, 5.45, 7.15, 9.75
        n = 400; col = LinearSegmentedColormap.from_list("h", ["#ffffff", "#fbd9c6", "#f0a07c"])
        ax.imshow((np.linspace(0, 1, n) ** 1.7)[None, :], extent=(1.75, xf, y0, y1), cmap=col, aspect="auto", zorder=0)
        sh = LinearSegmentedColormap.from_list("s", ["#8fb3d9", "#6f9bcb"]); ax.imshow(np.linspace(0, 1, n)[None, :], extent=(xf, xsh, y0, y1), cmap=sh, aspect="auto", zorder=0)
        ax.add_patch(Rectangle((xsh, y0), xe - xsh, y1 - y0, facecolor="#dcdcdc", hatch="////", edgecolor="#c4c4c4", lw=0, zorder=0))
        ax.set_xlim(0, 10); ax.set_ylim(0, 3.93)
        for x, c, l in ((xf, C_T, "$x_f(t)$"), (xsh, C_R, "$x_s(t)$")):
            ax.plot([x, x], [y0, y1], color=c, lw=2.0); ax.text(x, y0 - 0.33, l, ha="center", va="center", fontsize=10.5, color=c)
        ax.plot([x0, x0], [y0, y1], color="0.25", lw=0.9, ls=(0, (4, 3))); ax.text(x0, y0 - 0.33, "$0$", ha="center", va="center", fontsize=10.5)
        _arrow(ax, (1.45, y0 - 0.1), (9.98, y0 - 0.1), lw=1.0); ax.text(9.9, y0 - 0.33, "$x$", ha="center", va="center", fontsize=11)
        for yy in (2.62, 2.27, 1.92): _wave(ax, 0.12, 1.62, yy, amp=0.055, n=4)
        ax.text(0.86, 3.10, "Radiation bath", ha="center", va="center", fontsize=9.5); ax.text(0.86, 1.52, r"$T_{\mathrm{bath}}(t)$", ha="center", va="center", fontsize=11, color=C_T)
        mid = (y0 + y1) / 2
        ax.text((1.75 + xf) / 2 + 0.1, y1 + 0.22, "Ablated region", ha="center", va="center", fontsize=9.5); ax.text((xf + xsh) / 2, y1 + 0.22, "Shocked region", ha="center", va="center", fontsize=9.5)
        ax.text((xsh + xe) / 2, y1 + 0.22, "Unperturbed material", ha="center", va="center", fontsize=9.5)
        ax.text(2.42, 2.72, "$T(0,t)=T_0t^{\\tau}$", fontsize=9.5, ha="center", va="center"); ax.text(2.42, 2.36, "$p(0,t)=0$", fontsize=9.5, ha="center", va="center")
        for yy in (1.45, 1.10): _arrow(ax, (4.95, yy), (3.3, yy), color="#a43d10", lw=1.5, ms=10)
        ax.text(2.55, 1.28, "blow-off", fontsize=9.5, ha="center", va="center", style="italic")
        # the radiative flux enters at the surface m = 0 and vanishes at the heat front
        for xa, xb, w, h in ((1.80, 2.95, 2.0, 11), (3.12, 3.88, 1.5, 9), (4.05, 4.50, 1.0, 7)): _arrow(ax, (xa, 1.93), (xb, 1.93), color=C_T, lw=w, ms=h)
        ax.text(3.50, 2.19, "$s(m,t)$", fontsize=9.5, ha="center", va="center", color=C_T); ax.text(4.98, 1.93, "$s=0$", fontsize=9.5, ha="center", va="center", color=C_T)
        ax.text(2.08, 0.90, "$m=0$", fontsize=9.5, ha="center", va="center")
        for yy in (2.55, 1.95, 1.35): _arrow(ax, (xf + 0.04, yy), (xf + 0.55, yy), color="black", lw=1.6, ms=10)
        ax.text(xf + 1.12, 1.95, "$p_f(t)$", fontsize=10.5, ha="center", va="center"); ax.text(xf + 1.12, 1.36, "“piston”", fontsize=9, ha="center", va="center", style="italic")
        _arrow(ax, (xsh + 0.04, mid), (xsh + 0.62, mid), color=C_R, lw=1.6, ms=10); ax.text(xsh + 0.36, mid - 0.3, r"$\dot x_s$", fontsize=10, ha="center", va="center", color=C_R)
        box = dict(facecolor="white", edgecolor="none", pad=1.6, alpha=0.92)
        ax.text(8.68, 2.45, r"$\rho(x)=\rho_0x^{-\omega}$", fontsize=10, ha="center", va="center", bbox=box); ax.text(8.68, 1.32, "$u=p=0$", fontsize=10, ha="center", va="center", bbox=box)
        fig.savefig(os.path.join(OUT, "schematic_setup.pdf")); _png(fig, "schematic_setup"); plt.close(fig)


def patching():
    from test_misalignment import final_tests_figures as G, final_figures as FF, paper_profiles as PP
    t = 2e-9; s = G.analytic_solver("test1"); FF.case_of("test1"); sol, mf, ms, xf, xs = PP.analytic("test1", t, 0.03)
    vf = PP.front_velocity(s, t) * 1e-5; sh = s.shock_solver; m, k = sol["m"] * 1e3, sol["m"] < mf
    ys = np.geomspace(2e-3, mf / ms, 200); V, U, P = sh.get_self_similar_profiles(xsi_vec=ys * sh.xsi_s)
    om, ts, v0, p0 = sh.omega, sh.tau, sh.v0, sh.p0
    vs = (v0 * v0 * (p0 * t ** (ts + 2)) ** om) ** (1 / (2 - om)); us = (v0 * p0 * t ** (om + ts)) ** (1 / (2 - om)) * 1e-5; p_ = p0 * t**ts * 1e-12
    ext = dict(rho=1 / (vs * V), u=us * U, p=p_ * P); q = dict(rho=sol["rho"], u=sol["u"] * 1e-5, p=sol["p"] * 1e-12)
    with plt.rc_context(ps.RC):
        fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.36)); lo, hi = 0.05, 30
        for i, (ax, key, lab) in enumerate(zip(axs, ("rho", "p", "u"), (ps.lab(r"\rho", "g/cm^3"), ps.lab("p", "Mbar"), ps.lab("u", "km/s")))):
            for x0, x1, c in ((lo, mf * 1e3, HOT), (mf * 1e3, ms * 1e3, SHK), (ms * 1e3, hi, COLD)): ax.axvspan(x0, x1, color=c, lw=0, zorder=0)
            ax.plot(ys * ms * 1e3, ext[key], color=C_R, ls=(0, (4, 2)), lw=1.4, zorder=3)
            if key == "u": ax.plot(m[k], q["u"][k] - vf, color=C_T, ls=(0, (4, 2)), lw=1.2, zorder=3)
            ax.plot(m[k], q[key][k], color=C_T, lw=1.9, zorder=4); w = (~k) & (sol["m"] < ms); ax.plot(m[w], q[key][w], color=C_R, lw=1.9, zorder=4)
            a = sol["m"] >= ms; ax.plot(np.r_[ms * 1e3, m[a]], np.r_[q[key][w][-1], q[key][a]], color="0.25", lw=1.5, zorder=4)
            ax.axvline(mf * 1e3, color="0.25", lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
            ax.set_xlabel(ps.lab("m", "mg/cm^2")); ax.set_ylabel(lab, labelpad=2); ax.grid(False)
            ax.text(0.0, 1.03, f"({'abc'[i]})", transform=ax.transAxes, fontsize=ps.LETTER_SIZE, va="bottom")
        axs[0].set_yscale("log"); axs[0].set_ylim(3e-3, 3e3); axs[1].set_ylim(0, 3.3)
        axs[0].text(0.27, 1.15e3, "ablated", ha="center", va="center", fontsize=8.5, style="italic"); axs[0].text(5.6, 1.15e3, "shocked", ha="center", va="center", fontsize=8.5, style="italic")
        pf = p_
        axs[1].plot(mf * 1e3, pf, "o", ms=4, color="black", zorder=6)
        axs[1].annotate(r"$p_{\mathrm{shock}}(0,t)=p_f$", (mf * 1e3, pf), xytext=(0.065, 2.62), fontsize=9, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=8, shrinkB=3))
        axs[2].set_xscale("linear"); axs[2].set_ylim(-14, 8); axs[2].set_xlim(0.9, 2.1); axs[2].set_xticks([1.0, 1.4, 1.8]); axs[2].set_xticklabels(["1.0", "1.4", "1.8"]); axs[2].axhline(0, color="0.5", lw=0.6)
        z = 1.2; uz = float(np.interp(z, m, q["u"]))
        axs[2].annotate("", (z, uz), xytext=(z, uz - vf), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black", mutation_scale=7, shrinkA=0, shrinkB=0), zorder=8)
        axs[2].annotate(r"$\dot x_f$", (z, uz - 0.5 * vf), xytext=(1.62, uz - 0.5 * vf), fontsize=10, va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))
        fig.savefig(os.path.join(OUT, "schematic_patching.pdf")); _png(fig, "schematic_patching"); plt.close(fig)
        print("patching: u at m_f-", q["u"][k][-1], "u at m_f+", q["u"][~k][0], "p-", pf, "p+", q["p"][~k][0], "xf_dot", vf)


def _png(fig, name):
    if os.environ.get("PNG"): fig.savefig(os.path.join(OUT, name + ".png"), dpi=130)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (sys.argv[1:] or ["regimes", "setup", "xt", "patching"]): globals()[f]()
