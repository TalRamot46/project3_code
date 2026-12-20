"""Figure style of the published Physics of Fluids papers of the Krief group (Krief 2021, 2023; Krief & McClarren 2024;
Derei et al. 2024): sans-serif tick labels, axis labels as Computer Modern math with roman units ("$T$ [keV]"),
inward ticks on all four sides, dotted grid, framed square legend, a roman "Test N" title, thick lines.

    import paper_style as ps
    with plt.rc_context(ps.RC): ...
    ax.set_xlabel(ps.lab("x", "cm"))
"""
RC = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "cm",
    "font.size": 11, "axes.labelsize": 15, "axes.titlesize": 16, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "legend.fontsize": 10, "axes.linewidth": 1.0, "lines.linewidth": 2.0, "axes.formatter.use_mathtext": False,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.minor.visible": True, "ytick.minor.visible": True,
    "axes.grid": True, "axes.grid.which": "major", "grid.linestyle": ":", "grid.color": "0.35", "grid.linewidth": 0.8,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
    "legend.borderpad": 0.45, "legend.handlelength": 2.6, "patch.linewidth": 0.8,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 300, "pdf.fonttype": 42,
}


def lab(sym, unit=None):
    """Axis label in the PoF style: italic symbol, roman unit in brackets, all in CM math."""
    u = unit.replace(" ", r"\,") if unit else None
    return rf"${sym}\ [\mathrm{{{u}}}]$" if u else rf"${sym}$"


def title(text):
    """A roman 'Test 1' title, as in the published figures."""
    return r"$\mathrm{" + text.replace(" ", r"\ ") + "}$"
