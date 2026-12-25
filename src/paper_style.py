"""Figure style of the paper: Times throughout (STIX, the typeface of the manuscript), inward ticks on all four sides,
dotted grid, framed square legend, a small "Test N" title.  Sizes are the printed sizes, because the figures are drawn
at the journal's text width (7 in) or column width (3.4 in).

    import paper_style as ps
    with plt.rc_context(ps.RC): ...
    ax.set_xlabel(ps.lab("x", "cm"))
"""
RC = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 10.5, "axes.titlesize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "axes.linewidth": 0.8, "lines.linewidth": 1.6, "axes.formatter.use_mathtext": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 4.5, "ytick.major.size": 4.5, "xtick.minor.size": 2.3, "ytick.minor.size": 2.3,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "axes.grid": True, "axes.grid.which": "major", "grid.linestyle": ":", "grid.color": "0.6", "grid.linewidth": 0.5,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
    "legend.borderpad": 0.4, "legend.handlelength": 2.4, "legend.labelspacing": 0.3, "patch.linewidth": 0.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 300, "pdf.fonttype": 42,
}
TITLE_SIZE = 10
LETTER_SIZE = 9.5


def lab(sym, unit=None):
    """Axis label: italic symbol, roman unit in brackets."""
    u = unit.replace(" ", r"\,") if unit else None
    return rf"${sym}\ [\mathrm{{{u}}}]$" if u else rf"${sym}$"


def title(text):
    """The text of a "Test 1" title, in the roman of the figure (use with fontsize=TITLE_SIZE)."""
    return text
