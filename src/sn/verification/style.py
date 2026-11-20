"""Shared figure style for the S_N verification figures (matches imc_vs_diffusion's paper figures)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#1f1f1d", "#6b6a64", "#e4e3dd"
IMC_COLOR = "#eb6834"                 # IMC (as imc_vs_diffusion)
SN_COLOR = "#7b3fa0"                  # S_N: purple, always dashed (identity not by color alone)
DIFF_COLOR = "#2c6fbb"                # diffusion
SIM_COLORS = ("#9cc3e6", "#4f8fcf", "#1d4f91")          # diffusion at 1, 1.5, 2 ns (light -> dark)
SN_RAMP = ("#c9a7de", "#9b62c2", "#5b2183")             # S_N at 1, 1.5, 2 ns
REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results" / "sn"

RC = {
    "font.family": "serif", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200, "lines.linewidth": 1.8,
    "axes.facecolor": "white", "figure.facecolor": "white",
}


def restyle():
    """Re-apply the style: importing rad_hydro_sim switches matplotlib to its 'classic' style."""
    plt.style.use("default")
    plt.rcParams.update(RC)


restyle()


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO)}")
