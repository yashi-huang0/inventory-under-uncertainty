"""Shared matplotlib style for the EDA notebooks. Presentation only.

Colours are a fixed, colourblind-checked palette: categorical hues are used in this order
and never cycled, magnitudes use one blue ramp, and signed values use blue against red
around a neutral grey.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW]
MUTED = "#c2c2c2"  # context series and reference lines
INK, INK_SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_red", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#dc3c3d"]
)


def apply() -> None:
    """Set the notebook-wide matplotlib defaults."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.markersize": 5,
            "patch.linewidth": 0,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def save(fig: plt.Figure, figures_dir: Path, name: str) -> None:
    """Write ``fig`` to ``figures_dir / name`` as a PNG."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / name)


def reference_line(ax: plt.Axes, value: float, label: str | None = None, axis: str = "y") -> None:
    """A thin grey line marking a reference value, with an optional text label."""
    line = ax.axhline if axis == "y" else ax.axvline
    line(value, color=INK_SECONDARY, linewidth=1.0, zorder=1.5)
    if label is None:
        return
    if axis == "y":
        ax.annotate(
            label,
            xy=(1.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(-2, 3),
            textcoords="offset points",
            ha="right",
            fontsize=8.5,
            color=INK_SECONDARY,
        )
    else:
        ax.annotate(
            label,
            xy=(value, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -10),
            textcoords="offset points",
            ha="left",
            fontsize=8.5,
            color=INK_SECONDARY,
        )


def heatmap(
    ax: plt.Axes,
    table,
    title: str,
    signed: bool = True,
    low: float = 0.0,
    fmt: str = "{:.2f}",
    fontsize: float = 7.5,
) -> None:
    """Draw a labelled table of values as coloured cells with the number in each cell.

    ``signed`` tables (correlations) run from -1 to 1: blue is positive, red is negative,
    grey is zero. Unsigned tables (shares) run from ``low`` to 1 on the blue ramp.
    """
    cmap, low, high = (DIVERGING.reversed(), -1.0, 1.0) if signed else (SEQUENTIAL, low, 1.0)
    values = table.to_numpy(dtype=float)
    ax.imshow(values, cmap=cmap, vmin=low, vmax=high, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=90)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(visible=False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if value == value:  # skip NaN
                strong = abs(value) > 0.6 if signed else value > low + 0.5 * (1.0 - low)
                colour = "white" if strong else INK
                ax.text(
                    j,
                    i,
                    fmt.format(value),
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    color=colour,
                )
    ax.set_title(title)
