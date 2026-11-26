"""
Design of the convergence-study figures (plots/convergence.py).
"""
from dataclasses import dataclass


COLORS = {
    "CO2": "#FE7F2D",
    "N2": "#3A7D44",
    "neutral": "#A2B9A7",
    "background": "#F5FBE6",
    "ink": "#233D4D",
    "adopted_band": "#DDE9BC",
}

PROJECT_SERIES = ["#215E61", "#FE7F2D", "#233D4D", "#F7AD45", "#657C6A", "#A2B9A7", "#F5FBE6"]

TEMPERATURES = {
    "solid": "#A3A3A3",
    "gas": "#233D4D",
    "metal": "#F7AD45",
    "fluid": "#8B3A0A",
}

TEMPERATURES_EXCHANGE = {
    "metal_hot": "#F7AD45",
    "fluid_hot": "#8B3A0A",
    "metal_cold": "#8FA694",
    "fluid_cold": "#2A6F97",
}

CMAP_CO2 = ["#FFF6EC", "#F7AD45", "#FE7F2D", "#8B3A0A"]
CMAP_N2 = ["#EAF3EB", "#A2B9A7", "#3A7D44", "#1F4A26"]
CMAP_DIVERGING = ["#8B3A0A", "#FE7F2D", "#F7AD45", "#F5FBE6", "#A2B9A7", "#3A7D44", "#1F4A26"]


CONDITION_MARKS = [("^", "-"), ("s", (0, (4, 2))), ("o", (0, (1, 1.5))), ("D", (0, (6, 2, 1, 2)))]

MARKER_SIZE = 7.5
ADOPTED_MARKER_SIZE = 9.5
MARKER_EDGE_WIDTH = 1.5
LINE_WIDTH = 1.6
CRITERION_LINE = dict(ls=":", lw=1.3, alpha=0.75)


def condition_style(index, color):
    """
    Marks of the condition number `index`, as keywords of `Axes.plot`.

    Args:
        index (int): 0 for the first condition, 1 for the second, and so on.
        color (str): Color of the series.

    Returns:
        dict: `marker`, `ls`, `ms`, `mfc`, `mec`, `mew`, `color`, `lw`.
    """
    marker, line_style = CONDITION_MARKS[index % len(CONDITION_MARKS)]
    return dict(marker=marker, ls=line_style, ms=MARKER_SIZE, mfc="white", mec=color,
                mew=MARKER_EDGE_WIDTH, color=color, lw=LINE_WIDTH)


def adopted_style(index, color):
    """Marks of the adopted point of the condition `index`: filled and larger, no line."""
    marker, _ = CONDITION_MARKS[index % len(CONDITION_MARKS)]
    return dict(marker=marker, ls="none", ms=ADOPTED_MARKER_SIZE, mfc=color, mec=color,
                mew=MARKER_EDGE_WIDTH, zorder=4)


@dataclass(frozen=True)
class Target:
    """
    Destination of a figure.

    Attributes:
        name (str): "clearml" or "article".
        font_size (float): Base font size [pt].
        width_in (float): Full width of a figure [in].
        single_column_in (float): Width of a single-column figure [in] (article), else `width_in`.
        file_format (str): "png" or "pdf".
        dpi (int): Resolution of raster output.
    """
    name: str
    font_size: float
    width_in: float
    single_column_in: float
    file_format: str
    dpi: int


MM = 1 / 25.4
TARGETS = {
    "clearml": Target("clearml", 11.0, 9.5, 9.5, "png", 130),
    "article": Target("article", 8.0, 190 * MM, 90 * MM, "pdf", 600),
}


def number_formatter(target):
    """
    Tick label formatter (`{x:g}`).

    Args:
        target (Target): Target of the figure.

    Returns:
        FuncFormatter: The formatter.
    """
    from matplotlib.ticker import FuncFormatter

    def label(x, pos=None):
        return f"{x:g}"

    return FuncFormatter(label)


def number_text(x, target, digits=3):
    """
    Number formatted for a text in the figure.

    Args:
        x (float): Number.
        target (Target): Target of the figure.
        digits (int): Significant digits.

    Returns:
        str: The text.
    """
    return f"{x:.{digits}g}"


def apply_design(target_name="clearml"):
    """
    Sets the matplotlib parameters of the design for a target.

    Args:
        target_name (str): "clearml" or "article".

    Returns:
        Target: The target.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = TARGETS[target_name]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": target.font_size,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.edgecolor": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"],
        "axes.linewidth": 1.0,
        "axes.facecolor": "white",
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "text.color": COLORS["ink"],
        "legend.frameon": False,
        "figure.facecolor": "white",
        "figure.dpi": 130,
        "savefig.dpi": target.dpi,
        "savefig.facecolor": "white",
    })
    return target

