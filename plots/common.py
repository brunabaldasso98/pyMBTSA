"""
Shared pieces of the figures.
"""
import os
import re

import pandas as pd

from pyMBTSA.cycle.results import per_species_columns


ZONE_TITLES = {"adsorption": "Adsorption", "preheating": "Preheating",
               "desorption": "Desorption", "precooling": "Precooling", "cooling": "Cooling"}

TEAL, ORANGE, GREEN, BLUE = "#215E61", "#FE7F2D", "#3A7D44", "#2A6F97"
SAGE, AMBER, BRICK, SAGE_LIGHT, NAVY = "#657C6A", "#F7AD45", "#8B3A0A", "#8FA694", "#2E396C"
GAS_T, SOLID_T = "#233D4D", "#A3A3A3"
TEMPERATURES = {"Tg_": ("Gas", GAS_T), "Ts_": ("Solid", SOLID_T),
                "Tf_": ("Exchanger fluid", BRICK), "Tw_": ("Plate wall", AMBER),
                "Tt_": ("Tube wall", SAGE_LIGHT)}
SPECIES_COLORS = {"CO2": ORANGE, "N2": GREEN, "H2O": BLUE}
SPECIES_LABELS = {"CO2": "CO₂", "N2": "N₂", "H2O": "H₂O"}
GRID = "#e4e3df"
INK = "#233D4D"
DPI = 150
FONT = {"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif"}


def pyplot():
    """matplotlib.pyplot on the non-interactive Agg backend, with the package font."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(FONT)
    return plt


def style(ax, ylabel, xlabel=None):
    """
    Applies the package axes style: labels, light grid, open top and right spines.

    Args:
        ax (matplotlib.axes.Axes): Axes.
        ylabel (str): y label.
        xlabel (str): x label, or None.
    """
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK)


def save(fig, out_path):
    """
    Saves and closes a figure, creating its folder.

    Args:
        fig (matplotlib.figure.Figure): Figure.
        out_path (str): Output file.

    Returns:
        str: `out_path`.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    pyplot().close(fig)
    return out_path


def block(df, prefix):
    """
    Columns `<prefix>0` … `<prefix>N-1` of a zone CSV as an array.

    Args:
        df (pd.DataFrame): Zone CSV.
        prefix (str): Column prefix, such as `"Ts_"`.

    Returns:
        np.ndarray | None: Shape (n_times, N), or None when there is no such column.
    """
    cols = [c for c in df.columns if c.startswith(prefix) and c[len(prefix):].isdigit()]
    cols.sort(key=lambda c: int(c[len(prefix):]))
    return df[cols].to_numpy() if cols else None


def panels(df):
    """
    Panels of the quantities present in a zone CSV: temperatures [°C], loadings, mole fractions.

    Args:
        df (pd.DataFrame): Zone CSV.

    Returns:
        list: `(ylabel, [(label, color, block)])` per panel.
    """
    out = []
    temps = [(name, color, block(df, p) - 273.15)
             for p, (name, color) in TEMPERATURES.items() if block(df, p) is not None]
    if temps:
        out.append(("Temperature [°C]", temps))
    loads = [(label(x), color(x), block(df, f"q_{x}_")) for x in species(df, "q")]
    if loads:
        out.append(("Loading [mol/kg]", loads))
    gas = {x: block(df, f"Cg_{x}_") for x in species(df, "Cg")}
    if len(gas) > 1:
        total = sum(gas.values())
        shown = list(gas.items())[:-1]
        if len(shown) == 1:
            out.append((f"{label(shown[0][0])} mole fraction [–]", [("Gas", color(shown[0][0]), shown[0][1] / total)]))
        else:
            out.append(("Mole fraction [–]", [(label(x), color(x), c / total) for x, c in shown]))
    return out


def species(df, kind):
    """
    Species of the columns `<kind>_<sp>_<i>` of a zone CSV.

    Args:
        df (pd.DataFrame): Zone CSV.
        kind (str): `"q"` or `"Cg"`.

    Returns:
        list: Species, in the order of the columns.
    """
    out = []
    for c in df.columns:
        m = re.fullmatch(rf"{kind}_([A-Za-z0-9]+)_\d+", c)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


def label(x):
    """Display label of a species (CO₂ for CO2)."""
    return SPECIES_LABELS.get(x, x)


def color(x):
    """Color of a species; navy for a species outside the palette."""
    return SPECIES_COLORS.get(x, NAVY)


def read_zone(csv_path):
    """
    Reads a zone CSV of a results folder.

    Args:
        csv_path (str): `simulation_<zone>.csv`.

    Returns:
        tuple: `(df, zone, z)`: the table, the zone name and the mesh z [m] from
            `mesh_<zone>.csv` (None when absent).
    """
    df = per_species_columns(pd.read_csv(csv_path))
    zone = os.path.basename(csv_path)[len("simulation_"):-len(".csv")]
    mesh = os.path.join(os.path.dirname(csv_path), f"mesh_{zone}.csv")
    z = pd.read_csv(mesh)["z_m"].to_numpy() if os.path.exists(mesh) else None
    return df, zone, z
