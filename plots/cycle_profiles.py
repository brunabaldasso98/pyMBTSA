"""
Final axial profiles of the coupled cycle on one vertical axis.
"""
import os

import numpy as np
import pandas as pd

from pyMBTSA.plots.common import (AMBER, BLUE, BRICK, FONT, GAS_T, GREEN, NAVY, ORANGE, SOLID_T,
                                  pyplot)


K = 273.15
CM = 1 / 2.54

COLORS = {"N2": GREEN, "CO2": ORANGE, "H2O": BLUE, "gas": GAS_T, "solid": SOLID_T}
SPECIES_TEX = {"N2": "N$_2$", "CO2": "CO$_2$", "H2O": "H$_2$O"}
FLUID_COLORS = {"preheating": AMBER, "precooling": AMBER, "desorption": BRICK, "cooling": BLUE}
HEADER_COLORS = {"adsorption": "white", "preheating": "#F85E00", "desorption": "#960018",
                 "precooling": "#6F6538", "cooling": "#1164B4"}
HEADER_FONTSIZE = "small"
HEADER_FONTWEIGHT = "normal"
HEADER_TEXT_COLORS = {"adsorption": "#31333A", "preheating": "white", "desorption": "white",
                      "precooling": "white", "cooling": "white"}
YLABEL_X = -0.27
EMPTY_NOTE = ""
LEFT = 0.085
LABELS = {"rows": ("Gas mole fraction [–]", "Loading [mol/kg]", "Temperature [°C]"),
          "x": "Position along the vertical axis [m]",
          "zones": {"adsorption": "Adsorption", "preheating": "Preheating",
                    "desorption": "Desorption", "precooling": "Precooling",
                    "cooling": "Cooling"},
          "gas": "Gas", "solid": "Solid", "fluid": "Exchanger fluid",
          "model": "Model", "reference": "Reference"}
COLUMNS = ("z_m", "y_<sp>", "q_<sp>", "T_gas", "T_solid", "T_fluid")
REFERENCE_VARS = ("y_<sp>", "q_<sp>", "T_gas", "T_solid", "T_fluid")
MARKERS_PER_M = 12


def cycle_profiles(result) -> dict:
    """
    Final profiles of every zone of a cycle, in the order of the solid.

    Args:
        result (CycleResult): A result of `Pipeline.run`.

    Returns:
        dict: `{zone: DataFrame}` with `z_m`, `y_<sp>`, `q_<sp>`, `T_gas`, `T_solid` and
            `T_fluid`, temperatures in °C.
    """
    out = {}
    for zone, o in result.zones.items():
        p, b = o["profiles"], o["build"]
        sp = b.spec.species
        cols = dict(z_m=np.asarray(b.params.geometry.z, dtype=float))
        cols.update({f"y_{x}": p.get(f"y_{x}") for x in sp.explicit})
        cols.update({f"q_{x}": p[f"q_{x}"] for x in sp.adsorbing})
        cols.update(T_gas=p["Tg"] - K if "Tg" in p else None, T_solid=p["Ts"] - K,
                    T_fluid=p["Tf"] - K if "Tf" in p else None)
        out[zone] = pd.DataFrame({k: v for k, v in cols.items() if v is not None})
    return out


def save_cycle_profiles(result, folder) -> list:
    """
    Writes the final profiles of every zone as `<folder>/<zone>.csv`.

    The folder is read back by `plot_cycle_profiles`.

    Args:
        result (CycleResult): A result of `Pipeline.run`.
        folder (str): Output folder.

    Returns:
        list: Paths of the written files.
    """
    os.makedirs(folder, exist_ok=True)
    paths = []
    for zone, df in cycle_profiles(result).items():
        paths.append(os.path.join(folder, f"{zone}.csv"))
        df.to_csv(paths[-1], index=False)
    return paths


def read_cycle_profiles(folder, zones) -> dict:
    """
    Profiles saved by `save_cycle_profiles` or `export_results`.

    Args:
        folder (str): Folder of `<zone>.csv`.
        zones (list): Zones to read.

    Returns:
        dict: `{zone: DataFrame}`; a `T_water` column is read as `T_fluid`.
    """
    return {z: pd.read_csv(os.path.join(folder, f"{z}.csv")).rename(columns={"T_water": "T_fluid"})
            for z in zones}


def read_reference(folder, zone, var):
    """
    Reference points of one variable of one zone.

    Args:
        folder (str): Folder of `<zone>_<var>.csv` (first column z [m] local to the zone,
            second column the value).
        zone (str): Zone.
        var (str): Variable, such as `"T_solid"`; `T_fluid` also reads `<zone>_T_water.csv`.

    Returns:
        tuple | None: `(z, value)` arrays, or None when there is no file.
    """
    names = [var] + (["T_water"] if var == "T_fluid" else [])
    for name in names:
        path = os.path.join(folder, f"{zone}_{name}.csv")
        if os.path.exists(path):
            d = pd.read_csv(path)
            return d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
    return None


def _decimal_comma(ax):
    """y tick labels with a decimal comma."""
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))


def _row_limits(profiles, reference_dir, row):
    """Common limits of a row: (0, 1) for y; 0 to the largest value (+5 %) otherwise."""
    if row == 0:
        return 0.0, 1.0
    def in_row(c):
        return c.startswith("q_") if row == 1 else c in ("T_gas", "T_solid", "T_fluid")

    vals = [df[c].to_numpy() for df in profiles.values() for c in df if in_row(c)]
    cols = sorted({c for df in profiles.values() for c in df if in_row(c)})
    if reference_dir:
        vals += [r[1] for z in profiles for c in cols
                 for r in [read_reference(reference_dir, z, c)] if r is not None]
    top = max(float(np.nanmax(v)) for v in vals)
    return (0.0, 1.05 * top) if row == 1 else (min(0.0, min(float(np.nanmin(v)) for v in vals)),
                                               1.05 * top)


def plot_cycle_profiles(source, out_path, zones=None, reference_dir=None, labels=None,
                        ylims=None, size_cm=(16.0, 13.0), arrows=None, decimal_comma=False,
                        dpi=300, balance="N2", rc=None):
    """
    Draws the final profiles of every zone side by side, in the order of the solid.

    The figure has three rows: gas mole fraction, adsorbed loading and temperature. Each zone
    is one column, with the zone name in a colored header.

    Args:
        source (CycleResult | str): A result of `Pipeline.run`, or a folder of `<zone>.csv`.
        out_path (str): Output file. A `.png` is also written as `.pdf`.
        zones (list): Zones in the order of the solid. Needed when `source` is a folder.
        reference_dir (str): Folder of `<zone>_<var>.csv` reference points, drawn as markers.
        labels (dict): Replaces the texts of `LABELS`: rows, x label, zone titles, legend.
        ylims (list): Three `(low, high)` pairs, one per row. Default: from the data.
        size_cm (tuple): Width and height of the figure, in cm.
        arrows (dict): `{zone: (direction, text[, line_style[, "text_first"]])}`, arrows of
            the solid and the gas over the loading panel. `direction` is `+1` for gas going
            up and `-1` for gas going down; `line_style` is that of the gas arrow (default
            `"--"`); `"text_first"` writes the text before the arrow.
        decimal_comma (bool): Writes the axis numbers with a decimal comma.
        dpi (int): Resolution of the `.png`.
        balance (str): Gas species drawn as one minus the others, for a folder `source`; a
            `CycleResult` gives its own.
        rc (dict): matplotlib `rcParams` over the default style.

    Returns:
        str: `out_path`.

    Examples:
        Draw the profiles of a cycle with fixed axis limits:

        >>> from pyMBTSA.plots import plot_cycle_profiles
        >>> plot_cycle_profiles(result, "cycle_profiles.png", ylims=[(0, 1), (0, 0.6), (0, 200)])
    """
    plt = pyplot()
    from matplotlib.lines import Line2D
    lab = {**LABELS, **(labels or {})}
    lab["zones"] = {**LABELS["zones"], **(labels or {}).get("zones", {})}
    if isinstance(source, (str, os.PathLike)):
        if zones is None:
            raise ValueError("plot_cycle_profiles: a profiles folder needs `zones`")
        profiles = read_cycle_profiles(source, zones)
    else:
        balance = next(iter(source.zones.values()))["build"].spec.species.balance
        profiles = cycle_profiles(source)
        profiles = {z: profiles[z] for z in (zones or profiles)}
    gas_sp = [balance] + sorted({c[2:] for df in profiles.values() for c in df
                                 if c.startswith("y_")} - {balance})
    solid_sp = sorted({c[2:] for df in profiles.values() for c in df if c.startswith("q_")},
                      key=lambda x: (x != balance, x))
    order = list(profiles)[::-1]
    heights = [float(profiles[z]["z_m"].iloc[-1]) for z in order]
    starts = np.concatenate([[0.0], np.cumsum(heights)[:-1]])
    lims = ylims or [_row_limits(profiles, reference_dir, r) for r in range(3)]

    fig = plt.figure(figsize=(size_cm[0] * CM, size_cm[1] * CM))
    gs = fig.add_gridspec(4, len(order), width_ratios=heights, height_ratios=[0.3, 1, 1, 1],
                          left=LEFT, right=0.985, top=0.985, bottom=0.135,
                          wspace=0.06, hspace=0.09)

    def line_and_markers(ax, zone, df, col, color, L, ls="-"):
        if col in df:
            ax.plot(df["z_m"], df[col], color=color, lw=1.0, ls=ls)
        ref = read_reference(reference_dir, zone, col) if reference_dir else None
        if ref is not None:
            zm = np.linspace(ref[0].min(), ref[0].max(), max(4, int(round(MARKERS_PER_M * L)) + 1))
            ax.plot(zm, np.interp(zm, *ref), "o", ms=2.6, mfc="none", mec=color, mew=0.6)

    with plt.rc_context({**FONT,
                         "font.size": 7, "axes.linewidth": 0.6, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, **(rc or {})}):
        for j, zone in enumerate(order):
            df, L, z0 = profiles[zone].copy(), heights[j], starts[j]
            ys = [c for c in df if c.startswith("y_") and c != f"y_{balance}"]
            if ys:
                df[f"y_{balance}"] = 1.0 - sum(df[c] for c in ys)
            head = fig.add_subplot(gs[0, j])
            head.set_facecolor(HEADER_COLORS.get(zone, "#E0E0E0"))
            head.set_xticks([]), head.set_yticks([])
            head.text(0.5, 0.5, lab["zones"].get(zone, zone), ha="center", va="center",
                      fontsize=(HEADER_FONTSIZE.get(zone, "small")
                                if isinstance(HEADER_FONTSIZE, dict) else HEADER_FONTSIZE),
                      transform=head.transAxes,
                      color=HEADER_TEXT_COLORS.get(zone), fontweight=HEADER_FONTWEIGHT)
            if HEADER_TEXT_COLORS:
                for sp in head.spines.values():
                    sp.set_visible(HEADER_COLORS.get(zone) in ("white", "#FFFFFF", "w"))
                    sp.set_linewidth(0.6)
            axs = [fig.add_subplot(gs[i + 1, j]) for i in range(3)]
            if EMPTY_NOTE and not any(c.startswith(("y_", "q_")) for c in df):
                notes = (EMPTY_NOTE,) * 2 if isinstance(EMPTY_NOTE, str) else EMPTY_NOTE
                for ax, note in zip(axs[:2], notes):
                    ax.text(0.5, 0.5, note, ha="center", va="center", style="italic",
                            transform=ax.transAxes, fontsize="small", color="0.55")
            for x in gas_sp:
                line_and_markers(axs[0], zone, df, f"y_{x}", COLORS.get(x, NAVY), L)
            for x in solid_sp:
                line_and_markers(axs[1], zone, df, f"q_{x}", COLORS.get(x, NAVY), L)
            line_and_markers(axs[2], zone, df, "T_gas", COLORS["gas"], L)
            line_and_markers(axs[2], zone, df, "T_solid", COLORS["solid"], L)
            line_and_markers(axs[2], zone, df, "T_fluid", FLUID_COLORS.get(zone, BRICK),
                             L, ls="--")
            if arrows and zone in arrows:
                gas_dir, text, *rest = arrows[zone]
                gas_ls = rest[0] if rest else "--"
                text_first = len(rest) > 1 and rest[1] == "text_first"
                lo, hi = lims[1]
                x0, w = 0.08 * L, 0.45 * min(L, 0.6)
                if text_first:
                    x0 = 0.06 * L + 0.78 * min(L, 0.6)
                for y, (a, b), color, ls in ((hi - 0.06 * (hi - lo), (x0 + w, x0), "0.5", "-"),
                                             (hi - 0.17 * (hi - lo),
                                              (x0, x0 + w) if gas_dir > 0 else (x0 + w, x0),
                                              "k", gas_ls)):
                    axs[1].annotate("", xy=(b, y), xytext=(a, y),
                                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7,
                                                    ls=ls, mutation_scale=6))
                if text:
                    axs[1].text(x0 - 0.1 * w if text_first else x0 + 1.1 * w,
                                hi - 0.17 * (hi - lo), text, va="center",
                                ha="right" if text_first else "left", fontsize="medium")
            for i, ax in enumerate(axs):
                ax.set_xlim(0, L)
                ax.set_ylim(*lims[i])
                if decimal_comma:
                    _decimal_comma(ax)
                ax.tick_params(labelleft=(j == 0))
                if j == 0:
                    ax.set_ylabel(lab["rows"][i])
                    ax.yaxis.set_label_coords(YLABEL_X, 0.5)
                if i < 2:
                    ax.set_xticks([])
                else:
                    ticks = [0.0, L] if j == 0 else [L]
                    ax.set_xticks(ticks)
                    txt = [f"{z0 + t:.1f}" for t in ticks]
                    ax.set_xticklabels([s.replace(".", ",") for s in txt] if decimal_comma else txt)

        fig.text(0.535, 0.075, lab["x"], ha="center")
        legend = [Line2D([], [], color=COLORS.get(x, NAVY), lw=1.0,
                         label=SPECIES_TEX.get(x, x)) for x in gas_sp]
        legend += [Line2D([], [], color=COLORS["gas"], lw=1.0, label=lab["gas"]),
                  Line2D([], [], color=COLORS["solid"], lw=1.0, label=lab["solid"])]
        fluids = [z for z in order if "T_fluid" in profiles[z]]
        names = lab.get("fluids", {})
        seen = set()
        for z in fluids:
            name = names.get(z, lab["fluid"])
            if name not in seen:
                seen.add(name)
                legend.append(Line2D([], [], color=FLUID_COLORS.get(z, BRICK), lw=1.0,
                                     ls="--", label=name))
        if lab["model"]:
            legend.append(Line2D([], [], color="k", lw=1.0, label=lab["model"]))
        if reference_dir:
            legend.append(Line2D([], [], ls="none", marker="o", ms=3, mfc="none", mec="k",
                                 mew=0.6, label=lab["reference"]))
        fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize="small",
                   bbox_to_anchor=(0.535, -0.005), handlelength=2.0, columnspacing=1.2)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=dpi)
        if out_path.endswith(".png"):
            fig.savefig(out_path[:-4] + ".pdf")
    plt.close(fig)
    return out_path
