"""
Mesh figure of the convergence study (`pyMBTSA.convergence_study`).
"""
import os

import numpy as np

from pyMBTSA.plots.design import (COLORS, CRITERION_LINE, PROJECT_SERIES, adopted_style,
                                  apply_design, condition_style, number_formatter, number_text)


DEFAULT_GCI_MAX_PCT = 5.0


def family_label(family, target):
    """
    Legend name of a mesh family, such as "Uniform" or "Tanh bi, β = 2".

    Args:
        family (str): Family key of the report, "uniform" or "tanh <side> beta=<beta>".
        target (Target): Target of the figure.

    Returns:
        str: The name.
    """
    if family == "uniform":
        return "Uniform"
    _, side, beta = family.split(" ")
    beta_value = float(beta.split("=")[1])
    return f"Tanh {side}, β = {number_text(beta_value, target)}"


def family_colors(families):
    """
    One color per mesh family: the uniform mesh in orange (the baseline), the tanh families
    in the other colors of the palette, in order.

    Args:
        families (list): Family keys.

    Returns:
        dict: `{family: color}`.
    """
    others = [c for i, c in enumerate(PROJECT_SERIES) if i != 1]
    colors = {}
    next_color = 0
    for family in families:
        if family == "uniform":
            colors[family] = PROJECT_SERIES[1]
        else:
            colors[family] = others[next_color % len(others)]
            next_color += 1
    return colors


def adopted_family(decision):
    """
    Family key and N of the adopted mesh of a zone.

    Args:
        decision (dict): Decision of the zone, `{"adopt": {"N", "mesh", "beta", "mesh_side"}}`.

    Returns:
        tuple: `(family key, N)`, or `(None, None)` without an adopted mesh.
    """
    if not decision or "adopt" not in decision or "N" not in decision["adopt"]:
        return None, None
    adopt = decision["adopt"]
    if adopt.get("mesh") == "nonuniform":
        family = f"tanh {adopt['mesh_side']} beta={float(adopt['beta']):g}"
    else:
        family = "uniform"
    return family, int(adopt["N"])


def panel_kind(rows):
    """
    How a quantity of interest is judged in its panel.

    Args:
        rows (pd.DataFrame): Rows of one quantity.

    Returns:
        str: "GCI" when some triplet has a finite GCI, else "absolute" (the quantity is near
            zero and judged by its change).
    """
    if "gci_pct" in rows and np.isfinite(rows["gci_pct"].astype(float)).any():
        return "GCI"
    return "absolute"


def log_ticks(values):
    """
    Tick positions of a log axis, from the range of its data.

    The ticks are 1, 2 and 5 of each decade when the data span up to two decades, only the
    decades when they span more (to keep the labels apart), and every integer of the decade
    when they span less than one decade and no 1, 2 or 5 falls inside.

    Args:
        values (Array): Positive values shown on the axis (data and criterion).

    Returns:
        tuple: The `subs` of `LogLocator`.
    """
    low = float(np.min(values))
    high = float(np.max(values))
    decades = np.log10(high / low)
    if decades > 2.0:
        return (1.0,)

    for exponent in range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1):
        for sub in (1.0, 2.0, 5.0):
            if low <= sub * 10.0 ** exponent <= high:
                return (1.0, 2.0, 5.0)
    return tuple(float(sub) for sub in range(1, 10))


def log_formatter(target):
    """
    Tick labels of a log axis: plain numbers down to 0.001, powers of ten below (10⁻⁵, not 1e-05).

    Args:
        target (Target): Target of the figure.

    Returns:
        FuncFormatter: The formatter.
    """
    from matplotlib.ticker import FuncFormatter

    plain = number_formatter(target)

    def label(x, pos=None):
        if x <= 0:
            return ""
        if x >= 1.0e-3:
            return plain(x, pos)
        exponent = np.log10(x)
        if abs(exponent - round(exponent)) < 1.0e-9:
            return f"$10^{{{int(round(exponent))}}}$"
        mantissa = x / 10.0 ** np.floor(exponent)
        return f"${number_text(mantissa, target, 2)}\\times10^{{{int(np.floor(exponent))}}}$"

    return FuncFormatter(label)


def has_points(rows):
    """
    Whether a quantity of interest has a point to draw (a positive GCI or change).

    Args:
        rows (pd.DataFrame): Rows of one quantity.

    Returns:
        bool: True when there is a point.
    """
    if panel_kind(rows) == "GCI":
        values = rows["gci_pct"].astype(float).abs()
    else:
        values = rows["change_abs"].astype(float).abs()
    return bool((np.isfinite(values) & (values > 0)).any())


def style_axes(ax, target, x_ticks, y_values):
    """
    Style of one panel: log axes with plain numbers (no minor labels) and a closed navy box.

    Args:
        ax (matplotlib.axes.Axes): Axes.
        target (Target): Target of the figure.
        x_ticks (Array): Values marked on the x axis (the N of the meshes).
        y_values (Array): Positive values shown on the y axis (data and criterion).
    """
    from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.xaxis.set_major_locator(FixedLocator(sorted(x_ticks)))
    ax.xaxis.set_major_formatter(number_formatter(target))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=log_ticks(y_values), numticks=30))
    ax.yaxis.set_major_formatter(log_formatter(target))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_formatter(NullFormatter())
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(COLORS["ink"])
        spine.set_linewidth(1.0)
    ax.tick_params(which="minor", length=0)


def mesh_panel(ax, rows, conditions, colors, adopted, gci_max_pct, target, qoi_label):
    """
    Draws one panel: the GCI (or the absolute change) of one quantity of interest against N.

    Args:
        ax (matplotlib.axes.Axes): Axes.
        rows (pd.DataFrame): Rows of the mesh table of this quantity (one zone).
        conditions (list): Conditions in order (marker and line style).
        colors (dict): `{family: color}`.
        adopted (tuple): `(family, N)` of the adopted mesh, or `(None, None)`.
        gci_max_pct (float): Acceptance criterion of the GCI [%].
        target (Target): Target of the figure.
        qoi_label (str): Title of the panel.
    """
    kind = panel_kind(rows)
    adopted_family_key, adopted_N = adopted
    shown = []

    for (family, condition), series in rows.groupby(["family", "condition"], sort=False):
        series = series.sort_values("N_fine")
        color = colors[family]
        index = conditions.index(condition)

        if kind == "GCI":
            series = series[np.isfinite(series["gci_pct"].astype(float))]
            y = series["gci_pct"].astype(float).abs()
        else:
            y = series["change_abs"].astype(float).abs()
        positive = y > 0
        series = series[positive]
        y = y[positive]
        if not len(series):
            continue
        shown.extend(y.tolist())
        ax.plot(series["N_fine"], y, zorder=3, **condition_style(index, color))

        if family == adopted_family_key:
            at_adopted = series["N_fine"] == adopted_N
            if at_adopted.any():
                ax.plot(series["N_fine"][at_adopted], y[at_adopted],
                        **adopted_style(index, color))

    if kind == "GCI":
        criterion = gci_max_pct
        ax.set_ylabel("GCI [%]")
    else:
        tolerances = rows["tol_abs"].dropna().astype(float)
        criterion = float(tolerances.iloc[0]) if len(tolerances) else None
        ax.set_ylabel("|change| between meshes")
    if criterion is not None:
        ax.axhline(criterion, color=COLORS["ink"], zorder=1, **CRITERION_LINE)
        shown.append(criterion)

    ax.set_title(qoi_label, fontsize=target.font_size * 0.9, color=COLORS["ink"])
    style_axes(ax, target, rows["N_fine"].unique(), shown)


def mesh_figure(table, decisions, zone, target_name="clearml", out_path=None,
                gci_max_pct=DEFAULT_GCI_MAX_PCT, qoi_labels=None, columns=3):
    """
    Draws the mesh figure of one zone: the GCI of each quantity of interest against the
    number of points of the fine mesh of each triplet.

    Args:
        table (pd.DataFrame): Mesh table of the study.
        decisions (dict): Mesh decisions of the study, `{zone: decision}`.
        zone (str): Zone.
        target_name (str): "clearml" or "article".
        out_path (str): Output file (the extension of the target replaces its own); None
            returns the figure without saving.
        gci_max_pct (float): Acceptance criterion of the GCI [%].
        qoi_labels (dict): `{qoi: label}` for the panel titles. Default: the names of the study.
        columns (int): Panels per row.

    Returns:
        str | matplotlib.figure.Figure: Path of the saved figure, or the figure when
            `out_path` is None.

    Raises:
        ValueError: The table has no row of the zone.

    Examples:
        >>> table = pd.read_csv("reports/mesh.csv")
        >>> decisions = json.load(open("reports/mesh_decision.json"))
        >>> mesh_figure(table, decisions, "adsorption", target_name="article",
        ...             out_path="figures/mesh_adsorption.png")
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    target = apply_design(target_name)
    rows = table[table["zone"] == zone]
    if not len(rows):
        raise ValueError(f"the mesh table has no rows of the zone {zone!r}")
    qoi_labels = qoi_labels or {}

    families = list(dict.fromkeys(rows["family"]))
    conditions = list(dict.fromkeys(rows["condition"]))
    colors = family_colors(families)
    adopted = adopted_family((decisions or {}).get(zone))

    qois = []
    for qoi in dict.fromkeys(rows["qoi"]):
        if has_points(rows[rows["qoi"] == qoi]):
            qois.append(qoi)
    n_rows = int(np.ceil(len(qois) / columns))
    width = target.width_in
    height = 2.5 * n_rows + 0.9
    fig, axes = plt.subplots(n_rows, columns, figsize=(width, height), squeeze=False,
                             layout="constrained")
    for ax, qoi in zip(axes.ravel(), qois):
        mesh_panel(ax, rows[rows["qoi"] == qoi], conditions, colors, adopted, gci_max_pct,
                   target, qoi_labels.get(qoi, qoi))
    for ax in axes.ravel()[len(qois):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Points of the fine mesh, N [-]")

    handles = []
    for family in families:
        handles.append(Line2D([], [], color=colors[family], lw=2.4,
                              label=family_label(family, target)))
    for index, condition in enumerate(conditions):
        handles.append(Line2D([], [], label=str(condition),
                              **condition_style(index, COLORS["ink"])))
    handles.append(Line2D([], [], color=COLORS["ink"], label="Acceptance criterion",
                          **CRITERION_LINE))
    if adopted[0] is not None:
        adopted_text = "Adopted"
        handles.append(Line2D([], [], label=f"{adopted_text}: {family_label(adopted[0], target)}, "
                                            f"N = {adopted[1]}",
                              **adopted_style(0, COLORS["ink"])))
    fig.legend(handles=handles, loc="outside upper center", ncols=min(len(handles), 4),
               fontsize=target.font_size * 0.9)

    if out_path is None:
        return fig
    root, _ = os.path.splitext(out_path)
    path = f"{root}.{target.file_format}"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
