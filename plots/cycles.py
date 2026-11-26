"""Figure of the cycle metrics pass by pass, from `summary/history.json`."""
import json

from pyMBTSA.plots.common import INK, TEAL, pyplot, save, style


METRICS = [
    ("CO₂ purity", "%", "CO2_purity_pct"),
    ("CO₂ capture", "%", "CO2_capture_pct"),
    ("CO₂ taken up in the adsorption", "mol/kg", "delta_q_CO2_ads_mol_kg"),
    ("CO₂ released in the desorption", "mol/kg", "delta_q_CO2_des_mol_kg"),
    ("Solid temperature back to the adsorption", "°C", "solid_T_C"),
    ("CO₂ loading back to the adsorption", "mol/kg", "solid_q_CO2"),
]


def value(h, key):
    """
    Metric of one pass of the history.

    Args:
        h (dict): Entry of the pass.
        key (str): Key of `METRICS`.

    Returns:
        float | None: The value, or None when the pass has no such metric.
    """
    if key == "solid_T_C":
        return h["tears"]["solid"]["T_K"] - 273.15
    if key == "solid_q_CO2":
        return h["tears"]["solid"]["q_CO2"]
    return h["metrics"]["cycle"].get(key)


def plot_cycles(history_path, out_path):
    """
    Draws the cycle metrics against the pass, one metric per panel.

    Args:
        history_path (str): `summary/history.json` of a results folder.
        out_path (str): Output file.

    Returns:
        str | None: `out_path`, or None when the history is empty.
    """
    plt = pyplot()
    with open(history_path, encoding="utf-8") as fh:
        history = json.load(fh)
    if not history:
        return None
    cycles = [h["cycle"] for h in history]
    panels = []
    for title, unit, key in METRICS:
        values = [value(h, key) for h in history]
        if None not in values:
            panels.append((title, unit, values))
    ncols = min(3, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows),
                             layout="constrained", squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax, (title, unit, values) in zip(axes.ravel(), panels):
        ax.plot(cycles, values, color=TEAL, linewidth=2.0, marker="o", markersize=5)
        ax.annotate(f"{values[-1]:.4g}", (cycles[-1], values[-1]), xytext=(4, 4),
                    textcoords="offset points", fontsize=8, color=INK)
        style(ax, unit, "Pass")
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xticks(cycles if len(cycles) <= 12 else ax.get_xticks())
    return save(fig, out_path)
