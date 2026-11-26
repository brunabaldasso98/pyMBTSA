"""
Axial profiles of a zone.
"""
import numpy as np

from pyMBTSA.plots.common import INK, ZONE_TITLES, panels, pyplot, read_zone, save, style


N_SNAPSHOTS = 5


def plot_zone_profiles(csv_path, out_path, title=None):
    """
    Draws the profiles of one zone along its height, one panel per quantity.

    The panels are the temperatures, the loadings and the gas mole fractions. With several
    saved times, the earlier ones are drawn as light lines.

    Args:
        csv_path (str): `simulation_<zone>.csv` of a results folder.
        out_path (str): Output file.
        title (str): Title of the figure.

    Returns:
        str | None: `out_path`, or None when the file has no quantity to draw.
    """
    plt = pyplot()
    df, zone, z = read_zone(csv_path)
    pans = panels(df)
    if not pans:
        return None
    n_nodes = pans[0][1][0][2].shape[1]
    z, zlabel = (z, "Height z [m]") if z is not None else (np.arange(n_nodes), "Node")
    t = df["t"].to_numpy()
    snaps = (np.unique(np.linspace(0, len(t) - 1, N_SNAPSHOTS).round().astype(int)) if len(t) > 2
             else np.array([len(t) - 1]))

    fig, axes = plt.subplots(1, len(pans), figsize=(4.2 * len(pans), 3.6),
                             squeeze=False, layout="constrained")
    for ax, (ylabel, series) in zip(axes[0], pans):
        for name, color, b in series:
            for k in snaps[:-1]:
                ax.plot(z, b[k], color=color, linewidth=1.0, alpha=0.25)
            ax.plot(z, b[-1], color=color, linewidth=2.0, label=name)
        style(ax, ylabel, zlabel)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=8)
    note = " (light lines: earlier times)" if len(snaps) > 1 else ""
    fig.suptitle(f"{title or ZONE_TITLES.get(zone, zone)} — profiles, t = {t[-1]:.0f} s{note}",
                 fontsize=10, color=INK)
    return save(fig, out_path)
