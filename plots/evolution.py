"""Time evolution of a zone at its two ends, z = 0 (solid line) and z = L (dashed)."""
from pyMBTSA.plots.common import INK, ZONE_TITLES, panels, pyplot, read_zone, save, style


def plot_zone_time(csv_path, out_path, title=None):
    """
    Draws the two ends of one zone over time, one panel per quantity.

    Each quantity is drawn at `z = 0` and at `z = L`.

    Args:
        csv_path (str): `simulation_<zone>.csv` of a results folder, with several saved times.
        out_path (str): Output file.
        title (str): Title of the figure.

    Returns:
        str | None: `out_path`, or None when the file has no quantity to draw.
    """
    plt = pyplot()
    df, zone, _ = read_zone(csv_path)
    pans = panels(df)
    if not pans:
        return None
    t = df["t"].to_numpy()
    t, tlabel = (t / 60.0, "Time [min]") if t[-1] > 600 else (t, "Time [s]")

    fig, axes = plt.subplots(1, len(pans), figsize=(4.2 * len(pans), 3.6),
                             squeeze=False, layout="constrained")
    for ax, (ylabel, series) in zip(axes[0], pans):
        for name, color, b in series:
            ax.plot(t, b[:, 0], color=color, linewidth=2.0, label=f"{name}, z = 0")
            ax.plot(t, b[:, -1], color=color, linewidth=2.0, linestyle="--",
                    label=f"{name}, z = L")
        style(ax, ylabel, tlabel)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle(f"{title or ZONE_TITLES.get(zone, zone)} — ends of the zone over time",
                 fontsize=10, color=INK)
    return save(fig, out_path)
