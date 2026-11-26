"""Figure of model values against measured values, one strip per quantity in its own units."""
from pyMBTSA.plots.common import INK, TEAL, pyplot, save, style


def plot_comparison(rows, out_path, title="Model vs measured"):
    """
    Draws model values against measured values, one row per quantity.

    The measured value is a hollow marker with its uncertainty bar, the model value is a dot,
    and the difference is written beside them.

    Args:
        rows (list): `(name, measured, model)` or `(name, measured, model, uncertainty)`, the
            uncertainty in the units of the value.
        out_path (str): Output file.
        title (str): Title of the figure.

    Returns:
        str: `out_path`.

    Examples:
        Compare an outlet temperature (with its uncertainty) and a purity:

        >>> plot_comparison([("T outlet desorption [°C]", 81.2, 79.7, 1.5),
        ...                  ("CO₂ purity [%]", 10.8, 11.0)], "comparison.png")
    """
    plt = pyplot()
    rows = [tuple(r) + (None,) * (4 - len(r)) for r in rows]
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.6, 0.95 * len(rows) + 0.9),
                             squeeze=False, layout="constrained")
    for ax, (name, meas, model, u) in zip(axes[:, 0], rows):
        ax.errorbar([meas], [0], xerr=[u] if u else None, fmt="o", color=INK, mfc="white",
                    markersize=8, capsize=4, linewidth=1.2, label="Measured")
        ax.plot([model], [0], "o", color=TEAL, markersize=8, label="Model")
        span = max(abs(model - meas), u or 0.0, 1e-12 + 0.02 * abs(meas))
        ax.set_xlim(min(meas, model) - 1.2 * span, max(meas, model) + 1.2 * span)
        ax.set_yticks([])
        ax.set_ylim(-1, 1)
        style(ax, "")
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{name}:  model {model:.4g}, measured {meas:.4g}"
                     + (f" ± {u:.2g}" if u else "") + f"  (Δ = {model - meas:+.3g})",
                     fontsize=9, color=INK, loc="left")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.suptitle(title, fontsize=10, color=INK)
    return save(fig, out_path)
