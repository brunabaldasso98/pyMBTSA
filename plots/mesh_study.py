"""
Figure of a mesh study (`pyMBTSA.mesh_study`).
"""
import re

import numpy as np

from pyMBTSA.plots.common import INK, SPECIES_LABELS, TEAL, pyplot, save, style


QOI_LABELS = {
    r"q_(\w+)\(z=0\) \[(.*)\]": "{0} loading, solid outlet [{1}]",
    r"int q dz \[(.*)\]": "Integral of the CO₂ loading [{0}]",
    r"Ts_max \[(.*)\]": "Largest solid temperature [{0}]",
    r"Tg\(z=L\) \[(.*)\]": "Gas temperature, gas outlet [{0}]",
    r"y_(\w+) outlet \[(.*)\]": "{0} mole fraction, gas outlet [–]",
    r"recovery \[(.*)\]": "CO₂ removed from the gas [{0}]",
    r"Ts\(z=0\) \[(.*)\].*": "Solid temperature, solid outlet [{0}]",
    r"Tf\(z=L\) \[(.*)\].*": "Fluid temperature at z = L [{0}]",
    r"Tt\(z=0\) \[(.*)\].*": "Tube temperature at z = 0 [{0}]",
}


def qoi_label(name):
    """Axis label of a quantity of interest; the name itself when it is not known."""
    for pattern, text in QOI_LABELS.items():
        m = re.fullmatch(pattern, name.strip())
        if m:
            return text.format(*(SPECIES_LABELS.get(g, g) for g in m.groups()))
    return name[:1].upper() + name[1:]


def plot_mesh_study(values, gcis, out_path, title=None, ncols=3):
    """
    Draws the result of `mesh_study`, one panel per quantity of interest.

    Each panel has the value on every mesh, the GCI band of the finest mesh and the Richardson
    extrapolation. The title of the panel has the observed order, the GCI and the verdict.

    Args:
        values (dict): First output of `mesh_study`.
        gcis (dict): Second output of `mesh_study`.
        out_path (str): Output file.
        title (str): Title of the figure.
        ncols (int): Panels per row.

    Returns:
        str: `out_path`.

    Examples:
        >>> values, gcis = mesh_study(Pipeline(d))
        >>> plot_mesh_study(values, gcis, "mesh_study.png")
    """
    plt = pyplot()
    Ns = sorted(values)
    names = list(values[Ns[0]])
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows),
                             squeeze=False, layout="constrained")
    for ax, name in zip(axes.ravel(), names):
        y = np.array([values[N][name] for N in Ns])
        g = gcis.get(name) or {}
        j = g.get("judgement") or {}
        ax.plot(Ns, y, color=TEAL, marker="o", linewidth=2.0, markersize=5, label="Value on each mesh")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(N) for N in Ns])
        ax.minorticks_off()
        verdict = "converged" if j.get("accepted") else "to check"
        if j.get("judged") == "GCI" and np.isfinite(g.get("gci21", np.nan)):
            band = abs(g["gci21"] / 100.0 * y[-1])
            ax.axhspan(y[-1] - band, y[-1] + band, color=TEAL, alpha=0.12, linewidth=0,
                       label="GCI band of the finest mesh")
            if np.isfinite(g.get("phi_ext", np.nan)):
                ax.axhline(g["phi_ext"], color=INK, linestyle="--", linewidth=1.2,
                           label="Richardson extrapolation")
            head = f"GCI = {g['gci21']:.2g} %, p = {g['p']:.2f}, {verdict}"
        elif j.get("judged") == "absolute":
            head = f"Near zero, change {abs(j['change_abs']):.2g}, {verdict}"
        else:
            head = verdict.capitalize()
        style(ax, qoi_label(name), "Points of the mesh, N")
        ax.set_title(head, fontsize=8, color=INK, loc="left")
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes.ravel()[:len(names)]),
                          key=lambda hl: len(hl[0]))
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False,
               fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10, color=INK)
    return save(fig, out_path)
