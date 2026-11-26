"""Animations of the axial profiles of one zone or of the whole cycle over time, from the saved CSVs."""
import numpy as np

from pyMBTSA.plots.common import INK, ZONE_TITLES, block, panels, pyplot, read_zone, style


def frames_by_change(series, n_frames):
    """
    Fractional saved rows of the frames, spaced by the accumulated change of the profiles.

    A zone settles long before its last saved time, so equal time steps would leave most
    frames on the same steady state; the frames follow the change of the state instead
    (interpolated between saved rows).

    Args:
        series (list): Arrays of shape (n_times, N).
        n_frames (int): Number of frames.

    Returns:
        np.ndarray: Fractional row index of each frame.
    """
    rows = series[0].shape[0]
    change = np.zeros(rows)
    for b in series:
        span = np.ptp(b) or 1.0
        change[1:] += np.abs(np.diff(b, axis=0)).sum(axis=1) / span
    cum = np.cumsum(change)
    if cum[-1] == 0.0:
        return np.linspace(0.0, rows - 1, n_frames)
    return np.interp(np.linspace(0.0, cum[-1], n_frames), cum, np.arange(rows, dtype=float))


def at(a, pos):
    """
    Row `pos` of `a`, interpolated linearly when `pos` is fractional.

    Args:
        a (np.ndarray): Array of saved rows.
        pos (float): Fractional row index.

    Returns:
        np.ndarray: The row.
    """
    i = min(int(np.floor(pos)), len(a) - 1)
    if i == len(a) - 1:
        return a[-1]
    f = pos - i
    return (1.0 - f) * a[i] + f * a[i + 1]


def animate_zone(csv_path, out_path, n_frames=90, fps=6, hold_s=2.0, title=None):
    """
    Animates the profiles of one zone along its height, from its initial state to steady state.

    The frames are spaced by the change of the profiles, not by time, and the time is written
    in the title.

    Args:
        csv_path (str): `simulation_<zone>.csv` of a run saved with several times.
        out_path (str): Output file, `.gif` or `.mp4`. The `.mp4` needs ffmpeg.
        n_frames (int): Frames before the final hold.
        fps (int): Frames per second.
        hold_s (float): Seconds the final state is held.
        title (str): Title of the animation.

    Returns:
        str | None: `out_path`, or None when the file has a single time or no quantity to draw.
    """
    from matplotlib import animation

    plt = pyplot()
    df, zone, z = read_zone(csv_path)
    pans = panels(df)
    t = df["t"].to_numpy()
    if not pans or len(t) < 2:
        return None
    n_nodes = pans[0][1][0][2].shape[1]
    z, zlabel = (z, "Height z [m]") if z is not None else (np.arange(n_nodes), "Node")
    blocks = [b for _, series in pans for _, _, b in series]
    rows = frames_by_change(blocks, n_frames)
    rows = np.concatenate([rows, np.full(int(round(hold_s * fps)), rows[-1])])

    fig, axes = plt.subplots(1, len(pans), figsize=(4.2 * len(pans), 3.6),
                             squeeze=False, layout="constrained")
    lines = []
    for ax, (ylabel, series) in zip(axes[0], pans):
        lo = min(np.nanmin(b) for _, _, b in series)
        hi = max(np.nanmax(b) for _, _, b in series)
        pad = 0.05 * (hi - lo or 1.0)
        ax.set_xlim(z[0], z[-1])
        ax.set_ylim(lo - pad, hi + pad)
        for name, color, b in series:
            (ln,) = ax.plot(z, b[0], color=color, linewidth=2.0, label=name)
            lines.append((ln, b))
        style(ax, ylabel, zlabel)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=8)
    head = fig.suptitle("", fontsize=10, color=INK)
    name = title or ZONE_TITLES.get(zone, zone)

    def draw(k):
        for ln, b in lines:
            ln.set_ydata(at(b, k))
        head.set_text(f"{name} — t = {at(t, k):.0f} s")
        return [ln for ln, _ in lines] + [head]

    anim = animation.FuncAnimation(fig, draw, frames=rows, blit=False)
    writer = (animation.FFMpegWriter(fps=fps) if str(out_path).endswith(".mp4")
              else animation.PillowWriter(fps=fps))
    anim.save(out_path, writer=writer, dpi=100)
    plt.close(fig)
    return out_path


def _zone_frames(csv_path):
    """Times, mesh and the profile columns of plot_cycle_profiles at every saved time."""
    df, zone, z = read_zone(csv_path)
    sp = [c[3:-2] for c in df.columns if c.startswith("Cg_") and c.endswith("_0")]
    total = sum(block(df, f"Cg_{x}_") for x in sp)
    cols = {}
    for x in sp[:-1]:
        cols[f"y_{x}"] = block(df, f"Cg_{x}_") / total
    for x in [c[2:-2] for c in df.columns if c.startswith("q_") and c.endswith("_0")]:
        cols[f"q_{x}"] = block(df, f"q_{x}_")
    for prefix, name in (("Tg_", "T_gas"), ("Ts_", "T_solid"), ("Tf_", "T_fluid")):
        b = block(df, prefix)
        if b is not None:
            cols[name] = b - 273.15
    if z is None:
        z = np.linspace(0.0, 1.0, next(iter(cols.values())).shape[1])
    return zone, df["t"].to_numpy(), z, cols


def animate_cycle(csv_dir, out_path, zones=None, n_frames=90, fps=10, hold_s=2.0, dpi=110,
                  supersample=2, **plot_kwargs):
    """
    Animates every zone of the cycle in the layout of `plot_cycle_profiles`.

    Each zone runs from its initial state to its own end time. Every frame shows each zone at
    the same fraction of its change, with its time in the header.

    Args:
        csv_dir (str): `csv/cycle_NN` of a run saved with several times.
        out_path (str): Output `.gif`.
        zones (list): Zones in the order of the solid. Default: those found in `csv_dir`.
        n_frames (int): Frames before the final hold.
        fps (int): Frames per second.
        hold_s (float): Seconds the final state is held.
        dpi (int): Resolution of the frames.
        supersample (int): Each frame is drawn at `dpi * supersample` and reduced, for smooth
            text.
        **plot_kwargs (dict): Arguments of `plot_cycle_profiles`, such as `reference_dir`, `ylims`,
            `labels` and `arrows`.

    Returns:
        str: `out_path`.
    """
    import glob
    import os
    import shutil
    import tempfile

    import pandas as pd
    from PIL import Image

    from pyMBTSA.plots.cycle_profiles import LABELS, plot_cycle_profiles

    if zones is None:
        found = {os.path.basename(p)[len("simulation_"):-len(".csv")]
                 for p in glob.glob(os.path.join(csv_dir, "simulation_*.csv"))}
        zones = [z for z in ZONE_TITLES if z in found]
    data = {z: _zone_frames(os.path.join(csv_dir, f"simulation_{z}.csv")) for z in zones}
    pos = {z: frames_by_change(list(c.values()), n_frames) for z, (_, _, _, c) in data.items()}
    labels = dict(plot_kwargs.pop("labels", None) or {})
    names = {**LABELS["zones"], **labels.get("zones", {})}

    tmp = tempfile.mkdtemp()
    frames = []
    try:
        for k in range(n_frames):
            folder = os.path.join(tmp, "profiles")
            os.makedirs(folder, exist_ok=True)
            heads = {}
            for z, (_, t, zz, cols) in data.items():
                pk = pos[z][k]
                pd.DataFrame({"z_m": zz, **{c: at(v, pk) for c, v in cols.items()}}).to_csv(
                    os.path.join(folder, f"{z}.csv"), index=False)
                heads[z] = f"{names.get(z, z)}\n{at(t, pk):.0f} s"
            png = os.path.join(tmp, f"frame_{k:03d}.png")
            plot_cycle_profiles(folder, png, zones=zones, dpi=dpi * supersample,
                                labels={**labels, "zones": heads}, **plot_kwargs)
            im = Image.open(png).convert("RGB")
            if supersample > 1:
                im = im.resize((im.width // supersample, im.height // supersample),
                               Image.LANCZOS)
            frames.append(im.quantize(colors=256, dither=Image.Dither.NONE))
        hold = int(round(hold_s * fps))
        frames += [frames[-1]] * hold
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        frames[0].save(out_path, save_all=True, append_images=frames[1:],
                       duration=int(1000 / fps), loop=0, optimize=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_path
