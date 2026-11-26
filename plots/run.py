"""All the figures of a saved run, in <run_dir>/figures/."""
import glob
import logging
import os

from pyMBTSA.plots.animation import animate_zone
from pyMBTSA.plots.cycles import plot_cycles
from pyMBTSA.plots.evolution import plot_zone_time
from pyMBTSA.plots.profiles import plot_zone_profiles


log = logging.getLogger(__name__)


def plot_run(run_dir, animate=False):
    """
    Draws the figures of a results folder into its `figures/` folder.

    | File | Content |
    |---|---|
    | `figures/cycle_NN/<zone>_profiles.png` | profiles along the zone, from `plot_zone_profiles` |
    | `figures/cycle_NN/<zone>_time.png` | ends of the zone over time, from `plot_zone_time` |
    | `figures/cycles.png` | cycle metrics per pass, from `plot_cycles` |
    | `figures/cycle_NN/<zone>.gif` | animation of each zone of the last pass, with `animate` |

    Args:
        run_dir (str): Results folder written by `Pipeline.run`.
        animate (bool): Also writes the animations.

    Returns:
        list: Paths of the written files.
    """
    written = []
    fig_dir = os.path.join(run_dir, "figures")
    for csv_path in sorted(glob.glob(os.path.join(run_dir, "csv", "cycle_*", "simulation_*.csv"))):
        cycle = os.path.basename(os.path.dirname(csv_path))
        zone = os.path.basename(csv_path)[len("simulation_"):-len(".csv")]
        out = os.path.join(fig_dir, cycle, zone)
        written += [plot_zone_profiles(csv_path, f"{out}_profiles.png"),
                    plot_zone_time(csv_path, f"{out}_time.png")]
    if animate:
        csvs = sorted(glob.glob(os.path.join(run_dir, "csv", "cycle_*", "simulation_*.csv")))
        last = os.path.dirname(csvs[-1]) if csvs else None
        for csv_path in (c for c in csvs if os.path.dirname(c) == last):
            zone = os.path.basename(csv_path)[len("simulation_"):-len(".csv")]
            out = os.path.join(fig_dir, os.path.basename(last), f"{zone}.gif")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            written.append(animate_zone(csv_path, out))
    history = os.path.join(run_dir, "summary", "history.json")
    if os.path.exists(history):
        written.append(plot_cycles(history, os.path.join(fig_dir, "cycles.png")))
    written = [p for p in written if p]
    log.info(f"  Figures: {len(written)} in {fig_dir}")
    return written
