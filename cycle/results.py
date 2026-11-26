"""
Writing of the results folder of `Pipeline.run`.
"""
import json
import logging
import os
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from pyMBTSA.utils import logs
from pyMBTSA.utils.constants import R


log = logging.getLogger(__name__)

THERMAL_PREFIXES = ["Ts_", "Tt_", "Tf_"]
COLUMN_OF_BLOCK = {"T_hx": "Tw"}
OLD_COLUMNS = {"Cgi_0_": "Cg_CO2_", "Cgi_1_": "Cg_N2_", "qi_0_": "q_CO2_", "qi_1_": "q_N2_"}


def prefixes(spec) -> list:
    """
    Column prefix of each N-block of the state of a zone.

    Args:
        spec (ZoneSpec): Specification of the zone (`ZoneBuild.spec`).

    Returns:
        list: Prefixes such as `"Cg_CO2_"`, in the order of the state.
    """
    if spec.gas == "none":
        return THERMAL_PREFIXES
    return [COLUMN_OF_BLOCK.get(n, n) + "_" for n in spec.layout]


def per_species_columns(df):
    """
    Renames the dry-binary columns of a zone CSV (Cgi_0_, qi_0_, ...) to the per-species form.

    Args:
        df (pd.DataFrame): Zone CSV.

    Returns:
        pd.DataFrame: `df` with renamed columns; unchanged when it has none to rename.
    """
    ren = {}
    for c in df.columns:
        for old, new in OLD_COLUMNS.items():
            if c.startswith(old) and c[len(old):].isdigit():
                ren[c] = new + c[len(old):]
    return df.rename(columns=ren) if ren else df


def new_run_dir(out_dir: str) -> str:
    """
    Creates `<out_dir>/<YYYYmmdd_HHMMSS_ffffff>`.

    Args:
        out_dir (str): Parent folder.

    Returns:
        str: Absolute path of the new folder.
    """
    path = os.path.abspath(os.path.join(out_dir, datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    os.makedirs(path)
    return path


def save_input(run_dir: str, d: dict):
    """
    Writes the input as run to `<run_dir>/input.yaml`.

    Args:
        run_dir (str): Results folder.
        d (dict): The input.
    """
    with open(os.path.join(run_dir, "input.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(d, fh, allow_unicode=True, sort_keys=False)


def save_zone_csv(run_dir: str, k: int, zone: str, b, sol) -> str:
    """
    Writes the space-time profile of one zone of pass k and its mesh.

    Args:
        run_dir (str): Results folder.
        k (int): Pass.
        zone (str): Zone.
        b (ZoneBuild): Build of the zone.
        sol (diffrax.Solution): Solution of the zone.

    Returns:
        str: Path of `simulation_<zone>.csv`.
    """
    folder = os.path.join(run_dir, "csv", f"cycle_{k:02d}")
    os.makedirs(folder, exist_ok=True)
    ys = np.asarray(sol.ys)
    rows = {"t": np.asarray(sol.ts)}
    for j, prefix in enumerate(prefixes(b.spec)):
        for i in range(b.N):
            rows[f"{prefix}{i}"] = ys[:, j * b.N + i]
    if b.spec.gas != "none":
        sp = b.spec.species
        for i in range(b.N):
            c = b.P / (R * rows[f"Tg_{i}"]) - rows[f"Cg_{sp.explicit[0]}_{i}"]
            for x in sp.explicit[1:]:
                c = c - rows[f"Cg_{x}_{i}"]
            rows[f"Cg_{sp.balance}_{i}"] = c
    path = os.path.join(folder, f"simulation_{zone}.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame({"node": np.arange(b.N), "z_m": np.asarray(b.params.geometry.z)}).to_csv(
        os.path.join(folder, f"mesh_{zone}.csv"), index=False)
    return path


def save_json(path: str, data):
    """
    Writes `data` as JSON, creating the folder; non-JSON numbers are written as floats.

    Args:
        path (str): Output file.
        data (object): JSON-serializable data.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=float)


def save_pass(run_dir: str, k: int, out: dict, entry: dict):
    """
    Writes the zone CSVs, `summary/cycle_NN.json` and `summary/inputs_NN.json` of pass k.

    Args:
        run_dir (str): Results folder.
        k (int): Pass.
        out (dict): Per zone, the output of the pass.
        entry (dict): Entry of the pass in the history.
    """
    for z, o in out.items():
        save_zone_csv(run_dir, k, z, o["build"], o["solution"])
    save_json(os.path.join(run_dir, "summary", f"cycle_{k:02d}.json"), entry)
    save_json(os.path.join(run_dir, "summary", f"inputs_{k:02d}.json"),
              {z: o["inputs"] for z, o in out.items()})


def finish(run_dir: str, history: list, figures: bool, animations: bool = False):
    """
    Writes `summary/history.json` and, when matplotlib is installed, the figures.

    Args:
        run_dir (str): Results folder.
        history (list): The passes.
        figures (bool): Draws the figures (`plot_run`).
        animations (bool): Also draws the animations of the last pass.
    """
    save_json(os.path.join(run_dir, "summary", "history.json"), history)
    if figures:
        try:
            from pyMBTSA.plots import plot_run
        except ImportError:
            log.warning("matplotlib not installed: no figures (pip install pyMBTSA[plots])")
        else:
            plot_run(run_dir, animate=animations)
    log.info(f"results in {run_dir}")


class RunFolder:
    """
    Results folder of one run, with `run.log` attached to the package logger while it is open.

    Args:
        out_dir (str): Parent folder.
        d (dict): The input, written as `input.yaml`.
    """

    def __init__(self, out_dir: str, d: dict):
        self.path = new_run_dir(out_dir)
        self.handler = logs.add_file(os.path.join(self.path, "run.log"))
        save_input(self.path, d)

    def close(self):
        """Detaches `run.log` from the package logger."""
        logs.remove_handler(self.handler)
