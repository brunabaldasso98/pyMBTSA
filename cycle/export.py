"""
Export of a run to plain CSV tables.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from pyMBTSA.cycle.results import per_species_columns


K = 273.15


def metrics_table(metrics: dict) -> pd.DataFrame:
    """
    Metrics as a long table.

    Args:
        metrics (dict): `{section: {key: value}}`.

    Returns:
        pd.DataFrame: Columns `section`, `key`, `value`; the `cycle` section first.
    """
    order = ["cycle"] + [s for s in metrics if s != "cycle"]
    return pd.DataFrame([(s, k, v) for s in order if s in metrics
                         for k, v in metrics[s].items()], columns=["section", "key", "value"])


def history_table(history: list) -> pd.DataFrame:
    """
    History of the passes as a table.

    Args:
        history (list): `CycleResult.history`.

    Returns:
        pd.DataFrame: One row per pass: `cycle`, `time_s`, `change_<tear>`, then the cycle metrics.
    """
    rows = []
    for h in history:
        row = {"cycle": h["cycle"], "time_s": h.get("time_s")}
        row.update({f"change_{k.replace(' ', '_')}": v
                    for k, v in (h.get("changes") or {}).items()})
        row.update(h["metrics"].get("cycle", {}))
        rows.append(row)
    return pd.DataFrame(rows)


def result_profiles(result) -> dict:
    """
    Final profiles of a cycle, on the mesh of each zone.

    Args:
        result (CycleResult): A result of `Pipeline.run`.

    Returns:
        dict: `{zone: DataFrame}`, temperatures in °C.
    """
    out = {}
    for zone, o in result.zones.items():
        p, b = o["profiles"], o["build"]
        sp = b.spec.species
        cols = {"z_m": np.asarray(b.params.geometry.z)}
        cols.update({f"y_{x}": p[f"y_{x}"] for x in sp.explicit if f"y_{x}" in p})
        cols.update({f"q_{x}": p[f"q_{x}"] for x in sp.adsorbing})
        for key, name in (("Tg", "T_gas"), ("Ts", "T_solid"), ("Tf", "T_fluid")):
            if key in p:
                cols[name] = np.asarray(p[key]) - K
        out[zone] = pd.DataFrame(cols)
    return out


def csv_profiles(csv_path: str) -> pd.DataFrame:
    """
    Final profiles of one zone from its saved CSV (last saved time).

    Args:
        csv_path (str): `simulation_<zone>.csv` of a results folder.

    Returns:
        pd.DataFrame: Columns `z_m`, `y_<sp>`, `q_<sp>` and the temperatures in °C. Without
            `mesh_<zone>.csv`, `z_m` holds the node indices.
    """
    df = per_species_columns(pd.read_csv(csv_path))
    last = df.iloc[-1]

    def row(prefix):
        cols = [c for c in df.columns if c.startswith(prefix) and c[len(prefix):].isdigit()]
        cols.sort(key=lambda c: int(c[len(prefix):]))
        return last[cols].to_numpy(dtype=float) if cols else None

    gas = [c[3:-2] for c in df.columns if c.startswith("Cg_") and c.endswith("_0")]
    loads = [c[2:-2] for c in df.columns if c.startswith("q_") and c.endswith("_0")]
    cols = {}
    if gas:
        total = sum(row(f"Cg_{x}_") for x in gas)
        cols.update({f"y_{x}": row(f"Cg_{x}_") / total for x in gas[:-1]})
    cols.update({f"q_{x}": row(f"q_{x}_") for x in loads})
    for prefix, name in (("Tg_", "T_gas"), ("Ts_", "T_solid"), ("Tf_", "T_fluid")):
        v = row(prefix)
        if v is not None:
            cols[name] = v - K
    n = len(next(iter(cols.values())))
    zone = os.path.basename(csv_path)[len("simulation_"):-len(".csv")]
    mesh = os.path.join(os.path.dirname(csv_path), f"mesh_{zone}.csv")
    z = pd.read_csv(mesh)["z_m"].to_numpy() if os.path.exists(mesh) else np.arange(n)
    return pd.DataFrame({"z_m": z, **cols})


def export_results(source, folder: str) -> list:
    """
    Writes the results of the last pass as CSV tables.

    Args:
        source (CycleResult | str): A result of `Pipeline.run`, or a results folder written by it.
        folder (str): Output folder.

    Returns:
        list: Paths of the written files.

    | File | Content |
    |---|---|
    | `metrics.csv` | one row per metric: `section`, `key`, `value` |
    | `history.csv` | one row per pass: `cycle`, `time_s`, `change_<tear>` and the cycle metrics |
    | `profiles/<zone>.csv` | final profiles on the mesh: `z_m`, `y_<sp>`, `q_<sp>`, `T_gas`, `T_solid`, `T_fluid` |

    Temperatures are in °C.

    Examples:
        Export a result in memory, or a results folder:

        >>> export_results(result, "exported")
        >>> export_results("results/20261125_101200_000000", "exported")
    """
    if isinstance(source, (str, os.PathLike)):
        with open(os.path.join(source, "summary", "history.json"), encoding="utf-8") as fh:
            history = json.load(fh)
        metrics = history[-1]["metrics"] if history else {}
        last = sorted(glob.glob(os.path.join(source, "csv", "cycle_*")))[-1]
        profiles = {os.path.basename(p)[len("simulation_"):-len(".csv")]: csv_profiles(p)
                    for p in sorted(glob.glob(os.path.join(last, "simulation_*.csv")))}
    else:
        history, metrics, profiles = source.history, source.metrics, result_profiles(source)

    os.makedirs(os.path.join(folder, "profiles"), exist_ok=True)
    paths = [os.path.join(folder, "metrics.csv"), os.path.join(folder, "history.csv")]
    metrics_table(metrics).to_csv(paths[0], index=False)
    history_table(history).to_csv(paths[1], index=False)
    for zone, df in profiles.items():
        paths.append(os.path.join(folder, "profiles", f"{zone}.csv"))
        df.to_csv(paths[-1], index=False)
    return paths
