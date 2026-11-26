"""
Tracker that follows a run live in ClearML.
"""
import glob
import os
import time

import pandas as pd


try:
    from clearml import Task
except ModuleNotFoundError:
    Task = None

from pyMBTSA.tracking import Tracker
from pyMBTSA.utils.constants import ZERO_C_K as K


OPERATION = ("case", "solid", "feed", "recycle")


def flat(d: dict, prefix: str = "") -> dict:
    """
    Flattens nested dicts into dotted keys, {a: {b: 1}} -> {"a.b": 1}.

    Args:
        d (dict): Nested dict.
        prefix (str): Prefix of the keys.

    Returns:
        dict: Flat dict.
    """
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def numbers(d: dict) -> dict:
    """
    Numeric entries of a dict as floats (booleans and non-numbers dropped).

    Args:
        d (dict): Dict of values.

    Returns:
        dict: {key: float}.
    """
    return {k: float(v) for k, v in d.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}


class ClearMLTracker(Tracker):
    """
    Sends a run to a ClearML task. Needs `pip install pyMBTSA[clearml]` and `clearml-init`.

    | Section of the task | Content |
    |---|---|
    | Configuration | the input file, and its `numerics`, `model` and operation blocks as parameters |
    | Plots | table with the solid in and out of each zone of each pass |
    | Scalars | per pass: solid leaving each zone, cycle metrics, tear changes, time |
    | Single values | final cycle metrics, passes, `converged` |
    | Debug samples and artifacts | figures and results folder |

    Args:
        project (str): ClearML project of a new task.
        name (str): Name of the new task.
        task (clearml.Task): A task already open, in place of `project` and `name`.

    Examples:
        Follow a cycle in ClearML:

        >>> from pyMBTSA.tracking import ClearMLTracker
        >>> tracker = ClearMLTracker("MBTSA", "mondino2022_activated_carbon")
        >>> case.run(tracker=tracker)
        >>> tracker.close()
    """

    def __init__(self, project: str = None, name: str = None, task=None):
        if task is None:
            if Task is None:
                raise ModuleNotFoundError("ClearMLTracker needs clearml: "
                                          "pip install pyMBTSA[clearml]")
            task = Task.init(project_name=project, task_name=name,
                             auto_connect_frameworks={"matplotlib": False})
        self.task = task
        self.logger = task.get_logger()
        self.rows, self.n, self.total, self.t0 = [], 0, 1, time.time()

    def start(self, d, run_dir, zones, n_passes):
        """Sends the input and its parameter blocks; resets the progress."""
        self.task.connect_configuration(d, name="input")
        self.task.connect(flat(d["numerics"]), name="numerics")
        if "model" in d:
            self.task.connect(dict(d["model"]), name="model")
        self.task.connect(flat({k: d[k] for k in OPERATION if k in d}), name="operation")
        self.total, self.t0 = len(zones) * n_passes, time.time()
        self.task.set_progress(0)

    def zone_done(self, k, zone, out):
        """Adds the row of the zone to the table and reports its scalars and the progress."""
        self.n += 1
        p, sol, si = out["profiles"], out["solution"], out.get("solid_in")
        now = time.time()
        row = dict(n=self.n, cycle=k, zone=zone,
                   Ts_in_C=round(si["T_K"] - K, 2) if si else None,
                   q_CO2_in=round(si["q_CO2"], 4) if si else None,
                   Ts_out_C=round(float(p["Ts"][0]) - K, 2),
                   q_CO2_out=round(float(p["q_CO2"][0]), 4),
                   t_final_s=round(float(sol.ts[-1]), 1),
                   steps=int(sol.stats["num_steps"]), wall_s=round(now - self.t0, 1))
        self.t0 = now
        self.rows.append(row)
        self.logger.report_table("zones", "solid in and out", iteration=0,
                                 table_plot=pd.DataFrame(self.rows))
        for key in ("Ts_out_C", "q_CO2_out", "wall_s"):
            self.logger.report_scalar(f"zone {zone}", key, row[key], iteration=k)
        self.task.set_progress(min(99, int(100 * self.n / self.total)))

    def pass_done(self, entry):
        """Reports the cycle metrics, the tear changes and the time of the pass."""
        k = entry["cycle"]
        for key, v in numbers(entry["metrics"]["cycle"]).items():
            self.logger.report_scalar("cycle", key, v, iteration=k)
        for key, v in numbers(entry["changes"] or {}).items():
            self.logger.report_scalar("tear change / tolerance", key, v, iteration=k)
        self.logger.report_scalar("cost", "pass_time_s", entry["time_s"], iteration=k)

    def finish(self, result):
        """Reports the final metrics and uploads the results folder."""
        if result is not None:
            for key, v in numbers(result.metrics["cycle"]).items():
                self.logger.report_single_value(key, v)
            self.logger.report_single_value("passes", result.passes)
            self.logger.report_single_value("converged", int(result.converged))
            if result.run_dir:
                self.upload_folder(result.run_dir)
        self.task.set_progress(100)

    def fail(self, error):
        """Marks the task as failed, with the error as the reason."""
        self.task.mark_failed(status_reason=f"{type(error).__name__}: {error}"[-500:])

    def upload_folder(self, run_dir: str):
        """
        Uploads the figures of a results folder as images and the folder as an artifact.

        Args:
            run_dir (str): Results folder.
        """
        for png in sorted(glob.glob(os.path.join(run_dir, "figures", "**", "*.png"),
                                    recursive=True)):
            rel = os.path.relpath(png, os.path.join(run_dir, "figures"))
            self.logger.report_image("figures", rel, local_path=png, iteration=0)
        self.task.upload_artifact("results", artifact_object=run_dir)

    def close(self):
        """
        Closes the task. The task stays open after the run until this is called.
        """
        self.task.close()
