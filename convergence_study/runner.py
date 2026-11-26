"""
Execute the runs of a convergence study (plan.py says which runs).
"""
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime

import numpy as np

from pyMBTSA.convergence_study.plan import ROOT, run_dir, write_json


XLA_CPU_1_THREAD = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

DONE = ("ok", "failed", "not_applicable")


def status(path: str) -> dict:
    """
    Status of a run, from what is on disk.

    Args:
        path (str): The run folder.

    Returns:
        dict: metrics.json when it exists ("status": ok, failed or not_applicable);
            {"status": "interrupted"} when the folder exists without metrics.json;
            {"status": "pending"} when there is no folder.
    """
    metrics_file = os.path.join(path, "metrics.json")

    if os.path.isfile(metrics_file):
        with open(metrics_file, encoding="utf-8") as fh:
            return json.load(fh)

    if os.path.isdir(path):
        return {"status": "interrupted"}

    return {"status": "pending"}


def keep(path: str, why: str) -> str:
    """
    Rename (never delete) the folder of a run that runs again.

    Args:
        path (str): The run folder.
        why (str): Its status, e.g. "interrupted".

    Returns:
        str: The new path, e.g. <folder>__interrupted_20261102_113500.
    """
    destination = f"{path}__{why}_{datetime.now():%Y%m%d_%H%M%S}"
    os.rename(path, destination)
    return destination


def idlest_core(interval: float = 1.0) -> int:
    """
    Core, among those this process may use, with the most idle time over `interval`
    seconds, read from /proc/stat (Linux only).

    Args:
        interval (float): Sampling interval [s].

    Returns:
        int: The core number.
    """
    def sample():
        times = {}
        with open("/proc/stat") as fh:
            for line in fh:
                if line.startswith("cpu") and line[3].isdigit():
                    fields = line.split()
                    core = int(fields[0][3:])
                    idle = int(fields[4]) + int(fields[5])
                    total = sum(int(x) for x in fields[1:])
                    times[core] = (idle, total)
        return times

    before = sample()
    time.sleep(interval)
    after = sample()

    idle_fraction = {}
    for core in os.sched_getaffinity(0):
        if core in before and core in after:
            idle = after[core][0] - before[core][0]
            total = max(1, after[core][1] - before[core][1])
            idle_fraction[core] = idle / total

    return max(idle_fraction, key=idle_fraction.get)


def freest_gpu() -> int:
    """
    GPU with the least memory in use (then the least busy), from nvidia-smi.

    Returns:
        int: The GPU index.

    Raises:
        RuntimeError: nvidia-smi does not answer or lists no GPU.
    """
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                 "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"measurement.device gpu, but nvidia-smi does not answer: {error}")

    gpus = []
    for line in result.stdout.strip().splitlines():
        index, memory_used, busy = (int(x) for x in line.split(","))
        gpus.append((memory_used, busy, index))

    if not gpus:
        raise RuntimeError("measurement.device gpu, but nvidia-smi lists no GPU")

    memory_used, busy, index = min(gpus)
    return index


AGENT_TASK_VARIABLES = ("CLEARML_TASK_ID", "TRAINS_TASK_ID", "CLEARML_PROC_MASTER_ID",
                        "TRAINS_PROC_MASTER_ID", "CLEARML_LOG_TASK_TO_BACKEND",
                        "CLEARML_SIMULATE_REMOTE_TASK", "CLEARML_TASK_NO_REUSE")


def is_inside_pymbtsa(path):
    """
    Whether a folder is pyMBTSA itself or inside it.

    Args:
        path (str): The folder.

    Returns:
        bool
    """
    folder = os.path.abspath(path)
    return folder == ROOT or folder.startswith(ROOT + os.sep)


def environment(device: str, cache: str = None, gpu="auto") -> dict:
    """
    Environment variables of a run process.

    Args:
        device (str): "cpu" (one thread, pinned to the idlest core, no GPU) or "gpu"
            (one GPU).
        cache (str, optional): Folder that keeps the Virial tables between runs
            (PYMBTSA_CACHE).
        gpu (str | int): With device "gpu": "auto" (the freest GPU now) or its index.

    Returns:
        dict: The environment.
    """
    env = dict(os.environ)

    for name in list(env):
        if name.startswith(AGENT_TASK_VARIABLES):
            del env[name]

    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["PYTHONUNBUFFERED"] = "1"

    paths = [os.path.dirname(ROOT)]
    for path in (os.environ.get("PYTHONPATH") or "").split(os.pathsep):
        if path and not is_inside_pymbtsa(path):
            paths.append(path)
    env["PYTHONPATH"] = os.pathsep.join(paths)

    if cache:
        env["PYMBTSA_CACHE"] = cache

    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["JAX_PLATFORMS"] = "cpu"
        env["XLA_FLAGS"] = XLA_CPU_1_THREAD
        env["CONVERGENCE_STUDY_CORE"] = str(idlest_core())

    if device == "gpu":
        if gpu == "auto":
            gpu = freest_gpu()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["JAX_PLATFORMS"] = "cuda"

    return env


def run_all(study, specs: list, clearml: bool = False, redo_failed: bool = False,
            log=print) -> dict:
    """
    Run the specs that are not done yet, one at a time, each in a process of its own.

    Args:
        study (Study): The study.
        specs (list[dict]): Runs of the step (plan.runs_of).
        clearml (bool): Send each run to ClearML.
        redo_failed (bool): Run again the runs that failed or were not applicable.
        log (callable): Receives the progress messages.

    Returns:
        dict: {run id: status}.
    """
    final_status = {}

    queue = []
    seen_hashes = set()
    for spec in specs:

        if spec["hash"] in seen_hashes:
            continue
        seen_hashes.add(spec["hash"])

        path = run_dir(study, spec)
        run_status = status(path)["status"]

        if run_status == "ok" or (run_status in DONE and not redo_failed):
            final_status[spec["id"]] = run_status
            continue

        if run_status != "pending":
            keep(path, run_status)

        queue.append(spec)

    for i, spec in enumerate(queue, 1):
        path = run_dir(study, spec)
        os.makedirs(path)

        config = {key: value for key, value in spec.items() if key != "d"}
        config.update(clearml=bool(clearml), study=study.path)
        spec = {**spec, "clearml": bool(clearml)}
        write_json(os.path.join(path, "config.json"), config)
        write_json(os.path.join(path, "input.json"), spec["d"])

        log(f"[{i}/{len(queue)}] {spec['zone']} {spec['step']} {spec['id']}")
        t0 = time.time()

        command = [sys.executable, "-m", "pyMBTSA.convergence_study", "_child", path]
        child_environment = environment(spec["device"], study.file("cache"), spec["gpu"])

        limit_min = spec.get("max_run_time_min")
        limit_s = None if limit_min is None else 60.0 * float(limit_min)

        with open(os.path.join(path, "run.log"), "w") as log_file:
            try:
                subprocess.run(command, env=child_environment, timeout=limit_s,
                               stdout=log_file, stderr=subprocess.STDOUT)
            except subprocess.TimeoutExpired:
                write_timeout(path, spec, limit_min, time.time() - t0)

        run_status = status(path)["status"]
        final_status[spec["id"]] = run_status
        log(f"    {run_status} in {time.time() - t0:.0f} s")

    return final_status


def write_timeout(path, spec, limit_min, elapsed_s):
    """
    Write metrics.json of a run stopped by measurement.max_run_time_min (the child was
    killed before writing it): status failed, with the reason.

    Args:
        path (str): The run folder.
        spec (dict): Spec of the run.
        limit_min (float): The limit [min].
        elapsed_s (float): How long it ran [s].
    """
    message = f"run stopped: longer than measurement.max_run_time_min = {limit_min} min"
    with open(os.path.join(path, "run.log"), "a") as log_file:
        log_file.write("\n" + message + "\n")
    write_json(os.path.join(path, "metrics.json"),
               dict(id=spec["id"], status="failed", error=message, timed_out=True,
                    end=datetime.now().isoformat(timespec="seconds"), duration_s=elapsed_s))

    if spec.get("clearml"):
        from pyMBTSA.convergence_study import clearml as cm
        try:
            cm.close_stopped(path, message)
        except Exception:
            print("ClearML: could not close the task of the stopped run:\n"
                  + traceback.format_exc(), flush=True)


def child(path: str):
    """
    Entry point of the run process: run the spec in `path` and write metrics.json last
    (a folder without it is an interrupted run).

    Args:
        path (str): The run folder, with config.json and input.json (run_all).
    """
    with open(os.path.join(path, "config.json"), encoding="utf-8") as fh:
        spec = json.load(fh)
    with open(os.path.join(path, "input.json"), encoding="utf-8") as fh:
        d = json.load(fh)

    task = None
    if spec.get("clearml"):
        from pyMBTSA.convergence_study import clearml as cm
        task = cm.open_task(spec, path)

    if os.environ.get("CONVERGENCE_STUDY_CORE"):
        core = int(os.environ["CONVERGENCE_STUDY_CORE"])
        os.sched_setaffinity(0, {core})

    from pyMBTSA.utils import logs
    logs.setup()

    metrics = dict(id=spec["id"], status="running",
                   start=datetime.now().isoformat(timespec="seconds"))
    t0 = time.time()

    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        metrics["jax"] = dict(version=jax.__version__,
                              devices=[str(device) for device in jax.devices()],
                              visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))

        if spec["timing_reps"] and spec["zone"] != "cycle":
            d["numerics"]["timing_reps"] = int(spec["timing_reps"])
        d["numerics"]["save_figures"] = False

        if spec["zone"] == "cycle":
            run_cycle(spec, d, path, metrics)
        else:
            run_zone(spec, d, path, metrics)
        metrics["status"] = "ok"

    except Exception as error:
        from pyMBTSA.cycle.case import CaseError
        if isinstance(error, CaseError):
            metrics["status"] = "not_applicable"
        else:
            metrics["status"] = "failed"
        metrics["error"] = traceback.format_exc()
        print(metrics["error"], flush=True)

    metrics["end"] = datetime.now().isoformat(timespec="seconds")
    metrics["duration_s"] = time.time() - t0

    write_json(os.path.join(path, "metrics.json"), metrics)

    if task is not None:
        from pyMBTSA.convergence_study import clearml as cm
        try:
            print("ClearML:", cm.send(task, path, spec, metrics), flush=True)
        except Exception:
            print("ClearML failed (the run is saved; `send` sends it later):\n"
                  + traceback.format_exc(), flush=True)
        task.close()


def run_zone(spec, d, path, metrics):
    """
    Run one zone alone, with its frozen inputs, and fill `metrics`.

    Args:
        spec (dict): Spec of the run (config.json).
        d (dict): The input.
        path (str): The run folder.
        metrics (dict): Content of metrics.json, filled in place.
    """
    from pyMBTSA.convergence_study.a_priori import expectations, zone_numbers
    from pyMBTSA.convergence_study.qois import zone_parameters, zone_report
    from pyMBTSA.cycle.pipeline import Pipeline

    case = Pipeline(d)
    inputs = spec["inputs"] or {}

    b, sol = case.run_zone(spec["zone"], **inputs)

    write_json(os.path.join(path, "parameters.json"),
               dict(input=d, zone=zone_parameters(b, inputs, case.d)))

    ts = np.asarray(sol.ts, dtype=np.float64)
    np.savez(os.path.join(path, "solution.npz"),
             ts=ts, ys=np.asarray(sol.ys, dtype=np.float64),
             z=np.asarray(b.params.geometry.z, dtype=np.float64), N=b.N)

    metrics.update(zone_report(case.d, b, sol, inputs))

    numbers = zone_numbers(b, sol.ys[-1], case.d)
    numbers["expect"] = expectations(numbers)
    metrics["a_priori"] = numbers

    metrics["timing"] = b.timing
    finite_ts = ts[np.isfinite(ts)]
    metrics.update(N=b.N, t_res_s=float(b.t_res), t_ceiling_s=float(b.t_final),
                   t_end_s=float(finite_ts[-1]),
                   steps=int(np.asarray(sol.stats["num_steps"])),
                   accepted_steps=int(np.asarray(sol.stats["num_accepted_steps"])),
                   rejected_steps=int(np.asarray(sol.stats["num_rejected_steps"])))


def run_cycle(spec, d, path, metrics):
    """
    Run the whole cycle (cycle and sensitivity steps) and fill `metrics`.

    Args:
        spec (dict): Spec of the run (config.json); unused.
        d (dict): The input.
        path (str): The run folder; the cycle writes its results in <path>/cycle.
        metrics (dict): Content of metrics.json, filled in place.
    """
    from pyMBTSA.cycle.pipeline import Pipeline

    write_json(os.path.join(path, "parameters.json"), dict(input=d))
    result = Pipeline(d).run(out_dir=os.path.join(path, "cycle"))

    def numbers(values):
        """Only the numbers of a dict of metrics (no text, no True/False)."""
        return {key: value for key, value in values.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)}

    history = []
    for h in result.history:
        history.append(dict(cycle=h["cycle"], metrics=numbers(h["metrics"]["cycle"]),
                            changes=h["changes"], time_s=h["time_s"]))

    zone_qois = {}
    zone_metrics = {}
    for zone, values in result.metrics.items():
        if zone == "cycle":
            continue
        zone_qois[zone] = cycle_zone_outlets(result.zones[zone])
        zone_metrics[zone] = numbers(values)

    metrics.update(history=history, N=dict(d["numerics"]["N"]), passes=result.passes,
                   converged=result.converged, run_dir=result.run_dir,
                   qois=numbers(result.metrics["cycle"]), zone_qois=zone_qois,
                   zone_metrics=zone_metrics)


def cycle_zone_outlets(zone_result):
    """
    Outlets of one zone in the last pass of the cycle (qois.outlet_states).

    Args:
        zone_result (dict): CycleResult.zones[zone] (build, solution, gas, ...).

    Returns:
        dict: {qoi: value}.
    """
    from pyMBTSA.convergence_study.qois import outlet_states

    b = zone_result["build"]
    gas = zone_result["gas"]
    gas_out = None
    if gas["outlet"] is not None:
        gas_out = gas["outlet"]["flow_mol_s"]
    gas_carried = None
    if gas["carried"] is not None:
        gas_carried = gas["carried"]["flow_mol_s"]
    P_Pa = None if b.P is None else float(b.P)
    return outlet_states(zone_result["solution"].ys[-1], b.N, b.spec.gas, P_Pa, gas_out,
                         gas_carried)


def reference(study, log=print) -> dict:
    """
    Run the production cycle of the input (with adopted.yaml over it), the reference of
    the study: its last pass gives the inputs frozen in the zone runs, and the a priori
    analysis is made on it. Writes a_priori.json, a_priori.csv and reference.json.

    Args:
        study (Study): The study.
        log (callable): Receives the a priori table.

    Returns:
        dict: Content of reference.json (run_dir, passes, converged, pyMBTSA, date).
    """
    import pandas as pd

    from pyMBTSA.convergence_study import a_priori
    from pyMBTSA.convergence_study.plan import library_version, zone_case
    from pyMBTSA.cycle.pipeline import Pipeline

    d = zone_case(study, "cycle", {})
    d["numerics"]["save_figures"] = False
    result = Pipeline(d).run(out_dir=study.file("reference"))

    numbers = a_priori.cycle_numbers(result, d)
    study.write_json("a_priori.json", numbers)
    a_priori.table(numbers).to_csv(study.file("a_priori.csv"))

    ref = dict(run_dir=result.run_dir, passes=result.passes, converged=result.converged,
               pyMBTSA=library_version()[0], date=datetime.now().isoformat(timespec="seconds"))
    study.write_json("reference.json", ref)

    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        log(a_priori.table(numbers).to_string())
    return ref
