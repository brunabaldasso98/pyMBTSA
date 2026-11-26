"""
Report the runs of a convergence study to ClearML.
"""
import json
import os

from pyMBTSA.convergence_study.plan import write_json


FILES = ("metrics.json", "config.json", "parameters.json", "run.log", "solution.npz")

FILES_OF_STOPPED_RUN = ("metrics.json", "config.json", "run.log")

RUN_NUMBERS = ("duration_s", "steps", "accepted_steps", "rejected_steps", "t_end_s",
               "t_ceiling_s", "t_res_s", "N", "passes", "converged")

ENVIRONMENT_KEYS = ("status", "start", "end", "jax", "run_dir")

SINGLE_VALUE_GROUPS = ("qois", "zone_metrics", "zone_qois", "physicality", "balance",
                       "timing")

SHORT_LIST_LENGTH = 10

ERROR_REASON_LENGTH = 500

RESOURCE_MONITORING = dict(
    report_frequency_sec=10.0,
    first_report_sec=5.0,
    wait_for_first_iteration_to_start_sec=1.0,
    max_wait_for_first_iteration_to_start_sec=1.0,
)


def task_name(spec):
    """
    Name of the task of a run.

    Args:
        spec (dict): Spec of the run (config.json).

    Returns:
        str: <step>__<run id>.
    """
    return f"{spec['step']}__{spec['id']}"


def run_configuration(spec):
    """
    Spec of a run as it goes to ClearML: everything but the input ("d"), which is sent
    apart as the "input" configuration.

    Args:
        spec (dict): Spec of the run.

    Returns:
        dict: The spec without "d".
    """
    configuration = {}
    for key, value in spec.items():
        if key == "d":
            continue
        configuration[key] = value
    return configuration


def read_json(path):
    """
    Read a JSON file.

    Args:
        path (str): The file.

    Returns:
        dict: Its content.
    """
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def clearml_file(path):
    """
    Path of clearml.json, the file of a run directory with its ClearML task id and URL.

    Args:
        path (str): The run directory.

    Returns:
        str: The path.
    """
    return os.path.join(path, "clearml.json")


def run_tags(spec, metrics):
    """
    Tags of the task of a run.

    Args:
        spec (dict): Spec of the run, with "pyMBTSA" (the library version).
        metrics (dict): Metrics of the run, with "status".

    Returns:
        list[str]: Step, zone, case, status, "pyMBTSA:<commit>" and, when the code had
            uncommitted changes, "pyMBTSA-modified".
    """
    version = spec["pyMBTSA"]
    tags = [spec["step"], spec["zone"], spec["case"], metrics["status"],
            "pyMBTSA:" + version["commit"][:8]]
    if version["modified"]:
        tags.append("pyMBTSA-modified")
    return tags


def upload_files(task, path, names):
    """
    Upload the files of a run directory that exist as artifacts of its task.

    Args:
        task (clearml.Task): The task.
        path (str): The run directory.
        names (tuple[str]): File names.
    """
    for name in names:
        file_path = os.path.join(path, name)
        if os.path.isfile(file_path):
            task.upload_artifact(name, artifact_object=file_path, wait_on_upload=True)


def open_task(spec, path=None):
    """
    Open the ClearML task of a run, before the run starts.

    With `path`, the task id is written at once in <path>/clearml.json ("sent": false),
    so that the parent process can close the task when the run is stopped before it sends
    its results (measurement.max_run_time_min).

    Args:
        spec (dict): Spec of the run (config.json).
        path (str, optional): The run directory.

    Returns:
        clearml.Task: The task.
    """
    from clearml import Task

    Task._report_subprocess_enabled = False

    task = Task.init(project_name=spec["project"],
                     task_name=task_name(spec),
                     task_type=Task.TaskTypes.testing,
                     reuse_last_task_id=False,
                     auto_connect_frameworks=False,
                     auto_connect_arg_parser=False,
                     auto_resource_monitoring=RESOURCE_MONITORING)
    task.connect_configuration(run_configuration(spec), name="run")

    if path is not None:
        info = {"task_id": task.id, "url": task.get_output_log_web_page(), "sent": False}
        write_json(clearml_file(path), info)
    return task


def is_sent(path):
    """
    Whether the run in `path` was sent to ClearML.

    Args:
        path (str): The run directory.

    Returns:
        bool: "sent" of clearml.json; False without the file, True when the file has no
            "sent" key.
    """
    file_path = clearml_file(path)
    if not os.path.isfile(file_path):
        return False
    info = read_json(file_path)
    return bool(info.get("sent", True))


def close_stopped(path, reason):
    """
    Close the task of a run stopped by the time limit: failed, with the reason, the tags
    "failed" and "timeout", and the files the run left on disk.

    Args:
        path (str): The run directory.
        reason (str): Why the run was stopped (status reason of the task).

    Returns:
        str: URL of the task, or "" when the run had no task.
    """
    from clearml import Task

    file_path = clearml_file(path)
    if not os.path.isfile(file_path):
        return ""
    info = read_json(file_path)
    task = Task.get_task(task_id=info["task_id"])

    task.add_tags(["failed", "timeout"])
    upload_files(task, path, FILES_OF_STOPPED_RUN)
    task.mark_failed(status_reason=reason, force=True)

    info["sent"] = True
    write_json(file_path, info)
    return info["url"]


def single_values(logger, prefix, values):
    """
    Report every number of a nested dict as a single value, named by its path.

    Args:
        logger (clearml.Logger): Logger of the task.
        prefix (str): Name of the group, e.g. "qois".
        values (dict | None): The dict; nested dicts give "<prefix>/<key>/<key>", short
            lists of numbers "<prefix>/<key>/<index>"; booleans, texts and other lists are
            skipped.
    """
    for key, value in (values or {}).items():
        name = f"{prefix}/{key}"
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            logger.report_single_value(name, float(value))
        elif isinstance(value, dict):
            single_values(logger, name, value)
        elif is_short_number_list(value):
            elements = {}
            for index, element in enumerate(value):
                elements[str(index)] = element
            single_values(logger, name, elements)


def is_short_number_list(value):
    """
    Whether a value is a list or tuple of up to SHORT_LIST_LENGTH numbers (no booleans).

    Args:
        value: The value.

    Returns:
        bool
    """
    if not isinstance(value, (list, tuple)) or len(value) > SHORT_LIST_LENGTH:
        return False
    for element in value:
        if isinstance(element, bool) or not isinstance(element, (int, float)):
            return False
    return True


def run_numbers(metrics):
    """
    Integration numbers of a run: wall time, steps, time reached, its ceiling, residence
    time, N; in a cycle run the passes and whether it converged (1 or 0).

    Args:
        metrics (dict): Metrics of the run.

    Returns:
        dict: {name: number}.
    """
    numbers = {}
    for key in RUN_NUMBERS:
        value = metrics.get(key)
        if isinstance(value, bool):
            numbers[key] = float(value)
        elif isinstance(value, (int, float)):
            numbers[key] = value
    return numbers


def environment(metrics):
    """
    Where and when a run was made: status, start and end, JAX version and devices.

    Args:
        metrics (dict): Metrics of the run.

    Returns:
        dict: The ENVIRONMENT_KEYS entries present in `metrics`.
    """
    info = {}
    for key in ENVIRONMENT_KEYS:
        if key in metrics:
            info[key] = metrics[key]
    return info


def a_priori_numbers(metrics):
    """
    A priori numbers of a run, without the steepest steps and the expected mesh.

    Args:
        metrics (dict): Metrics of the run.

    Returns:
        dict: {name: value}.
    """
    a_priori = metrics.get("a_priori") or {}
    numbers = {}
    for key, value in a_priori.items():
        if key in ("steps", "expect"):
            continue
        numbers[key] = value
    return numbers


def report_history(logger, metrics):
    """
    Report the history of the cycle as scalars, one point per pass.

    Args:
        logger (clearml.Logger): Logger of the task.
        metrics (dict): Metrics of the run, with "history": [{"metrics": {...}}, ...].
    """
    history = metrics.get("history") or []
    for iteration, cycle_pass in enumerate(history, start=1):
        for name, value in cycle_pass["metrics"].items():
            logger.report_scalar("cycle", name, iteration=iteration, value=float(value))


def connect_parameters(task, path):
    """
    Connect the input and the values the zone ran with as configurations of the task.

    Args:
        task (clearml.Task): The task.
        path (str): The run directory; nothing is done without its parameters.json.
    """
    file_path = os.path.join(path, "parameters.json")
    if not os.path.isfile(file_path):
        return
    parameters = read_json(file_path)
    task.connect_configuration(parameters["input"], name="input")
    if "zone" in parameters:
        task.connect_configuration(parameters["zone"], name="zone")


def send(task, path, spec, metrics):
    """
    Report a finished run to its task, and write clearml.json with "sent": true.

    Args:
        task (clearml.Task): The task (open_task, or Task.create in send_later).
        path (str): The run directory.
        spec (dict): Spec of the run.
        metrics (dict): Metrics of the run (metrics.json).

    Returns:
        str: URL of the task.
    """
    task.add_tags(run_tags(spec, metrics))

    logger = task.get_logger()
    for group in SINGLE_VALUE_GROUPS:
        single_values(logger, group, metrics.get(group))
    single_values(logger, "a_priori", a_priori_numbers(metrics))
    single_values(logger, "run", run_numbers(metrics))
    report_history(logger, metrics)

    connect_parameters(task, path)
    task.connect_configuration(environment(metrics), name="environment")
    upload_files(task, path, FILES)

    url = task.get_output_log_web_page()
    if metrics["status"] == "failed":
        error = metrics.get("error") or ""
        task.mark_failed(status_reason=error[-ERROR_REASON_LENGTH:])

    write_json(clearml_file(path), {"task_id": task.id, "url": url, "sent": True})
    return url


def send_later(path):
    """
    Send a run already on disk (it ran without ClearML) to a new task.

    Args:
        path (str): The run directory, with config.json and metrics.json.

    Returns:
        str: URL of the task.
    """
    from clearml import Task

    spec = read_json(os.path.join(path, "config.json"))
    metrics = read_json(os.path.join(path, "metrics.json"))

    task = Task.create(project_name=spec["project"],
                       task_name=task_name(spec),
                       task_type=Task.TaskTypes.testing)
    task.mark_started(force=True)
    task.connect_configuration(run_configuration(spec), name="run")

    url = send(task, path, spec, metrics)
    if metrics["status"] != "failed":
        task.mark_completed()
    return url


def report_table(project, name, table, comment=""):
    """
    Send the report of a step as a task of type "qc" with one table.

    Args:
        project (str): ClearML project.
        name (str): Name of the task and of the table.
        table (pandas.DataFrame): The table.
        comment (str): Description of the task.

    Returns:
        str: URL of the task.
    """
    from clearml import Task

    task = Task.create(project_name=project, task_name=name, task_type=Task.TaskTypes.qc)
    task.mark_started(force=True)
    if comment:
        task.set_comment(comment)
    task.get_logger().report_table(name, "summary", iteration=0, table_plot=table)
    task.mark_completed()
    return task.get_output_log_web_page()
