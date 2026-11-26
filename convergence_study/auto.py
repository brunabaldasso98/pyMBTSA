"""
Run the whole procedure, step after step, with the decisions taken by decide.py.
"""
import os
import subprocess
import sys

from pyMBTSA.convergence_study import decide, report
from pyMBTSA.convergence_study.plan import adopted_N, library_version, runs_of
from pyMBTSA.convergence_study.runner import environment, run_all


ORDER = ("integrator", "scheme", "loop_gain", "mesh", "tolerance", "cycle", "sensitivity",
         "sensitivity_mesh")

OVERVIEW_TASK = "overview"

CYCLE_STEPS = ("cycle", "sensitivity", "sensitivity_mesh")


class Controller:
    """
    Where the procedure reports: the log and, if asked, the ClearML task "overview" in
    <root>/<case_folder>/convergence_study.

    Under a clearml-agent the overview is the current task; otherwise an existing
    overview task of the project is reused (the procedure resumes), or one is created.

    Args:
        study (Study): The study.
        clearml (bool): Also report to the ClearML overview task.
        log (callable): Receives the messages.

    Attributes:
        study (Study): The study.
        log (callable): Receives the messages.
        task (clearml.Task | None): The overview task.
        is_current_task (bool): The task is the one the agent runs.
    """

    def __init__(self, study, clearml: bool, log=print):
        self.study = study
        self.log = log
        self.task = None
        self.is_current_task = False

        if clearml:
            from clearml import Task

            project = study.project("").rstrip("/")

            current = Task.current_task()
            if current is not None:
                self.task = current
                self.is_current_task = True
            else:
                found = Task.get_tasks(project_name=project, task_name=f"^{OVERVIEW_TASK}$")
                if found:
                    self.task = found[0]
                else:
                    self.task = Task.create(project_name=project, task_name=OVERVIEW_TASK,
                                            task_type=Task.TaskTypes.controller)

            self.task.mark_started(force=True)
            log(f"controller: {self.task.get_output_log_web_page()}")

    def text(self, message):
        """
        Write a line to the log and to the ClearML console.

        Args:
            message (str): The line.
        """
        self.log(message)
        if self.task and not self.is_current_task:
            self.task.get_logger().report_text(message)

    def table(self, title, df):
        """
        Show a table in ClearML; nothing without ClearML or with an empty table.

        Args:
            title (str): Title of the table.
            df (pandas.DataFrame | None): The table.
        """
        if self.task and df is not None and len(df):
            self.task.get_logger().report_table(title, "table", iteration=0, table_plot=df)

    def progress(self, steps_done):
        """
        Set the ClearML progress: steps done over the number of steps.

        Args:
            steps_done (int): Steps done.
        """
        if self.task:
            self.task.set_progress(int(100 * steps_done / len(ORDER)))

    def done(self, finished: bool):
        """
        Close the ClearML task: completed when the procedure reached the end, stopped
        otherwise.

        Args:
            finished (bool): The procedure reached the end.
        """
        if not self.task:
            return
        if finished:
            self.task.mark_completed()
        else:
            self.task.mark_stopped()


def check_reference_converged(study, reference):
    """
    Stop the study when the reference cycle did not reach the cyclic steady state: the
    zones would be verified with inputs that are not those of the cycle.

    Args:
        study (Study): The study.
        reference (dict): Content of reference.json (passes, converged).

    Raises:
        RuntimeError: Not converged, and the protocol sets reference.must_converge.
    """
    if reference["converged"]:
        return
    if not study.protocol["reference"]["must_converge"]:
        return
    raise RuntimeError(
        f"{study.case}: the reference cycle did not converge in {reference['passes']} passes "
        f"(numerics.n_cycles, numerics.tear of the input). The zones would be verified with "
        f"inputs that are not those of the cyclic steady state. Change the input, delete "
        f"{study.file('reference.json')} and run again (reference.must_converge: false in "
        f"the protocol accepts it, as in the smoke test).")


def run_reference(study):
    """
    Run the reference cycle in a process of its own (the `reference` command), unless
    reference.json already exists.

    A process of its own so that, on CPU, it is pinned to one core like the runs. Output
    goes to reference.log.

    Args:
        study (Study): The study.

    Raises:
        RuntimeError: The reference cycle failed.
    """
    if study.read_json("reference.json"):
        return

    command = [sys.executable, "-m", "pyMBTSA.convergence_study", "reference",
               "--input", study.input,
               "--out", os.path.dirname(study.path),
               "--protocol", study.file("protocol.yaml"),
               "--project-root", study.project_root]

    measurement = study.protocol["measurement"]
    process_environment = environment(measurement["device"], study.file("cache"),
                                      measurement.get("gpu", "auto"))

    with open(study.file("reference.log"), "w") as log_file:
        result = subprocess.run(command, env=process_environment,
                                stdout=log_file, stderr=subprocess.STDOUT)

    if result.returncode != 0 or not study.read_json("reference.json"):
        raise RuntimeError(f"the reference cycle failed: see {study.file('reference.log')}")


def a_priori_summary(numbers) -> str:
    """
    One line of the a priori analysis of a zone, for the log.

    Args:
        numbers (dict): A priori numbers of the zone (a_priori.json).

    Returns:
        str: e.g. "adsorption: Pe 791, max PeΔ 43 (N 407 for PeΔ 2), Da(CO2) 15;
            thinnest layer dispersion (Pe) 2.2 mm at z0 -> expected tanh bi".
    """
    expect = numbers.get("expect") or {}
    if "Pe_bed" not in numbers:
        return f"{numbers['zone']}: thermal zone, expected uniform"

    text = (f"{numbers['zone']}: Pe {numbers['Pe_bed']:.3g}, "
            f"max PeΔ {numbers['Pe_mesh_max']:.2g} (N {numbers['N_uniform_Pe_mesh_2']} "
            f"for PeΔ 2), Da(CO2) {numbers['Da']['CO2']:.3g}")

    layers = expect.get("layers") or []
    thinnest = [l for l in layers if l["layer"] == expect.get("limiting")]
    if thinnest:
        layer = thinnest[0]
        text += f"; thinnest layer {layer['layer']} {layer['width_mm']:.2g} mm at {layer['end']}"
    text += f" -> expected {expected_mesh(expect)}"
    return text


def expected_mesh(expect) -> str:
    """
    Mesh the a priori analysis expects.

    Args:
        expect (dict): Output of a_priori.expectations.

    Returns:
        str: "uniform" or "tanh <side>".
    """
    if expect.get("side"):
        return f"tanh {expect['side']}"
    return "uniform"


def adopted_mesh(numerics) -> str:
    """
    Mesh of an adopt decision.

    Args:
        numerics (dict): Adopted numerics.

    Returns:
        str: "uniform" or "tanh <side>".
    """
    if numerics.get("mesh") == "nonuniform":
        return f"tanh {numerics.get('mesh_side')}"
    return "uniform"


def add_a_priori_to_mesh(study, decisions):
    """
    Append to each mesh decision what the a priori analysis expected, and whether the
    adopted mesh agrees, e.g. "...; a priori: tanh bi (dispersion (Pe) 2.2 mm at z0),
    as adopted".

    Args:
        study (Study): The study.
        decisions (dict): {zone: decision} of the mesh step, changed in place.
    """
    numbers = study.a_priori()
    for zone, decision in decisions.items():
        expect = (numbers.get(zone) or {}).get("expect")
        if not expect:
            continue

        note = f"a priori: {expected_mesh(expect)}"
        layers = [l for l in expect.get("layers") or [] if l["layer"] == expect.get("limiting")]
        if layers:
            note += f" ({layers[0]['layer']} {layers[0]['width_mm']:.2g} mm at {layers[0]['end']})"

        if "adopt" in decision:
            if adopted_mesh(decision["adopt"]) == expected_mesh(expect):
                note += ", as adopted"
            else:
                note += f", adopted {adopted_mesh(decision['adopt'])}"

        key = "stop" if "stop" in decision else "why"
        decision[key] = f"{decision[key]}; {note}"


def already_adopted(study, zone, step, values) -> bool:
    """
    Whether the last decision recorded for this zone and step has these same values, so
    that running again does not add the same entry to the history.

    Args:
        study (Study): The study.
        zone (str): Zone, e.g. "adsorption".
        step (str): Step, e.g. "mesh".
        values (dict): What would be adopted, e.g. {"N": 400}.

    Returns:
        bool
    """
    history = study.adopted().get("history", [])

    for entry in reversed(history):
        if entry["zone"] == zone and entry["step"] == step:
            return entry["values"] == values
    return False


def decide_step(study, step, table, extra):
    """
    Apply the rule of decide.py for the step.

    Args:
        study (Study): The study.
        step (str): The step.
        table (pandas.DataFrame): Table of the step (report.step_report).
        extra (pandas.DataFrame | None): Second table of the step (mesh: the status of
            each run; cycle: the iteration error).

    Returns:
        dict: {zone: decision}. A decision has "why" and one of "adopt" (what to adopt),
            "stop" (why to stop), "extend" (finer mesh levels to add; mesh step only),
            "refine" ({zone: N} doubled; cycle step only). {} for the sensitivity step.
    """
    protocol = study.protocol

    if step == "integrator":
        return decide.integrator(table, protocol)

    if step == "scheme":
        return decide.scheme(table, protocol)

    if step == "mesh":
        return decide.mesh(table, protocol, extra)

    if step == "tolerance":
        return decide.tolerance(table, protocol, study.d)

    if step == "cycle":
        return decide.cycle(table, extra, N=adopted_N(study),
                            N_max=protocol["zone"]["mesh"].get("N_max"))

    if step == "sensitivity_mesh":
        return decide.sensitivity_mesh(table, protocol)

    if step == "loop_gain":
        return decide.loop_gain(table, protocol)

    return {}


def record_loop_factors(study, decisions):
    """
    Write loop_gain.json: the factor (1 - |G|) of the criteria of each zone in a water
    circuit (report.zone_criteria reads it in the mesh and tolerance steps).

    Args:
        study (Study): The study.
        decisions (dict): Decisions of the loop_gain step (decide.loop_gain).
    """
    factors = {}
    gains = {}
    for circuit, decision in decisions.items():
        for zone, factor in (decision.get("factors") or {}).items():
            factors[zone] = factor
        gains[circuit] = decision.get("why") or decision.get("stop")
    study.write_json("loop_gain.json", {"factors": factors, "circuits": gains})


def add_finer_mesh_levels(study, decisions, ctl):
    """
    Record in mesh_extra.json the finer mesh levels the decisions ask for.

    Args:
        study (Study): The study.
        decisions (dict): {zone: decision} of the step.
        ctl (Controller): The controller.

    Returns:
        bool: True when some zone asked for finer levels (the step must be planned again).
    """
    extend = {}
    for zone, decision in decisions.items():
        if "extend" in decision:
            extend[zone] = decision["extend"]

    if not extend:
        return False

    extra_levels = study.read_json("mesh_extra.json", {})
    for zone, new_levels in extend.items():
        old_levels = extra_levels.get(zone, [])
        extra_levels[zone] = sorted(set(old_levels) | set(new_levels))
        ctl.text(f"mesh {zone}: {decisions[zone]['why']}")
    study.write_json("mesh_extra.json", extra_levels)
    return True


def adopt_decisions(study, step, decisions, ctl):
    """
    Record in adopted.yaml what each zone adopted in this step.

    Args:
        study (Study): The study.
        step (str): The step.
        decisions (dict): {zone: decision} of the step.
        ctl (Controller): The controller.
    """
    for zone, decision in decisions.items():
        if "adopt" not in decision:
            continue

        ctl.text(f"{step} {zone}: adopt {decision['adopt']} ({decision['why']})")

        if zone == "cycle":
            continue

        if not already_adopted(study, zone, step, decision["adopt"]):
            study.adopt(zone, decision["adopt"], step, decision["why"])


def run_step(study, step, version, ctl, clearml, redo_failed, log):
    """
    Plan, run, report and decide one step. In the mesh step, when a zone asks for a finer
    level, the step is planned and run again with it, until no zone asks.

    Args:
        study (Study): The study.
        step (str): The step.
        version (dict): Library version, for the run hashes.
        ctl (Controller): The controller.
        clearml (bool): Send the runs and the report to ClearML.
        redo_failed (bool): Run again the runs that failed.
        log (callable): Receives the messages.

    Returns:
        dict: {zone: decision} of the step; {} when there is nothing to run.

    Raises:
        RuntimeError: No finished run found on disk after running the step.
    """
    while True:
        run_specs = runs_of(study, step, version=version)

        if step == "sensitivity" and len(run_specs) <= 1:
            ctl.text("sensitivity: no parameter in the protocol")
            return {}
        if step == "sensitivity_mesh" and not run_specs:
            ctl.text("sensitivity_mesh: no sensitivity case to check")
            return {}
        if step == "loop_gain" and not run_specs:
            ctl.text("loop_gain: no water circuit in the case")
            record_loop_factors(study, {})
            return {}

        ctl.text(f"── {step}: {len(run_specs)} runs")

        run_all(study, run_specs, clearml=clearml, redo_failed=redo_failed, log=log)

        table, extra = report.step_report(study, step, version=version)
        if table.empty:
            raise RuntimeError(f"{step}: no finished run found on disk for the "
                               f"{len(run_specs)} runs planned (same hash, same library "
                               f"version); see the run folders in {study.file('runs')}")

        decisions = decide_step(study, step, table, extra)
        if step == "mesh":
            add_a_priori_to_mesh(study, decisions)
        report.save(study, step, table, extra, decisions)

        ctl.table(step, table)
        if extra is not None:
            if step == "mesh":
                ctl.table("mesh: runs", extra)
            else:
                ctl.table(f"{step}: iteration error", extra)

        if clearml and len(table):
            from pyMBTSA.convergence_study.clearml import report_table
            if step in CYCLE_STEPS:
                project = study.project("cycle")
            else:
                project = study.project("zones")
            report_table(project, f"report__{step}", table)

        if step in ("sensitivity_mesh", "loop_gain"):
            for zone, decision in decisions.items():
                if "why" in decision:
                    ctl.text(f"{step} {zone}: {decision['why']}")
        if step == "loop_gain":
            record_loop_factors(study, decisions)

        if add_finer_mesh_levels(study, decisions, ctl):
            continue

        if "refine" in decisions.get("cycle", {}):
            decision = decisions["cycle"]
            ctl.text(f"cycle: {decision['why']} -> {decision['refine']}")
            for zone, n in decision["refine"].items():
                study.adopt(zone, {"N": n}, "cycle", decision["why"])
            continue

        return decisions


def auto(study, clearml=False, until=None, redo_failed=False, log=print) -> bool:
    """
    Run the procedure up to `until` or the first stop.

    Args:
        study (Study): The study.
        clearml (bool): Follow the study in ClearML.
        until (str, optional): Last step to do, one of ORDER; all of them when None.
        redo_failed (bool): Run again the runs that failed.
        log (callable): Receives the messages.

    Returns:
        bool: True when it got to `until` (or to the end) without a stop.

    Raises:
        ValueError: `until` is not a step.
        RuntimeError: The reference cycle failed or did not converge, or a step found no
            finished run.
    """
    import pandas as pd

    if until is not None and until not in ORDER:
        raise ValueError(f"until {until!r}: one of {ORDER}")

    version, _ = library_version()
    ctl = Controller(study, clearml, log)

    if version["modified"]:
        ctl.text(f"{study.case}: pyMBTSA {version['commit'][:8]} (modified)")
    else:
        ctl.text(f"{study.case}: pyMBTSA {version['commit'][:8]}")

    run_reference(study)
    reference = study.reference()
    ctl.text(f"reference: {reference['passes']} passes, converged {reference['converged']}")
    check_reference_converged(study, reference)

    a_priori = pd.read_csv(study.file("a_priori.csv"), index_col=0).reset_index()
    ctl.table("a priori", a_priori)

    for zone, numbers in study.a_priori().items():
        ctl.text("a priori " + a_priori_summary(numbers))

    measurement = study.protocol["measurement"]
    if measurement["device"] == "gpu":
        ctl.text(f"device: gpu ({measurement.get('gpu', 'auto')})")
    else:
        ctl.text("device: cpu (one thread, pinned to the idlest core)")

    mesh = study.protocol["zone"]["mesh"]
    ctl.text(f"mesh: N_min {mesh['N_min']}, {mesh['levels']} levels, up to N_max {mesh['N_max']}")

    for step_number, step in enumerate(ORDER, 1):
        decisions = run_step(study, step, version, ctl, clearml, redo_failed, log)

        adopt_decisions(study, step, decisions, ctl)
        ctl.progress(step_number)

        stops = {}
        for zone, decision in decisions.items():
            if "stop" in decision:
                stops[zone] = decision["stop"]

        if stops:
            for zone, why in stops.items():
                ctl.text(f"STOP at {step} {zone}: {why}")
            ctl.done(False)
            return False

        if step == until:
            ctl.text(f"stopped at {until}, as asked")
            ctl.done(False)
            return True

    ctl.text("procedure complete")
    ctl.done(True)
    return True
