"""
Command line of the convergence study (see convergence_study/__init__.py).
"""
import argparse
import os
import subprocess
import sys

import yaml


STEPS = ("integrator", "scheme", "loop_gain", "mesh", "tolerance", "cycle", "sensitivity",
         "sensitivity_mesh")

STUDY_COMMANDS = ("reference", "plan", "run", "report", "adopt", "send", "auto", "enqueue")


def build_study(args):
    """
    Build the study: the case, the protocol (default + YAML files) and the results folder.

    Args:
        args (argparse.Namespace): Command line arguments (--input, --out, --protocol,
            --project-root).

    Returns:
        Study: The study.
    """
    from pyMBTSA.convergence_study import protocol
    from pyMBTSA.convergence_study.plan import Study

    merged_protocol = protocol.load(args.protocol)

    study = Study(args.input, args.out, merged_protocol, project_root=args.project_root)
    return study


def restart_pinned_to_one_core(study):
    """
    Run this same command again, pinned to one CPU core with one XLA thread.

    Only when the protocol says device: cpu. The new process has CONVERGENCE_STUDY_CORE
    set, so it does not restart itself. This process waits for it and exits with its code.

    Args:
        study (Study): The study (device and cache folder).
    """
    device = study.protocol["measurement"]["device"]
    already_pinned = os.environ.get("CONVERGENCE_STUDY_CORE")

    if device != "cpu" or already_pinned:
        return

    from pyMBTSA.convergence_study.runner import environment

    pinned_environment = environment("cpu", study.file("cache"))

    same_command = [sys.executable, "-m", "pyMBTSA.convergence_study", *sys.argv[1:]]
    result = subprocess.run(same_command, env=pinned_environment)
    sys.exit(result.returncode)


def stop_if_code_modified(allow_modified):
    """
    Exit when pyMBTSA has uncommitted changes, unless --allow-modified was given.

    Each run records the library version (commit + hash of the diff), so a result can be
    traced back to the code that made it.

    Args:
        allow_modified (bool): Run anyway with uncommitted changes.

    Returns:
        dict: Library version (plan.library_version), passed on to the runs.
    """
    from pyMBTSA.convergence_study.plan import library_version

    version, _ = library_version()
    if version["modified"] and not allow_modified:
        sys.exit("pyMBTSA has uncommitted changes: commit, or --allow-modified")
    return version


def build_parser():
    """
    Build the command line parser, one sub-command per command.

    Returns:
        argparse.ArgumentParser: The parser.
    """
    parser = argparse.ArgumentParser(prog="python -m pyMBTSA.convergence_study")
    commands = parser.add_subparsers(dest="cmd", required=True)

    for name in STUDY_COMMANDS:
        command = commands.add_parser(name)

        command.add_argument("--input", required=True, help="inputs/<case>.yaml")
        command.add_argument("--out", help="folder of the studies (default pyMBTSA/results/"
                                           "convergence_study, not versioned)")
        command.add_argument("--protocol", nargs="*", default=[],
                             help="YAML file(s) over convergence_study/protocol.py DEFAULT, in order")
        command.add_argument("--project-root", help="ClearML projects: <root>/<case>/convergence_study/"
                                                    "<zone> (default: the protocol's, MBTSA)")

        if name == "auto":
            command.add_argument("--until", choices=STEPS, help="stop after this step")
            command.add_argument("--clearml", action="store_true")
            command.add_argument("--redo-failed", action="store_true")
            command.add_argument("--allow-modified", action="store_true",
                                 help="run with uncommitted changes in pyMBTSA (the diff is hashed)")

        if name == "enqueue":
            command.add_argument("--queue", required=True, help="the ClearML queue of the agent")
            command.add_argument("--until", choices=STEPS, help="stop after this step")
            command.add_argument("--redo-failed", action="store_true")
            command.add_argument("--allow-modified", action="store_true",
                                 help="run with uncommitted changes in pyMBTSA (the diff is hashed)")

        if name in ("plan", "run", "report", "adopt", "send"):
            command.add_argument("--step", required=True, choices=STEPS)
            command.add_argument("--zone", nargs="+", help="default: every zone of the case")

        if name == "run":
            command.add_argument("--clearml", action="store_true")
            command.add_argument("--redo-failed", action="store_true")
            command.add_argument("--allow-modified", action="store_true",
                                 help="run with uncommitted changes in pyMBTSA (the diff is hashed)")

        if name == "report":
            command.add_argument("--clearml", action="store_true",
                                 help="also as a ClearML summary task")

        if name == "adopt":
            command.add_argument("values", nargs="+", help="key=value (YAML values), e.g. N=400")
            command.add_argument("--note", default="")

    child = commands.add_parser("_child")
    child.add_argument("path")

    return parser


def command_child(args):
    """
    Run one configuration (internal: started by runner.run_all, one process per run).

    Args:
        args (argparse.Namespace): Command line arguments (path: the run folder, with
            its config.json).
    """
    from pyMBTSA.convergence_study.runner import child
    return child(args.path)


def command_reference(args):
    """
    Run the reference cycle, the one every zone run starts from.

    Args:
        args (argparse.Namespace): Command line arguments.

    Returns:
        int: 0.
    """
    study = build_study(args)

    restart_pinned_to_one_core(study)

    if os.environ.get("CONVERGENCE_STUDY_CORE"):
        core = int(os.environ["CONVERGENCE_STUDY_CORE"])
        os.sched_setaffinity(0, {core})

    import jax
    jax.config.update("jax_enable_x64", True)

    from pyMBTSA.utils import logs
    logs.setup()

    from pyMBTSA.convergence_study.runner import reference
    result = reference(study)

    print(f"reference: {result['run_dir']} ({result['passes']} passes, "
          f"converged {result['converged']})")
    return 0


def command_auto(args):
    """
    Run the whole procedure (auto.auto), each step starting from what the previous ones
    adopted.

    Args:
        args (argparse.Namespace): Command line arguments (--until, --clearml,
            --redo-failed, --allow-modified).

    Returns:
        int: 0 when it reached the end (or --until), 1 when a decision said stop.
    """
    study = build_study(args)
    stop_if_code_modified(args.allow_modified)

    from pyMBTSA.convergence_study.auto import auto
    finished = auto(study, clearml=args.clearml, until=args.until, redo_failed=args.redo_failed)

    if finished:
        return 0
    return 1


def command_enqueue(args):
    """
    Put the auto command, with ClearML, in a ClearML queue; a clearml-agent listening to
    it runs it on its machine (agent.py).

    Args:
        args (argparse.Namespace): Command line arguments (--queue, and those of auto).

    Returns:
        int: 0.
    """
    study = build_study(args)
    stop_if_code_modified(args.allow_modified)

    from pyMBTSA.convergence_study import agent

    auto_arguments = ["--input", os.path.abspath(args.input), "--clearml"]
    if args.protocol:
        auto_arguments += ["--protocol"] + [os.path.abspath(path) for path in args.protocol]
    if args.out:
        auto_arguments += ["--out", os.path.abspath(args.out)]
    if args.project_root:
        auto_arguments += ["--project-root", args.project_root]
    if args.until:
        auto_arguments += ["--until", args.until]
    if args.redo_failed:
        auto_arguments.append("--redo-failed")
    if args.allow_modified:
        auto_arguments.append("--allow-modified")

    pymbtsa_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    project = study.project("").rstrip("/")
    url = agent.enqueue(args.queue, project, auto_arguments, pymbtsa_parent)
    print(f"in the queue {args.queue}: {url}")
    return 0


def command_plan(args):
    """
    Print the runs of one step and the status of each, without running anything.

    Args:
        args (argparse.Namespace): Command line arguments (--step, --zone).

    Returns:
        int: 0.
    """
    study = build_study(args)

    from pyMBTSA.convergence_study.plan import run_dir, runs_of
    from pyMBTSA.convergence_study.runner import status

    run_specs = runs_of(study, args.step, args.zone)

    count_by_status = {}
    for spec in run_specs:
        folder = run_dir(study, spec)
        run_status = status(folder)["status"]
        count_by_status[run_status] = count_by_status.get(run_status, 0) + 1
        print(f"  {spec['zone']:12s} {run_status:15s} {spec['id']}")

    counts_text = []
    for run_status in sorted(count_by_status):
        counts_text.append(f"{run_status} {count_by_status[run_status]}")
    print(f"{len(run_specs)} runs: " + ", ".join(counts_text))
    return 0


def command_run(args):
    """
    Run the runs of one step that are not done yet, one process per run.

    Args:
        args (argparse.Namespace): Command line arguments (--step, --zone, --clearml,
            --redo-failed, --allow-modified).

    Returns:
        int: 0.
    """
    study = build_study(args)
    version = stop_if_code_modified(args.allow_modified)

    from pyMBTSA.convergence_study.plan import runs_of
    from pyMBTSA.convergence_study.runner import run_all

    run_specs = runs_of(study, args.step, args.zone, version)
    final_status = run_all(study, run_specs, clearml=args.clearml, redo_failed=args.redo_failed)

    statuses = list(final_status.values())
    count_by_status = {}
    for run_status in set(statuses):
        count_by_status[run_status] = statuses.count(run_status)
    print(count_by_status)
    return 0


def command_report(args):
    """
    Build the table of one step from the runs on disk, print it and save it in reports/.

    Args:
        args (argparse.Namespace): Command line arguments (--step, --zone, --clearml).

    Returns:
        int: 0.
    """
    study = build_study(args)

    import pandas as pd

    from pyMBTSA.convergence_study.report import save, step_report

    table, extra = step_report(study, args.step, args.zone)

    with pd.option_context("display.width", 220, "display.max_rows", 500,
                           "display.float_format", "{:.4g}".format):
        print(table.to_string(index=False))
        if extra is not None:
            if hasattr(extra, "to_string"):
                print(extra.to_string(index=False))
            else:
                print(extra)

    saved_in = save(study, args.step, table, extra)
    print("saved in", saved_in)

    if args.clearml and len(table):
        from pyMBTSA.convergence_study.clearml import report_table

        if args.zone and len(args.zone) == 1:
            project_zone = args.zone[0]
        elif args.step == "cycle":
            project_zone = "cycle"
        else:
            project_zone = "all"

        print(report_table(study.project(project_zone), f"report__{args.step}", table))
    return 0


def command_adopt(args):
    """
    Record a decision by hand in adopted.yaml, e.g. N=400 for the adsorption.

    Args:
        args (argparse.Namespace): Command line arguments (--step, --zone, values as
            key=value, --note).

    Returns:
        int: 0.
    """
    if not args.zone:
        sys.exit("adopt needs --zone")

    study = build_study(args)

    values = {}
    for key_value in args.values:
        key, value = key_value.split("=", 1)
        values[key] = yaml.safe_load(value)

    for zone in args.zone:
        study.adopt(zone, values, args.step, args.note)

    print(f"adopted for {args.zone}: {values}")
    return 0


def command_send(args):
    """
    Send to ClearML the finished runs of one step that were done without it.

    Args:
        args (argparse.Namespace): Command line arguments (--step, --zone).

    Returns:
        int: 0.
    """
    study = build_study(args)

    from pyMBTSA.convergence_study.clearml import is_sent, send_later
    from pyMBTSA.convergence_study.plan import run_dir, runs_of
    from pyMBTSA.convergence_study.runner import status

    for spec in runs_of(study, args.step, args.zone):
        folder = run_dir(study, spec)

        finished = status(folder)["status"] in ("ok", "failed", "not_applicable")
        already_sent = is_sent(folder)

        if finished and not already_sent:
            print(send_later(folder))
    return 0


COMMANDS = {
    "_child": command_child,
    "reference": command_reference,
    "auto": command_auto,
    "plan": command_plan,
    "run": command_run,
    "report": command_report,
    "adopt": command_adopt,
    "send": command_send,
    "enqueue": command_enqueue,
}


def main(argv=None):
    """
    Parse the command line and run the command.

    Args:
        argv (list[str], optional): Arguments; sys.argv[1:] when None.

    Returns:
        int: Exit code (0 = ok).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    from pyMBTSA.utils import logs
    logs.setup()

    run_command = COMMANDS[args.cmd]
    return run_command(args)


if __name__ == "__main__":
    sys.exit(main())
