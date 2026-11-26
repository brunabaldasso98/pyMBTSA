"""
Run a convergence study through a clearml-agent.
"""
import os
import shlex
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    sys.path = [path for path in sys.path if os.path.abspath(path or os.curdir) != HERE]

OVERVIEW_TASK = "overview"


def enqueue(queue, project, auto_arguments, pymbtsa_parent):
    """
    Put a study in a ClearML queue.

    Args:
        queue (str): Name of the queue the agent listens to.
        project (str): ClearML project of the overview
            (<root>/<case_folder>/convergence_study).
        auto_arguments (list[str]): Arguments of `auto`, with absolute paths.
        pymbtsa_parent (str): Folder above pyMBTSA on the machine of the agent.

    Returns:
        str: URL of the task.
    """
    from clearml import Task

    task = Task.create(project_name=project,
                       task_name=OVERVIEW_TASK,
                       task_type=Task.TaskTypes.controller,
                       script=os.path.abspath(__file__),
                       working_directory=pymbtsa_parent,
                       argparse_args=[("pymbtsa_parent", pymbtsa_parent),
                                      ("auto_arguments", shlex.join(auto_arguments))],
                       add_task_init_call=False,
                       force_single_script_file=True,
                       detect_repository=False)
    Task.enqueue(task, queue_name=queue)
    return task.get_output_log_web_page()


def entry():
    """
    Entry point run by the agent: open the overview task, then run `auto` of the local
    pyMBTSA with the arguments the task carries.

    Returns:
        int: Exit code of `auto`.
    """
    from clearml import Task

    Task._report_subprocess_enabled = False

    task = Task.init(project_name="pyMBTSA", task_name=OVERVIEW_TASK,
                     task_type=Task.TaskTypes.controller, reuse_last_task_id=False,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False)

    parameters = {"pymbtsa_parent": "", "auto_arguments": ""}
    task.connect(parameters, name="Args")
    pymbtsa_parent = parameters["pymbtsa_parent"]
    auto_arguments = shlex.split(parameters["auto_arguments"])

    sys.path.insert(0, pymbtsa_parent)
    paths = [pymbtsa_parent]
    for path in (os.environ.get("PYTHONPATH") or "").split(os.pathsep):
        if path and os.path.abspath(path) != HERE:
            paths.append(path)
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    os.chdir(pymbtsa_parent)

    from pyMBTSA.convergence_study.__main__ import main
    return main(["auto", *auto_arguments])


if __name__ == "__main__":
    sys.exit(entry())
