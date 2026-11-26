# Following a run in ClearML

A run of the cycle, or of one zone, can be followed live in [ClearML](https://clear.ml). The
input file, the solid in and out of each zone, the metrics of each pass and the final
figures go to a ClearML task. ClearML is optional: a run without it writes only the
results folder. A task helps in the situations below:

| Use | How |
|---|---|
| Following a long run | Progress, metrics and tear changes per pass, live in the browser |
| Comparing runs | *Compare* puts the `numerics` and operation keys of several tasks side by side with their metrics |
| Keeping every run | Each task holds its input file, figures and results folder |
| Knowing what code ran | In the convergence study, each task is tagged with the commit of `pyMBTSA` |
| Finding what failed | A run that stops is marked as failed, with the error |
| Running on another machine | `enqueue` sends the convergence study to a `clearml-agent` |
| Sharing | A task is opened by anyone in the workspace, by its link |

<div class="grid cards" markdown>

-   :material-cog-outline:{ .lg .middle } **[Set up](#setup)**

    ---

    Install the extra and save the credentials once.

-   :material-play-circle-outline:{ .lg .middle } **[Track a run](#run)**

    ---

    Pass a tracker to the cycle or to one zone.

-   :material-view-dashboard-outline:{ .lg .middle } **[Read the task](#task)**

    ---

    What each section of the task receives.

</div>

## 1 · Set up { #setup }

ClearML is an optional extra, configured once per machine. The command `clearml-init` asks
for the credentials of the ClearML server, created in its web page under
*Settings → Workspace*, and saves them in `~/clearml.conf`:

```bash
pip install -e ".[clearml]"
clearml-init
```

## 2 · Track a run { #run }

A tracker is passed to `run` or to `run_zone`:

=== "A cycle"

    ```python
    from pyMBTSA import Pipeline
    from pyMBTSA.tracking import ClearMLTracker

    tracker = ClearMLTracker("MBTSA", "mondino2022_activated_carbon")
    result = Pipeline("inputs/mondino2022_activated_carbon.yaml").run(tracker=tracker)
    tracker.close()
    ```

    The task stays open at the end of the run, so more can be added to it through
    `tracker.task` before `tracker.close` closes it.

=== "One zone"

    ```python
    case = Pipeline("inputs/mondino2022_activated_carbon.yaml")
    b, sol = case.run_zone("adsorption", tracker=ClearMLTracker("MBTSA", "adsorption"))
    ```

The tracker is created with the arguments below:

| Argument of `ClearMLTracker` | Meaning |
|---|---|
| `project` | ClearML project of the task |
| `name` | Name of the task |
| `task` | A task already open, in place of `project` and `name` |

??? tip "Without a server"

    Without access to a server, the run is tracked offline:

    ```bash
    CLEARML_OFFLINE_MODE=1 python run.py
    ```

    The task is saved locally, in the folder printed at the end, and is sent later with
    `Task.import_offline_session`:

    ```python
    from clearml import Task
    Task.import_offline_session("path/to/offline/session.zip")
    ```

## 3 · Read the task { #task }

Each section of the task receives part of the run, and a run that stops with an error is
marked as failed, with the error as the reason:

| Section of the task | Content |
|---|---|
| Configuration | The input file as `input`, and its `numerics`, `model` and operation blocks as parameters |
| Plots, `zones` | Table with the solid in and out of each zone of each pass |
| Scalars, `zone <name>` | Solid temperature and CO₂ loading leaving the zone, time of the zone, per pass |
| Scalars, `cycle` | Cycle metrics, per pass |
| Scalars, `tear change / tolerance` | Change of each tear stream over its tolerance, per pass |
| Scalars, `cost` | Time of each pass |
| Single values | Final cycle metrics, number of passes, `converged` |
| Debug samples, `figures` | The figures of the results folder |
| Artifacts, `results` | The results folder |
| Progress | Zones run over zones planned |

## In the convergence study { #study }

The commands of the convergence study send their runs to ClearML, organized under
`pyMBTSA` as the root of the project, or the value of `--project-root`:

```bash
python -m pyMBTSA.convergence_study auto --input inputs/mondino2022_activated_carbon.yaml --clearml
```

=== "Commands"

    | Command | Meaning |
    |---|---|
    | `auto --clearml` | Each run of the study is a task |
    | `run --clearml` | The same, for one step |
    | `report --clearml` | The table of a step as a task |
    | `send --step <step>` | Sends runs done without `--clearml` |
    | `enqueue --queue <queue>` | Puts the whole study in a ClearML queue, run by a `clearml-agent` |

=== "Organization"

    | Where | Value |
    |---|---|
    | Project | `<root>/<case>/convergence_study/<zone>` |
    | Task | `<step>__<run id>` |
    | Tags | Step, zone, case, status and commit of `pyMBTSA` |

## Another tracker { #tracker }

The class [`ClearMLTracker`](../reference/api/tracking.md) is a subclass of `Tracker`, and any
other service is followed in the same way, by a subclass that defines the methods it needs:

=== "Example"

    ```python
    from pyMBTSA.tracking import Tracker

    class PrintTracker(Tracker):
        def zone_done(self, k, zone, out):
            print(f"pass {k}: {zone} done")

        def pass_done(self, entry):
            print(f"pass {entry['cycle']}: {entry['time_s']:.0f} s")

    Pipeline("inputs/mondino2022_activated_carbon.yaml").run(tracker=PrintTracker())
    ```

=== "Methods"

    | Method | Called |
    |---|---|
    | `start(d, run_dir, zones, n_passes)` | Before the first zone |
    | `zone_done(k, zone, out)` | After each zone of each pass |
    | `pass_done(entry)` | After each pass, with its entry of `CycleResult.history` |
    | `finish(result)` | At the end, with the `CycleResult`, or `None` for one zone |
    | `fail(error)` | When the run stops with an error |
