# Tracking

A tracker follows a run as it happens. `Pipeline.run` and `Pipeline.run_zone` call its hooks at the start, after each zone and each pass, and at the end.

```python
from pyMBTSA.tracking import Tracker, ClearMLTracker
```

## Tracker

| Name | Description |
|---|---|
| [`Tracker`](generated/pyMBTSA.tracking.Tracker.md) | Hooks called during a run |
| [`Tracker.start(...)`](generated/pyMBTSA.tracking.Tracker.start.md) | Called before the first zone |
| [`Tracker.zone_done(...)`](generated/pyMBTSA.tracking.Tracker.zone_done.md) | Called after each zone of each pass |
| [`Tracker.pass_done(...)`](generated/pyMBTSA.tracking.Tracker.pass_done.md) | Called after each pass |
| [`Tracker.finish(...)`](generated/pyMBTSA.tracking.Tracker.finish.md) | Called at the end of the run |
| [`Tracker.fail(...)`](generated/pyMBTSA.tracking.Tracker.fail.md) | Called when the run stops with an error |

## ClearML

| Name | Description |
|---|---|
| [`ClearMLTracker`](generated/pyMBTSA.tracking.clearml.ClearMLTracker.md) | Sends a run to a ClearML task |
| [`ClearMLTracker.close(...)`](generated/pyMBTSA.tracking.clearml.ClearMLTracker.close.md) | Closes the task |
