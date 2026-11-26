# Plots

Figures and animations of the results. The functions need the extra `plots`, installed with `pip install -e ".[plots]"`.

```python
from pyMBTSA.plots import plot_cycle_profiles, animate_cycle
```

## Cycle

| Name | Description |
|---|---|
| [`plot_cycle_profiles(...)`](generated/pyMBTSA.plots.cycle_profiles.plot_cycle_profiles.md) | Draws the final profiles of every zone side by side, in the order of the solid |
| [`animate_cycle(...)`](generated/pyMBTSA.plots.animation.animate_cycle.md) | Animates every zone of the cycle in the layout of `plot_cycle_profiles` |
| [`plot_run(...)`](generated/pyMBTSA.plots.run.plot_run.md) | Draws the figures of a results folder into its `figures/` folder |

## One zone

| Name | Description |
|---|---|
| [`plot_zone_profiles(...)`](generated/pyMBTSA.plots.profiles.plot_zone_profiles.md) | Draws the profiles of one zone along its height, one panel per quantity |
| [`plot_zone_time(...)`](generated/pyMBTSA.plots.evolution.plot_zone_time.md) | Draws the two ends of one zone over time, one panel per quantity |
| [`animate_zone(...)`](generated/pyMBTSA.plots.animation.animate_zone.md) | Animates the profiles of one zone along its height, from its initial state to steady state |

## Passes, meshes and measurements

| Name | Description |
|---|---|
| [`plot_cycles(...)`](generated/pyMBTSA.plots.cycles.plot_cycles.md) | Draws the cycle metrics against the pass, one metric per panel |
| [`plot_mesh_study(...)`](generated/pyMBTSA.plots.mesh_study.plot_mesh_study.md) | Draws the result of `mesh_study`, one panel per quantity of interest |
| [`plot_comparison(...)`](generated/pyMBTSA.plots.comparison.plot_comparison.md) | Draws model values against measured values, one row per quantity |

## Profile tables

| Name | Description |
|---|---|
| [`cycle_profiles(...)`](generated/pyMBTSA.plots.cycle_profiles.cycle_profiles.md) | Final profiles of every zone of a cycle, in the order of the solid |
| [`save_cycle_profiles(...)`](generated/pyMBTSA.plots.cycle_profiles.save_cycle_profiles.md) | Writes the final profiles of every zone as `<folder>/<zone>.csv` |
