# Plots and animations

The functions of [`pyMBTSA.plots`](../reference/api/plots.md) draw a `CycleResult` or a saved
results folder. They need matplotlib, installed with the extra `plots`:

```bash
pip install -e ".[plots]"
```

## Profiles of the cycle

The function `plot_cycle_profiles` draws every zone side by side, in the order of the solid,
with the gas composition, the loadings and the temperatures along the unit. Published
profiles, given as CSV files, are drawn as markers for comparison:

```python
from pyMBTSA import Pipeline
from pyMBTSA.plots import plot_cycle_profiles

r = Pipeline("inputs/mondino2022_activated_carbon.yaml").run()
plot_cycle_profiles(r, "cycle_profiles.png",
                    reference_dir="reference_profiles",
                    ylims=[(0, 1), (0, 0.6), (0, 200)])
```

![Profiles of the five zones against Fig. 6 of Mondino et al. (2022)](../assets/plots/cycle_profiles.png)

The lines are the last pass of the case `mondino2022_activated_carbon`, and the markers are
Fig. 6 of Mondino et al. (2022), digitized into `reference_profiles/`. The function takes the
arguments below:

| Argument | Default | Meaning |
|---|---|---|
| `source` | | `CycleResult`, or a folder of `<zone>.csv` written by `save_cycle_profiles` |
| `out_path` | | Output file |
| `zones` | Zones of the result | Zones in the order of the solid, required with a folder |
| `reference_dir` | None | Folder of `<zone>_<variable>.csv` drawn as markers |
| `ylims` | From the data | Limits of the three rows |
| `labels` | English | Titles of the rows, zones and legend |
| `arrows` | None | Direction of the gas in each zone |
| `decimal_comma` | `false` | Decimal comma on the axes |

Each reference file has two columns, `z_m` and the value, with `z_m` measured from the
start of the zone. The variables are `y_CO2`, `y_N2`, `q_CO2`, `q_N2`, `T_gas`, `T_solid`
and `T_fluid`.

## Figures of a run

Each run also writes its own figures in `figures/`, since `numerics.save_figures` is `true`
by default:

| File | Content |
|---|---|
| `cycle_NN/<zone>_profiles.png` | Axial profiles of each zone at the end of the pass |
| `cycle_NN/<zone>_time.png` | Both ends of each zone over time |
| `cycles.png` | Recovery, product purity, loadings and returning solid against the pass |

The same figures can be drawn later from a saved folder with the function `plot_run`:

```python
from pyMBTSA.plots import plot_run

plot_run("results/20261125_101500_000000")
```

Each figure also has a function of its own:

| Function | Content |
|---|---|
| `plot_run(run_dir, animate=False)` | Every figure of a results folder |
| `plot_zone_profiles(csv_path, out_path)` | Axial profiles of one zone |
| `plot_zone_time(csv_path, out_path)` | Ends of one zone over time |
| `plot_cycles(history_path, out_path)` | Metrics against the pass |
| `plot_comparison(rows, out_path)` | Model against measured values |

## Animations

An animation shows the profiles of a zone evolving in time, so the run must be saved at
several times: without `steady_rtol` and `steady_atol`, and with `n_save` times up to
`t_final`. With `save_animations: true`, each run then writes `figures/cycle_NN/<zone>.gif`
for every zone of the last pass:

```yaml
numerics:
  n_save: 200
  save_animations: true
```

### The cycle

The function `animate_cycle` animates every zone in the layout of `plot_cycle_profiles`, each
starting from its initial state with the inlets of the converged cycle. Since the zones do
not share a clock, each frame shows every zone at the same fraction of its change, and the
time of each zone is written in its title:

```python
from pyMBTSA.plots import animate_cycle

animate_cycle("results/<run>/csv/cycle_09", "cycle.gif",
              reference_dir="reference_profiles",
              ylims=[(0, 1), (0, 0.6), (0, 200)])
```

![Animation of the five zones from their initial state to steady state](../assets/plots/cycle_animation.gif)

As in the static figure, the lines are the case `mondino2022_activated_carbon` and the
markers are Fig. 6 of Mondino et al. (2022). The arguments are:

| Argument | Default | Meaning |
|---|---|---|
| `csv_dir` | | `csv/cycle_NN` of a run |
| `out_path` | | `.gif` |
| `zones` | Zones found in `csv_dir` | Zones in the order of the solid |
| `n_frames` | 90 | Frames before the final hold |
| `fps` | 10 | Frames per second |
| `hold_s` | 2.0 | Seconds the final state is held |
| `dpi` | 110 | Resolution of the frames |
| `supersample` | `2` | Each frame is drawn at `dpi * supersample` and reduced, for smooth text |
| Other | | Arguments of `plot_cycle_profiles` |

### One zone

The function `animate_zone` animates one zone, with one panel per quantity:

```python
from pyMBTSA.plots import animate_zone

animate_zone("results/<run>/csv/cycle_09/simulation_adsorption.csv", "adsorption.gif")
```

It takes the arguments below:

| Argument | Default | Meaning |
|---|---|---|
| `csv_path` | | `simulation_<zone>.csv` of a run |
| `out_path` | | `.gif`, or `.mp4` with ffmpeg installed |
| `n_frames` | 90 | Frames before the final hold |
| `fps` | 6 | Frames per second |
| `hold_s` | 2.0 | Seconds the final state is held |
| `title` | Zone name | Title of the animation |

In both functions the frames are spaced by the change of the profiles, so a zone that
settles early still fills the animation.

## References

- Mondino, G. et al. (2022). Evaluation of MBTSA technology for CO₂ capture from waste-to-energy plants. International Journal of Greenhouse Gas Control 118, 103685. <https://doi.org/10.1016/j.ijggc.2022.103685>
