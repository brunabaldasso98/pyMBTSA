# Convergence study

Before the results of a new case are trusted, it must be shown that the numerical settings
do not change them. The verification study does this automatically: it tests the
integrator, the scheme, the mesh and the tolerances one at a time, first in each zone alone
and then in the coupled cycle, and writes the settings to adopt. The mesh criteria follow
Roache (1994) and Celik et al. (2008). It is worth running for every new case, sorbent or
geometry.

<div class="grid cards" markdown>

-   :material-numeric-1-circle:{ .lg .middle } **[Run the study](#running)**

    ---

    One command tests every setting, step by step.

-   :material-numeric-2-circle:{ .lg .middle } **[Read the decisions](#output)**

    ---

    Each step reports what it adopted, and why.

-   :material-numeric-3-circle:{ .lg .middle } **[Apply the settings](#apply)**

    ---

    The adopted numerics are written into the input file.

</div>

## 1 · Run the study { #running }

```bash
python -m pyMBTSA.convergence_study auto \
    --input inputs/mondino2022_activated_carbon.yaml \
    --protocol inputs/convergence_study/mondino2022_activated_carbon.yaml
```

| Command | Meaning |
|---|---|
| `auto` | Runs the whole study, and resumes it where it stopped when run again |
| `auto --until <step>` | Stops after that step |
| `auto --redo-failed` | Runs the failed runs again |
| `plan --step <step>` | Lists the runs of a step and their status |
| `run --step <step> --zone <zone>` | Runs one step of one zone |
| `report --step <step>` | Writes the table and the decision of one step |
| `adopt --step <step> --zone <zone> N=400` | Adopts a value by hand |

??? tip "Quick test on a coarse mesh"

    The smoke protocol, added after the protocol of the case, runs the first steps on a
    coarse mesh, to check the setup before the full study:

    ```bash
    python -m pyMBTSA.convergence_study auto \
        --input inputs/mondino2022_activated_carbon.yaml \
        --protocol inputs/convergence_study/mondino2022_activated_carbon.yaml \
                   inputs/convergence_study/smoke.yaml --until loop_gain
    ```

### What each step tests { #steps }

The steps run in order, and each one keeps what the previous ones adopted:

| Step | Tests | Adopts |
|---|---|---|
| `integrator` | `Tsit5` and `Kvaerno5` | The first that completes |
| `scheme` | `vf` with `vanleer`, and `df` | The first without negative mole fractions or loadings |
| `loop_gain` | Fluid inlet of a two-zone circuit moved by ±1 K | Stops if the gain of the circuit is 0.9 or more |
| `mesh` | `N` = 50, 100, 200 and 400, uniform and tanh | The smallest `N` that meets the GCI criteria, uniform first |
| `tolerance` | `rtol`, `atol` and `steady_rtol` | The production value while on the plateau |
| `cycle` | Adopted `N` divided by 1, 2 and 4, with the tear tolerances divided by 10 | The adopted `N` when the GCI criteria are met, and `N` doubled in every zone otherwise |
| `sensitivity` | Each uncertain input at the ends of its range | Reported only |

## 2 · Read the decisions { #output }

The study writes its files in `results/convergence_study/<case>/`:

| File | Content |
|---|---|
| `auto.log` | Summary of the study, step by step |
| `adopted.yaml` | What each step adopted, and why |
| `reports/<step>.csv` | Table of each step |
| `reports/<step>_decision.json` | Decision of each step |
| `runs/<zone>/<run id>/` | Each run: configuration, metrics, log and solution |

## 3 · Apply the settings { #apply }

The command `apply_adopted` writes the adopted numerics into an input file of the same
equipment:

```bash
python -m pyMBTSA.convergence_study.apply_adopted \
    results/convergence_study/<case>/adopted.yaml inputs/<input>.yaml --write
```

## Stopping and restarting { #restart }

| Situation | What to do |
|---|---|
| Stopping a study | Ctrl+C, or `pkill -f pyMBTSA.convergence_study`, which also stops its runs |
| Continuing it | The same `auto` command; the finished runs and decisions are kept, and an interrupted run is renamed and run again |
| Code changed | `auto` and `run` refuse uncommitted changes in `pyMBTSA` unless `--allow-modified` is given, and a new commit runs everything again |
| Reference cycle not converged | Change `numerics.n_cycles` or `numerics.tear` of the input, delete `reference.json` and run again |
| Starting from scratch | Move `adopted.yaml`, `mesh_extra.json`, `loop_gain.json` and `reports/` out of the study folder |

## Adjusting the criteria { #protocol }

The criteria and ranges come from `convergence_study/protocol.py`, and a case changes any of
them with a YAML file in `inputs/convergence_study/`, given with `--protocol`:

| Key | Default | Meaning |
|---|---|---|
| `criteria.gci_max_pct` | 5.0 | Largest GCI of the fine mesh, in % |
| `criteria.ratio_tol` | 0.10 | Largest deviation of the asymptotic ratio from 1 |
| `criteria.order_min` | 0.5 | Smallest observed order |
| `criteria.plateau_pct` | 1.0 | Largest change in the tolerance step, in % |
| `zone.mesh.N_min` | 50 | Coarsest mesh |
| `zone.mesh.levels` | 4 | Number of meshes, each twice the previous |
| `zone.mesh.N_max` | 800 | Finest mesh allowed |
| `zone.mesh.beta` | 1.5, 2.0, 2.5 | Stretching factors of the tanh meshes |
| `zone.loop_gain.gain_max` | 0.9 | Largest gain of a fluid circuit |
| `cycle.coarsening` | 1, 2, 4 | Divisors of the adopted `N` in the cycle step |
| `cycle.tear_factor` | 0.1 | Factor of the tear tolerances in the cycle step |
| `measurement.device` | `cpu` | Device of the runs, `cpu` or `gpu` |
| `sensitivity` | None | Uncertain inputs and their ranges, given by the case |

## References

- Celik, I. B. et al. (2008). Procedure for estimation and reporting of uncertainty due to discretization in CFD applications. Journal of Fluids Engineering 130, 078001. <https://doi.org/10.1115/1.2960953>
- Roache, P. J. (1994). Perspective: a method for uniform reporting of grid refinement studies. Journal of Fluids Engineering 116, 405–413. <https://doi.org/10.1115/1.2910291>
