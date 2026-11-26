# Code organization

The package `pyMBTSA` is organized in layers. The input file is read and checked by
`cycle/`, each zone is assembled from the `equipment/`, `properties/` and `correlations/`
modules, the balances of `models/` are integrated by `numerics/`, and `analysis/` computes
the metrics of the result. From the outside, all of it is reached through the `Pipeline` of a
case:

```python
from pyMBTSA import Pipeline

case = Pipeline("inputs/mondino2022_activated_carbon.yaml")
result = case.run()
b, sol = case.run_zone("desorption")
```

## Packages

Each folder of the package groups one layer:

| Package | Content |
|---|---|
| `cycle/` | Reading and checking of the input, the [`Pipeline`](api/pipeline.md), the results folder and the export |
| `models/` | Balances of each zone, boundary and initial conditions |
| `equipment/` | Geometry and exchangers of each zone, assembled into the parameters of the model |
| `correlations/` | Isotherms, heat of adsorption, heat transfer, mass transfer and pressure drop |
| `properties/` | Gas, mixture, exchanger fluids and sorbents |
| `transfer/` | LDF coefficient, gas–solid and wall coefficients, exchanger coefficients |
| `numerics/` | Mesh, finite differences, finite volumes, time integration and mesh convergence |
| `analysis/` | Metrics and balances of a zone or of the cycle |
| `dimensionless/` | Dimensionless numbers |
| `plots/` | Figures and animations of the results |
| `tracking/` | Hooks that follow a run, and the ClearML tracker |
| `convergence_study/` | Numerical verification of a case |
| `utils/` | General constants, logging, geometry and flow rates |
| `inputs/` | Input files of the cases |
| `materials/` | Sorbent files |
| `tests/` | Unit tests (pytest) |

## Modules of `cycle/`

The folder `cycle/` reads the case and drives the passes of the cycle:

| Module | Content |
|---|---|
| `case.py` | [`read_case`](api/case.md), `load_case`, `CaseError` |
| `zones.py` | Checks of the input, `build_zone` and `run_zone` of one zone |
| `pipeline.py` | [`Pipeline`](api/pipeline.md), `CycleResult`, the passes of the cycle and the cycle metrics |
| `results.py` | The results folder |
| `export.py` | [`export_results`](api/export.md) |

## Modules of `models/`

The folder `models/` holds the balances shared by every zone and one module per zone for its
boundary and initial conditions:

| Module | Content |
|---|---|
| `zone_model.py` | Balances shared by every zone and the call to the integrator |
| `params.py` | Parameters taken by the right-hand side |
| `species.py` | Gas species of a case |
| `adsorption.py` | Boundary and initial conditions of the adsorption |
| `preheating.py` | Boundary and initial conditions of the preheating |
| `desorption.py` | Boundary and initial conditions of the desorption |
| `precooling.py` | Boundary and initial conditions of the precooling |
| `cooling.py` | Boundary and initial conditions of the cooling, with or without gas |

## Flow of a run

A run goes through the steps below, from the input file to the results folder.

| Step | Function | Module |
|---|---|---|
| 1 | Read the input file | `cycle/case.py` |
| 2 | Check the whole input and raise `CaseError` on an error | `cycle/zones.py` |
| 3 | Assemble the parameters of each zone | `equipment/assembler.py` |
| 4 | Integrate each zone in the order of the solid until its steady state | `models/zone_model.py`, `numerics/time_integration.py` |
| 5 | Pass the solid, gas and water to the next zone or to the tear streams | `cycle/pipeline.py` |
| 6 | Compute the metrics of the pass and the change of the tear streams | `analysis/metrics.py`, `cycle/pipeline.py` |
| 7 | Repeat until the tear streams converge or `numerics.n_cycles` passes | `cycle/pipeline.py` |
| 8 | Write the results folder and call the tracker | `cycle/results.py`, `tracking/` |

## Inputs

The library reads only YAML files, so data in other formats are converted to an input file
outside the library, in the format of [Input file](input-file.md). Every value of a case comes from
the input file, and the module `utils/constants.py` holds only general constants.

## Where to change things

Each kind of change has its place in the code:

| To change | Module |
|---|---|
| A case | `inputs/*.yaml` |
| What the input accepts | `cycle/case.py`, `cycle/zones.py` |
| The order of the zones, the tear streams, the cycle metrics | `cycle/pipeline.py` |
| The shared balances | `models/zone_model.py` |
| The boundary and initial conditions of a zone | `models/<zone>.py` |
| An isotherm or the heat of adsorption | `correlations/adsorption.py` |
| The mesh | `numerics/mesh.py` |
| A sorbent | `materials/*.yaml`, `properties/sorbent.py` |
| The integration | `numerics/time_integration.py`, `cycle/zones.py` |
| What is sent to ClearML | `tracking/clearml.py` |

## Gas properties

The viscosity, thermal conductivity, heat capacity and collision integral of the gas are
computed inside the compiled right-hand side, from `properties/gas.py` and
`correlations/mass_transfer.py`, so no table is generated before a run. The only exception
is the Virial isotherm, which is solved once and tabulated in memory for each pressure, with
the settings of `numerics.virial_table`.
