# First simulation

A simulation is defined by one YAML input file, which holds the zones and their
connections, the operation, the model, the numerics, the material and the equipment. An
abridged view of `inputs/mondino2022_activated_carbon.yaml` shows its blocks:

```yaml
case:                     # name, zones in the order of the solid, isotherm
  zones: [adsorption, preheating, desorption, precooling, cooling]
  isotherm: virial

solid:                    # solid flow and the guess of the solid entering the top
  flow_kg_s: 650.0

adsorption:               # one block per zone: pressure, gas inlet and outlet, fluid
  pressure_kPa: 101.5
  gas: {inlet: feed, outlet: atmosphere}
  fluid: none
# preheating, desorption, precooling, cooling: ...

feed: {flow_kg_s: 55.9, T_C: 30.0, P_kPa: 101.5, y_CO2: 0.11}
recycle: {enabled: true, to: feed}

model:                    # choice of correlations
  h_gas_particle: wakao
numerics:                 # mesh, scheme, integrator, cycle
  scheme: vf
  solver: Kvaerno5

material: ...             # sorbent, isotherm, kinetics
equipment: ...            # geometry and exchangers of each zone
fluids: ...               # properties of the exchanger liquids
```

Each block is described in its own page:

| Block | Described in |
|---|---|
| `case`, `<zone>`, `feed`, `recycle`, `numerics` | [Input file](../reference/input-file.md) |
| `solid` and the links between zones | [Connecting the zones](../manual/zones-and-coupling.md) |
| `model` | [Correlations](../library/correlations.md) |
| `material` | [Materials](../library/materials.md) |
| `equipment` | [Equipment](../library/equipment.md) |

To run the case, the class [`Pipeline`](../reference/api/pipeline.md) reads the file and
checks it as a whole before any zone runs, and its method `run` returns the converged cycle:

```python
from pyMBTSA import Pipeline

p = Pipeline("inputs/mondino2022_activated_carbon.yaml")
r = p.run()

print(r.converged, r.passes)
print(r.metrics["cycle"]["CO2_purity_pct"])
print(r.metrics["cycle"]["CO2_capture_pct"])
```

The method `run` runs the zones in the order of the solid and repeats the pass until the
streams that close loops stop changing, or until `numerics.n_cycles` passes.

## Result

The method `run` returns a [`CycleResult`](../reference/api/pipeline.md), with the fields
below:

| Field | Content |
|---|---|
| `converged` | `True` when the cycle reached its cyclic steady state |
| `passes` | Number of passes run |
| `zones` | Solution and profiles of each zone in the last pass |
| `history` | Tear streams, changes and metrics of each pass |
| `metrics` | `metrics["cycle"]` for the cycle and `metrics[<zone>]` for each zone |

!!! note "Results folder"
    Each run also writes a folder, in `numerics.output_dir` or in `results/`, with the
    `run.log`, the input as it ran, the CSV files of each zone at each pass and the figures.
    [Results](../manual/results.md) lists every file.

## Next steps

From here, four pages lead further into the library:

| Page | Content |
|---|---|
| [How an MBTSA cycle works](mbtsa-cycle.md) | Zones and streams of the unit |
| [A single zone](../examples/single-zone.md) | One zone run alone |
| [Input file](../reference/input-file.md) | Every block of the input file |
| [Debugging and common errors](troubleshooting.md) | What to do when a run fails |
