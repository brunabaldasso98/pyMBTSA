# Results

The method [`Pipeline.run`](../reference/api/pipeline.md) returns a `CycleResult` and writes a
results folder, while the figures and animations made from them are described in
[Plots and animations](../library/plots.md). Both are reached from the returned object:

```python
from pyMBTSA import Pipeline

r = Pipeline("inputs/mondino2022_activated_carbon.yaml").run()
r.metrics["cycle"]["CO2_purity_pct"]
r.run_dir
```

## CycleResult

The `CycleResult` holds the state of the last pass and the history of all passes:

| Field | Type | Content |
|---|---|---|
| `converged` | bool | Cyclic steady state reached |
| `passes` | int | Passes run |
| `metrics` | dict | `metrics["cycle"]` and `metrics[<zone>]` of the last pass |
| `zones` | dict | Build, solution, profiles and streams of each zone in the last pass |
| `tears` | dict | Tear streams of the last pass |
| `history` | list | Tears, changes and metrics of each pass |
| `targets` | dict | Model and target of each value of the `targets` block |
| `run_dir` | str | Results folder |

## Cycle metrics

The metrics of the whole unit are in `metrics["cycle"]`. The product species is the first
explicit species of `case.species`, and the keys below are those of a case with CO₂ as the
product:

| Key of `metrics["cycle"]` | Unit | Meaning |
|---|---|---|
| `CO2_purity_pct` | % | CO₂ in the product |
| `CO2_purity_dry_pct` | % | CO₂ in the product, dry basis |
| `CO2_capture_pct` | % | CO₂ in the product over CO₂ fed |
| `CO2_recovery_pct` | % | Recovery from the feed, vent and product compositions |
| `CO2_captured_kg_s` | kg/s | CO₂ in the product |
| `productivity_kgCO2_t_h` | kg/(t·h) | CO₂ captured per tonne of sorbent per hour |
| `thermal_duty_MJ_kgCO2` | MJ/kg | Heat supplied per kg of CO₂ captured |
| `sorbent_inventory_t` | t | Sorbent in all zones |
| `y_CO2_vent` | – | CO₂ mole fraction of the vented gas |
| `y_CO2_product` | – | CO₂ mole fraction of the product |
| `delta_q_CO2_ads_mol_kg` | mol/kg | CO₂ loading taken up in the adsorption |
| `delta_q_CO2_des_mol_kg` | mol/kg | CO₂ loading given off in the desorption |
| `<sp>_balance_closure_pct` | % | Closure of the balance of each species over the cycle |

## Zone metrics

Each zone has its own metrics in `metrics[<zone>]`, describing what enters and leaves it:

| Key of `metrics[<zone>]` | Unit | Meaning |
|---|---|---|
| `T_solid_in_C` | °C | Solid entering the zone |
| `T_solid_out_C` | °C | Solid leaving the zone |
| `T_rise_C` | K | Largest solid temperature over the inlet |
| `q_<sp>_out_mol_kg` | mol/kg | Loading of the solid leaving the zone |
| `y_<sp>_bottom` | – | Mole fraction at the bottom |
| `y_<sp>_top` | – | Mole fraction at the top |
| `gas_out_mol_s` | mol/s | Gas leaving the zone |
| `gas_out_y_<sp>` | – | Mole fraction of the gas leaving the zone |
| `T_fluid_out_C` | °C | Exchanger fluid leaving the zone |
| `heat_duty_MW` | MW | Heat exchanged with the fluid |

## Results folder

Each run writes one folder, named by date and time, in `numerics.output_dir` or in
`results/`, with the following files:

| File | Content |
|---|---|
| `run.log` | Messages of the run |
| `input.yaml` | Input as it ran |
| `csv/cycle_NN/simulation_<zone>.csv` | State of each zone, one row per saved time, one column per variable and node |
| `csv/cycle_NN/mesh_<zone>.csv` | Position of each node |
| `summary/cycle_NN.json` | Metrics and streams of each pass |
| `summary/history.json` | All passes |
| `figures/` | Figures of the run, with `numerics.save_figures` |

## Export

The function [`export_results`](../reference/api/export.md) writes the last pass of a run as
plain tables, from a `CycleResult` or from a saved results folder:

```python
from pyMBTSA import export_results

export_results(r, "export")
export_results("results/20261125_101500_000000", "export")
```

| File | Content |
|---|---|
| `metrics.csv` | Metrics of the cycle and of every zone, in the columns `section`, `key` and `value` |
| `history.csv` | Time, change of each tear stream and cycle metrics, one row per pass |
| `profiles/<zone>.csv` | Final axial profiles of each zone |

The profiles have one row per node and are read by
[`plot_cycle_profiles`](../reference/api/plots.md), with the columns below:

| Column of `profiles/<zone>.csv` | Unit | Meaning |
|---|---|---|
| `z_m` | m | Position in the zone, from its bottom |
| `y_<sp>` | – | Mole fraction of each explicit species |
| `q_<sp>` | mol/kg | Loading of each adsorbing species |
| `T_gas` | °C | Gas temperature |
| `T_solid` | °C | Solid temperature |
| `T_fluid` | °C | Exchanger fluid temperature |
