# Input file

A case is one YAML file with every value it needs, and nothing is read from other files.
The file is checked as a whole when [`Pipeline`](api/pipeline.md) opens it, so an unknown
key, a missing key or a value out of its options raises a [`CaseError`](api/case.md) that
names the key before any zone runs. The complete example is
`inputs/mondino2022_activated_carbon.yaml`.

## Blocks

The file is made of the blocks below, each described in its own section or page.

| Block | Required | Content | Section |
|---|---|---|---|
| `case` | Yes | Name, zones, isotherm, species | [`case`](#case) |
| `solid` | Yes | Solid flow and its first guess | [Connecting the zones](../manual/zones-and-coupling.md#solid) |
| `<zone>` | One per zone | Pressure, gas, exchanger fluid | [Zone blocks](#zone-blocks) |
| `feed` | With an adsorption | Fresh gas | [`feed` and `recycle`](#feed-and-recycle) |
| `recycle` | With a recycled gas | Where the recycle goes | [`feed` and `recycle`](#feed-and-recycle) |
| `model` | Yes | Choice of correlations | [Correlations](../library/correlations.md) |
| `numerics` | Yes | Mesh, scheme, integrator, cycle | [`numerics`](#numerics) |
| `targets` | No | Values to compare with | [`targets`](#targets) |
| `material` | Yes | Sorbent, isotherm, kinetics | [Materials](../library/materials.md) |
| `equipment` | Yes | Geometry and exchangers | [Equipment](../library/equipment.md) |
| `fluids` | With an exchanger | Properties of the exchanger liquids | [`fluids`](#fluids) |
| `gases` | With a species out of the catalog | Properties of that gas | [`case`](#case) |

## case

The `case` block names the case and lists its zones:

```yaml
case:
  name: "mondino2022_activated_carbon"
  source: "Mondino et al. (2022)"
  isotherm: virial
  zones: [adsorption, preheating, desorption, precooling, cooling]
  regime: steady_state
```

| Key | Type | Meaning |
|---|---|---|
| `name` | str | Name of the case, shown in the log; the results folder is named by date and time |
| `source` | str | Where the values come from |
| `isotherm` | str | Fit of `material.isotherms` used |
| `zones` | list | Zones in the order of the solid, from top to bottom |
| `regime` | str | `steady_state`, the only option |
| `species` | Block | Gas species, dry CO₂/N₂ when absent |

When present, `case.species` lists the gas species and their roles:

| Key of `case.species` | Type | Meaning |
|---|---|---|
| `gas` | list | Gas species, with the first one other than the balance as the product |
| `balance` | str | Species computed from the total concentration |
| `adsorbing` | list | Species with a loading on the solid |
| `condensable` | list | Species left out of the dry-basis compositions |

CO₂ and N₂ are in the catalog of `properties/gas.py`, and any other species needs its
properties in a `gases.<species>` block, whose molar mass must be in
`utils/constants.MOLAR_MASS`:

| Key of `gases.<species>` | Content |
|---|---|
| `lennard_jones` | `eps_k_K`, `sigma_A`, `source` |
| `viscosity` | `sutherland: [C1, C2, C3, C4]`, or `same_as: <species>`, with `source` |
| `thermal_conductivity` | `sutherland: [C1, C2, C3, C4]`, or `same_as: <species>`, with `source` |
| `heat_capacity` | `shomate`: list of `{T_max_K, A, B, C, D, E}`, or `same_as: <species>`, with `source` |
| `source` | Where the properties come from |

## Zone blocks

Each zone listed in `case.zones` has a block with its pressure, gas and exchanger fluid, as
in the desorption:

```yaml
desorption:
  solid_in_isolated: {T_C: 112.0, q_CO2_mol_kg: 0.351, q_N2_mol_kg: 0.0071}
  pressure_kPa: 90.0
  gas: {outlet: product, top: moves_with_solid, top_isolated: {y_CO2: 0.917, T_C: 113.8}}
  fluid: {name: water, circuit: heating, flow_kg_s: 267.6, T_in_C: 186.8}
```

| Key | Zone | Type | Meaning |
|---|---|---|---|
| `solid_in_isolated` | All | Block | Solid entering the zone when it runs alone: `T_C`, `q_<sp>_mol_kg`, and optionally `gas_<sp>_mol_m3` of each explicit species for the gas carried with it |
| `pressure_kPa` | With gas | float | Pressure of the zone |
| `gas` | All | Block | Inlets and outlets of the gas, or `none` |
| `fluid` | All | Block | Exchanger fluid, or `none` |
| `side_wall_U` | Adsorption | `adiabatic`, float, `correlation` | Side wall coefficient, in [Equipment](../library/equipment.md) |
| `side_wall_T_C` | Adsorption | float | Outside temperature of the side wall, without `adiabatic` |
| `partial_contact` | Adsorption | Block | `gas_bypass_fraction` and `contacted_solid_fraction` |
| `axial_dispersion_factor` | Adsorption | float | Multiplier of the axial dispersion of the gas |
| `h_wall_solid` | Desorption | float, `kim2016` | Solid–plate coefficient, in [Equipment](../library/equipment.md) |
| `a_h` | Desorption | float | Empirical factor of `kim2016`, in [Equipment](../library/equipment.md) |
| `h_wall_solid_W_m2K` | Cooling | float | Solid–plate coefficient, in [Equipment](../library/equipment.md) |

The `gas` block of a zone takes the keys below, while those of `fluid` are described in
[Connecting the zones](../manual/zones-and-coupling.md#exchanger-fluid).

| Key of `gas` | Zone | Meaning |
|---|---|---|
| `inlet`, `outlet`, `bottom`, `top`, `purge` | All | Streams of the zone, in [Connecting the zones](../manual/zones-and-coupling.md#gas) |
| `inlet_isolated` | Adsorption | Gas entering when the zone runs alone: `velocity_m_s`, `y_<sp>`, `T_C` |
| `inlet_guess` | Precooling | First guess of the entering gas: `flow_mol_s`, `y_<sp>`, `T_C` |
| `top_isolated` | Desorption | Gas at the top when the zone runs alone: `y_<sp>`, `T_C` |
| `top_feed_ratio` | Desorption | Fraction of the feed entering the top, with `top: feed` |

## feed and recycle

The fresh gas and the recycle are set by two short blocks:

```yaml
feed: {flow_kg_s: 55.9, T_C: 30.0, P_kPa: 101.5, y_CO2: 0.11}
recycle: {enabled: true, to: feed}
```

| Key | Type | Meaning |
|---|---|---|
| `feed.flow_kg_s` | float | Mass flow of the fresh gas |
| `feed.flow_m3_h` | float | Volume flow of the fresh gas, instead of `flow_kg_s` and `P_kPa` |
| `feed.T_C` | float | Temperature, in °C |
| `feed.P_kPa` | float | Pressure, with `flow_kg_s` |
| `feed.y_<sp>` | float | Mole fraction of each explicit species |
| `recycle.enabled` | bool | `true` when a zone has `gas.outlet: recycle` |
| `recycle.to` | str | `feed`, the only option |

## numerics

The `numerics` block holds the mesh, the scheme, the integrator and the cycle:

```yaml
numerics:
  N: {adsorption: 200, preheating: 200, desorption: 200, precooling: 200, cooling: 200}
  scheme: vf
  limiter: vanleer
  mesh: uniform
  solver: Kvaerno5
  rtol: 1.0e-6
  atol: 1.0e-6
  atol_per_block: true
  dt0: 1.0e-7
  max_steps: 5000000
  initial_condition: equilibrium
  initial_bed_T_C: 30.0
  initial_gas_y_CO2: {preheating: 0.12, desorption: 0.97}
  virial_table: {T_min_C: 10.0, T_max_C: 220.0, n_T: 801}
  t_final_over_t_res: 300.0
  steady_rtol: 1.0e-9
  steady_atol: 1.0e-11
  n_cycles: 40
  tear: {water_K: 0.1, solid_T_K: 0.1, solid_q_mol_kg: 1.0e-4,
         gas_mol_s: 0.1, gas_y: 1.0e-4, gas_T_K: 0.1}
```

Each key is detailed in the page given in the last column.

| Key | Type | Meaning | Details |
|---|---|---|---|
| `N` | int per zone | Number of nodes | [Numerical method](../manual/numerical-method.md) |
| `scheme`, `limiter` | str | Spatial discretization | [Numerical method](../manual/numerical-method.md) |
| `mesh`, `beta`, `mesh_side` | | Node spacing | [Numerical method](../manual/numerical-method.md) |
| `solver`, `rtol`, `atol`, `atol_per_block`, `dt0`, `max_steps` | | Time integration | [Numerical method](../manual/numerical-method.md) |
| `t_final_over_t_res` | float | Most integrated time, in solid residence times | [Cyclic steady state](../manual/cyclic-steady-state.md) |
| `steady_rtol`, `steady_atol` | float | Steady-state test of each zone | [Cyclic steady state](../manual/cyclic-steady-state.md) |
| `n_save` | int | Saved times, without the steady-state test | [Plots and animations](../library/plots.md#animations) |
| `n_cycles`, `tear` | | Passes of the cycle | [Cyclic steady state](../manual/cyclic-steady-state.md) |
| `initial_condition` | `feed`, `equilibrium` | Gas in the adsorption at t = 0 | [Model equations](../manual/model-equations.md#initial-conditions) |
| `initial_bed_T_C` | float | Temperature of the adsorption bed at t = 0, in °C | |
| `initial_gas_y_<sp>` | float or `carried`, per zone | Gas in the preheating and desorption at t = 0 | [Model equations](../manual/model-equations.md#initial-conditions) |
| `virial_table` | Block | `T_min_C`, `T_max_C`, `n_T` of the tabulated Virial isotherm | [Materials](../library/materials.md) |
| `mesh_study` | Block | `zone` and at least three increasing `N` | [Mesh study](../examples/mesh-study.md) |
| `output_dir` | str | Folder of the results, `results` by default | [Results](../manual/results.md) |
| `save_figures` | bool | Figures of each run, `true` by default | [Plots and animations](../library/plots.md) |
| `save_animations` | bool | Animations of the last pass, `false` by default | [Plots and animations](../library/plots.md#animations) |
| `timing_reps` | int | Extra solves of each zone to time it, 0 by default | [CPU and GPU](../examples/cpu-gpu.md) |
| `<zone>` | Block | Keys of the mesh, the scheme and the integration, for that zone only | [Numerical method](../manual/numerical-method.md) |

## targets

The `targets` block holds values reported next to the model at the end of a run, with the
deviation in %, and does not change the solution:

```yaml
targets:
  cycle: {CO2_purity_pct: 97.2, CO2_capture_pct: 90.8}
  desorption: {heat_duty_MW: 47.0, T_solid_out_C: 183.5}
```

The keys are those of the [metrics](../manual/results.md#cycle-metrics), with the product
species in place of CO₂:

| Section | Keys |
|---|---|
| `cycle` | `CO2_purity_pct`, `CO2_capture_pct`, `CO2_captured_kg_s`, `productivity_kgCO2_t_h`, `thermal_duty_MJ_kgCO2`, `CO2_recovery_pct`, `y_CO2_vent`, `y_CO2_product`, `delta_q_CO2_ads_mol_kg`, `delta_q_CO2_des_mol_kg` |
| `<zone>` | `T_solid_in_C`, `T_solid_out_C`, `T_rise_C`, `T_fluid_out_C`, `q_<sp>_out_mol_kg`, `q_<sp>_bottom_mol_kg`, `y_<sp>_bottom`, `y_<sp>_top`, `y_<sp>_max` |
| `<zone>` with a liquid | `heat_duty_MW`, `T_water_out_C` |

## fluids

Each exchanger liquid is described by a `fluids.<name>` block:

```yaml
fluids:
  water:
    name: "liquid water"
    source: "saturated liquid water"
    phase: liquid
    valid_range_C: [10.0, 200.0]
    properties:
      T_C:       [10.0, 100.0, 200.0]
      rho_kg_m3: 1000.0
      cp_J_kgK:  4200.0
      mu_Pa_s:   [1.307e-3, 0.282e-3, 0.134e-3]
      k_W_mK:    [0.580, 0.679, 0.663]
```

A property given as a list follows `T_C` and is interpolated linearly, while a single
value is constant.

| Key | Type | Meaning |
|---|---|---|
| `name` | str | Name of the fluid |
| `source` | str | Where the properties come from |
| `phase` | str | `liquid`, or `gas` for the hot gas of `baffle_plates` |
| `valid_range_C` | list | Temperatures where the properties hold |
| `properties.T_C` | list | Temperatures of the table |
| `properties.rho_kg_m3` | float or list | Density |
| `properties.cp_J_kgK` | float or list | Specific heat |
| `properties.mu_Pa_s` | float or list | Viscosity |
| `properties.k_W_mK` | float or list | Thermal conductivity |
