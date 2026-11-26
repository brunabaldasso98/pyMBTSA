# Connecting the zones

This page is a guide to connecting the zones of a unit in the input file, in three steps.
The example below shows them in the case of Mondino et al. (2022), and the sections after
it list the options of each step.

<div class="grid cards" markdown>

-   :material-numeric-1-circle:{ .lg .middle } **[Order the zones](#solid)**

    ---

    Put the zones in the order the solid crosses them.

-   :material-numeric-2-circle:{ .lg .middle } **[Route the gas](#gas)**

    ---

    Choose where the gas of each zone comes from and goes to.

-   :material-numeric-3-circle:{ .lg .middle } **[Join the exchangers](#exchanger-fluid)**

    ---

    Link the zones that share the same water.

</div>

## Example: the five-zone unit

Each arrow of the [MBTSA cycle](../getting-started/mbtsa-cycle.md) is one line of the input
file. The block beside the figure keeps only the connections; the complete file is in
[The full cycle](../examples/full-cycle.md):

<div class="grid" markdown>

![Zones and streams of the MBTSA cycle](../assets/mbtsa_cycle.png)

```yaml
case:
  zones: [adsorption, preheating, desorption,
          precooling, cooling]

adsorption:
  gas: {inlet: feed, outlet: atmosphere}
preheating:
  gas: {outlet: recycle,
        bottom: moves_with_solid}
  fluid: {circuit: recovery}
desorption:
  gas: {outlet: product,
        top: moves_with_solid,
        top_isolated: {y_CO2: 0.917, T_C: 113.8}}
  fluid: {circuit: heating}
precooling:
  gas: {inlet: cooling, outlet: recycle,
        inlet_guess: {flow_mol_s: 70.2,
                      y_CO2: 0.108, T_C: 88.5}}
  fluid: {circuit: recovery}
cooling:
  gas: {inlet: purge, outlet: precooling}
  fluid: {circuit: cooling}

recycle: {enabled: true, to: feed}
```

</div>

## 1 · Order the zones { #solid }

The list `case.zones` gives the zones in the order the solid crosses them, from top to
bottom; a zone left out of the list is not simulated, and each zone listed has its own
block and an `equipment.<zone>` block, with its geometry and exchanger. The `solid` block
then sets the solid
flow and a first guess of the solid entering the first zone, which the cycle updates pass
after pass:

```yaml
case:
  zones: [adsorption, preheating, desorption, precooling, cooling]
solid:
  flow_kg_s: 650.0
  initial: {T_C: 18.0, q_CO2_mol_kg: 0.0593, q_N2_mol_kg: 0.3977}
```

| Key | Type | Meaning |
|---|---|---|
| `solid.flow_kg_s` | float | Solid mass flow, in kg/s |
| `solid.initial.T_C` | float | First guess of the temperature of the solid entering the first zone, in °C |
| `solid.initial.q_<sp>_mol_kg` | float | First guess of its loading of each adsorbing species, in mol/kg |

## 2 · Route the gas { #gas }

For each zone, the `gas` block answers two questions: where does the gas come from, with
`inlet`, and where does it go, with `outlet`. Only the zones fed at the bottom, the
adsorption, precooling and cooling, have an inlet; every zone with gas has an outlet. The
options are:

| Key | Value | Meaning |
|---|---|---|
| `inlet` | `feed` | The feed enters the bottom |
| `inlet` | `purge` | The purge enters the bottom |
| `inlet` | A zone | The gas leaving that zone enters the bottom |
| `outlet` | `atmosphere` | Vented gas, counted in capture and recovery |
| `outlet` | `product` | Captured CO₂, counted in purity |
| `outlet` | `recycle` | Mixed with the feed before the adsorption |
| `outlet` | A zone | Sent to the bottom of that zone |

The preheating and the desorption have no gas inlet, so instead the end opposite to the
outlet is chosen, with `bottom` or `top`:

| Zone | Key | Value | Meaning |
|---|---|---|---|
| Preheating | `bottom` | `wall` | The bottom is closed to the gas |
| Preheating | `bottom` | `moves_with_solid` | Only the gas held in the voids of the solid crosses the bottom, at the speed of the solid |
| Desorption | `top` | `wall` | The top is closed to the gas |
| Desorption | `top` | `moves_with_solid` | Only the gas held in the voids of the solid crosses the top, at the speed of the solid |
| Desorption | `top` | `feed` | The top receives `top_feed_ratio` times the feed |

When the cooling takes `inlet: purge`, the purge itself is set by `purge`, either fixed or
with the composition of the gas leaving another zone. A cooling with `gas: none` has no gas
phase, which is the option for a cooling with `coil_plates_oil`.

| Value of `purge` | Meaning |
|---|---|
| `{flow_mol_s, T_C, y_<sp>}` | Fixed purge |
| `{flow_mol_s, T_C, from, y_<sp>_guess}` | Purge with the composition of the gas leaving the zone `from` |

## 3 · Join the exchangers { #exchanger-fluid }

Each zone with a tube exchanger has a `fluid` block, which chooses the liquid and the
circuit it belongs to, and a zone without an exchanger has `fluid: none`. A circuit joins
one or two zones:

=== "Circuit of one zone"

    The liquid enters the zone at a fixed temperature, such as the hot water of the
    desorption:

    ```yaml
    desorption:
      fluid: {name: water, circuit: heating, flow_kg_s: 267.6, T_in_C: 186.8}
    ```

=== "Circuit of two zones"

    The circuit is closed: the liquid leaving one zone enters the other, as the recovery
    water between preheating and precooling. Both zones need the same `name` and
    `flow_kg_s`, only a first guess of the inlet temperature is given, and the cycle finds
    the actual value:

    ```yaml
    preheating:
      fluid: {name: water, circuit: recovery, flow_kg_s: 160.6, T_in_guess_C: 143.4}
    precooling:
      fluid: {name: water, circuit: recovery, flow_kg_s: 160.6, T_in_guess_C: 62.57}
    ```

The keys of the block accept the values below:

| Key | Accepts | Used in |
|---|---|---|
| `name` | `water`, liquid water from 10 to 200 °C; or the name of a liquid added to [`fluids`](../reference/input-file.md#fluids), such as an oil | Every circuit |
| `circuit` | Any name; zones with the same name share the liquid | Every circuit |
| `flow_kg_s` | Mass flow of the liquid, in kg/s | Every circuit |
| `T_in_C` | Inlet temperature, in °C | Circuit of one zone |
| `T_in_guess_C` | First guess of the inlet temperature, in °C | Circuit of two zones |

The plate exchangers have no circuit, and their `fluid` block takes other keys:

| Exchanger | Keys of `fluid` |
|---|---|
| `baffle_plates` | `name`, `y_CO2` of the heating gas, `flow_m3_h`, `T_in_C` |
| `coil_plates_oil` | `name`, `flow_m3_h`, `T_in_C` |

## How the cycle solves the connections { #coupled-cycle }

Once connected, the zones are solved by [`Pipeline.run`](../reference/api/pipeline.md) in the
order of the solid. A connection that goes back against that order, such as the gas from
the cooling to the precooling, is not known when its zone runs; it is a tear stream, taken
from the previous pass and updated until the [cyclic steady state](cyclic-steady-state.md).
Any zone can also run alone with fixed inlets, as in the
[single-zone example](../examples/single-zone.md). In the five-zone unit the tear streams
are:

| Tear stream | Example |
|---|---|
| Solid returning to the first zone | Cooling → adsorption |
| Fluid of a two-zone circuit | Precooling → preheating |
| Gas from a later zone | Cooling → precooling |
| Recycle | Preheating, precooling → feed |
