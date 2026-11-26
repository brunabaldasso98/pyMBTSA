# The full cycle

This example reproduces the industrial MBTSA unit with activated carbon of
[Mondino et al. (2022)](https://doi.org/10.1016/j.ijggc.2022.103685), a five-zone unit whose
process is described in [How an MBTSA cycle works](../getting-started/mbtsa-cycle.md).

![Animation of the five zones from their initial state to steady state](../assets/plots/cycle_animation.gif)

Each panel follows one zone along its height, from its initial state to the steady state
of the converged cycle. The lines are pyMBTSA and the markers are Fig. 6 of the paper;
[Plots](../library/plots.md#the-cycle) shows how to make the animation.

The whole case is in one
[input file](https://github.com/brunabaldasso98/pyMBTSA/blob/main/inputs/mondino2022_activated_carbon.yaml),
shown below. As a complete, published case, it is a good starting point for a new one: copy
the file and change only what differs.

??? example "The complete input file"

    ```yaml title="inputs/mondino2022_activated_carbon.yaml"
    --8<-- "inputs/mondino2022_activated_carbon.yaml"
    ```

## Running the cycle

The whole cycle runs with two lines, from the input file to the converged result:

```python
from pyMBTSA import Pipeline

p = Pipeline("inputs/mondino2022_activated_carbon.yaml")
r = p.run()

print(r.converged, r.passes)
```

Each pass runs the zones in the order of the solid, and after each one the log reports the
solid that returns to the adsorption and how far the tear streams still are from their
tolerance. The cycle stops when they are within it, or after `numerics.n_cycles` passes. The
first pass takes longer than the others, because JAX compiles each zone the first time it
runs.

## Changing the case

A case can also be changed in code before it runs. The function
[`read_case`](../reference/api/case.md) returns the input file as a dictionary, so a study
of the mesh or of the number of passes needs no new file:

```python
from pyMBTSA import Pipeline, read_case

d = read_case("inputs/mondino2022_activated_carbon.yaml")
d["numerics"]["N"]["adsorption"] = 400
d["numerics"]["n_cycles"] = 20

r = Pipeline(d).run()
```

For a new unit, the simplest path is to copy the input file and change its blocks, each of
which is described in [Input file](../reference/input-file.md).

## Changing the sorbent

The same unit can run with another sorbent. A second
[input file](https://github.com/brunabaldasso98/pyMBTSA/blob/main/inputs/mondino2022_zeolite_13x.yaml)
replaces the activated carbon with the zeolite 13X of
[Mondino et al. (2019)](https://doi.org/10.1016/j.ijggc.2019.03.021) and keeps everything
else, so it shows how to change the sorbent rather than a unit sized for the 13X.

```python
r = Pipeline("inputs/mondino2022_zeolite_13x.yaml").run()
```

??? example "The complete input file"

    ```yaml title="inputs/mondino2022_zeolite_13x.yaml"
    --8<-- "inputs/mondino2022_zeolite_13x.yaml"
    ```

## Reading the results

The result gathers the metrics of the cycle and of each zone, and the history of the
passes:

```python
m = r.metrics["cycle"]
print(m["CO2_purity_pct"], m["CO2_capture_pct"], m["CO2_balance_closure_pct"])

r.metrics["desorption"]        # metrics of one zone
r.history                      # tears, changes and metrics of each pass
```

| Key of `metrics["cycle"]` | Meaning |
|---|---|
| `CO2_purity_pct` | CO₂ in the product |
| `CO2_capture_pct` | CO₂ captured over CO₂ fed |
| `CO2_captured_kg_s` | CO₂ in the product |
| `productivity_kgCO2_t_h` | CO₂ captured per tonne of sorbent per hour |
| `thermal_duty_MJ_kgCO2` | Heat supplied per kg of CO₂ captured |
| `CO2_balance_closure_pct` | Closure of the CO₂ balance over the cycle |

[Results](../manual/results.md) lists every field of the result and every file of the
results folder.

## Data of the case

The input was built from the tables, equations and figures of the paper, without the
data of the original simulations. Values the paper does not report were calculated back
from its tables or assumed: the gas conductivity, the Graetz length and the packing
fraction come from Tab. 3 and Tab. 6, the desorption runs at 90 kPa and the preheating,
precooling and cooling at 101.3 kPa, the water path in the tubes is a design assumption, and O₂ and Ar
in the flue gas are taken as N₂. The pressure is fixed, while the paper uses the Ergun
equation. The results therefore follow the paper closely, not exactly.

## References

- Mondino, G. et al. (2022). Evaluation of MBTSA technology for CO₂ capture from waste-to-energy plants. International Journal of Greenhouse Gas Control 118, 103685. <https://doi.org/10.1016/j.ijggc.2022.103685>
