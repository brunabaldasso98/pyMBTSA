# A single zone

Any zone of a case can run alone, without the rest of the cycle, which makes it the fastest
way to study one section of the unit, test a new sorbent or find the cause of a failure. The
figure below runs the adsorption zone of the same unit with two sorbents, activated carbon
and zeolite 13X:

![Adsorption zone with activated carbon and zeolite 13X](../assets/plots/adsorption_sorbents.png)

The panels show the CO₂ mole fraction of the gas, the CO₂ loading of the solid and the solid
temperature along the height, in log scale, with the gas entering at $z = 0$ and the solid
at the top. The page builds up to this figure in three steps:

<div class="grid cards" markdown>

-   :material-play-circle-outline:{ .lg .middle } **[Run a zone](#run)**

    ---

    One call, with the inlets of the input file.

-   :material-chart-line:{ .lg .middle } **[Read the profiles](#profiles)**

    ---

    The final state split into one array per quantity.

-   :material-tune-variant:{ .lg .middle } **[Change the inlets](#inlets)**

    ---

    Other conditions, without editing the file.

</div>

## 1 · Run a zone { #run }

The method [`Pipeline.run_zone`](../reference/api/pipeline.md) integrates one zone to its
steady state and returns the built zone and the solution:

```python
from pyMBTSA import Pipeline

pipe = Pipeline("inputs/mondino2022_activated_carbon.yaml")
b, sol = pipe.run_zone("adsorption")
```

=== "Arguments"

    | Argument | Default |
    |---|---|
    | `zone` | Required: `adsorption`, `preheating`, `desorption`, `precooling` or `cooling` |
    | `solid_in` | `<zone>.solid_in_isolated` |
    | `gas_in` | `adsorption.gas.inlet_isolated`, `precooling.gas.inlet_guess`, `desorption.gas.top_isolated` |
    | `water_T_C` | `<zone>.fluid.T_in_C` or `T_in_guess_C` |

=== "Returned"

    | Returned | Content |
    |---|---|
    | `b` | `ZoneBuild` with `N`, `L`, `P`, `t_res`, `t_final` and the node positions `params.geometry.z` |
    | `sol` | Diffrax solution with the saved times `sol.ts` and the state at each of them `sol.ys` |

## 2 · Read the profiles { #profiles }

The function `profiles` splits the last saved state into one array per quantity along the
height, with the keys of the table:

```python
from pyMBTSA.cycle.pipeline import profiles

p = profiles(b, sol, None)
```

| Key of `p` | Unit | Content |
|---|---|---|
| `y_<sp>` | – | Mole fraction of each explicit species |
| `Cg_<sp>` | mol/m³ | Concentration of each explicit species |
| `q_<sp>` | mol/kg | Loading of each adsorbing species |
| `Tg` | K | Gas temperature |
| `Ts` | K | Solid temperature |
| `Tf` | K | Exchanger fluid temperature |
| `Tw` | K | Exchanger wall temperature |

## 3 · Change the inlets { #inlets }

An inlet given in the call replaces the one of the input file, with the keys of the table:

```python
b, sol = pipe.run_zone("adsorption",
                       solid_in={"T_K": 293.15, "q_CO2": 0.06, "q_N2": 0.40},
                       gas_in={"velocity_m_s": 0.40, "y_CO2": 0.12, "T_C": 30.0})
```

| Argument | Keys |
|---|---|
| `solid_in` | `T_K` in K and `q_<sp>` in mol/kg of each adsorbing species, the state of the solid rather than the keys of the input file |
| `gas_in`, adsorption | `velocity_m_s`, `y_<sp>`, `T_C` |
| `gas_in`, precooling | `flow_mol_s`, `y_<sp>`, `T_C` |
| `gas_in`, desorption | `y_<sp>`, `T_C` |
| `water_T_C` | Fluid inlet temperature, in °C |

## Example: two sorbents in the adsorption { #sorbents }

The figure at the top joins the three steps. The adsorption zone runs with the activated
carbon of Mondino et al. (2022) and with the zeolite 13X of Mondino et al. (2019), two input
files that differ only in the material and the entering solid, on a mesh refined at the gas
inlet, where the 13X takes up the CO₂:

??? example "Code of the figure"

    ```python
    import numpy as np

    from pyMBTSA import Pipeline, read_case
    from pyMBTSA.cycle.pipeline import profiles
    from pyMBTSA.plots.common import pyplot, style

    plt = pyplot()

    cases = {"Activated carbon": "inputs/mondino2022_activated_carbon.yaml",
             "Zeolite 13X": "inputs/mondino2022_zeolite_13x.yaml"}
    lines = {"Activated carbon": ("#215E61", "-"), "Zeolite 13X": ("#2E396C", "--")}

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    for name, path in cases.items():
        d = read_case(path)
        d["numerics"]["adsorption"] = {"mesh": "nonuniform", "beta": 3.0, "mesh_side": "z0"}
        b, sol = Pipeline(d).run_zone("adsorption")
        p = profiles(b, sol, None)
        z = np.asarray(b.params.geometry.z)
        for ax, y in zip(axes, [p["y_CO2"], p["q_CO2"], p["Ts"] - 273.15]):
            color, ls = lines[name]
            ax.plot(z[1:], y[1:], color=color, ls=ls, lw=2, label=name)   # z = 0 left out of the log axis
    for ax, label in zip(axes, ["CO₂ mole fraction [–]", "CO₂ loading [mol/kg]", "Solid temperature [°C]"]):
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 0.9)
        style(ax, label, "Height z [m], log scale")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig("adsorption_sorbents.png", dpi=150)
    ```

## References

- Mondino, G. et al. (2019). Moving bed temperature swing adsorption for CO₂ capture from a natural gas combined cycle power plant. International Journal of Greenhouse Gas Control 85, 58–70. <https://doi.org/10.1016/j.ijggc.2019.03.021>
- Mondino, G. et al. (2022). Evaluation of MBTSA technology for CO₂ capture from waste-to-energy plants. International Journal of Greenhouse Gas Control 118, 103685. <https://doi.org/10.1016/j.ijggc.2022.103685>
