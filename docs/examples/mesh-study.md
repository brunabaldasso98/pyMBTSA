# Mesh study

A result is only as good as the mesh that produced it. The function
[`mesh_study`](../reference/api/mesh-convergence.md) runs one zone alone on three or more
meshes and computes the grid convergence index (GCI) of each quantity of interest on the
three finest meshes (Celik et al., 2008), which tells how far each value still is from that
of an infinitely fine mesh. The figure below is the study of an adsorption zone:

![Mesh study of the adsorption](../assets/plots/mesh_study.png)

Each panel follows one quantity over the meshes, and the page builds up to this figure in
three steps:

<div class="grid cards" markdown>

-   :material-grid:{ .lg .middle } **[Run the study](#run)**

    ---

    One block in the input file, one call in Python.

-   :material-table-check:{ .lg .middle } **[Read the verdict](#output)**

    ---

    GCI, observed order and asymptotic ratio of each quantity.

-   :material-chart-bell-curve-cumulative:{ .lg .middle } **[Plot it](#plot)**

    ---

    One panel per quantity, with the GCI band.

</div>

## 1 · Run the study { #run }

The study is set by the block `numerics.mesh_study`, either in the input file or from
Python:

=== "In the input file"

    ```yaml
    numerics:
      mesh_study: {zone: adsorption, N: [50, 100, 200, 400]}
    ```

    ```python
    from pyMBTSA import Pipeline, mesh_study

    values, gcis = mesh_study(Pipeline("inputs/mondino2022_activated_carbon.yaml"))
    ```

=== "From Python"

    ```python
    from pyMBTSA import Pipeline, read_case, mesh_study

    d = read_case("inputs/mondino2022_activated_carbon.yaml")
    d["numerics"]["mesh_study"] = {"zone": "adsorption", "N": [50, 100, 200, 400]}
    values, gcis = mesh_study(Pipeline(d))
    ```

The tabs below list the keys of the block, the arguments of the function and what it
returns:

=== "Block"

    | Key of `numerics.mesh_study` | Type | Meaning |
    |---|---|---|
    | `zone` | str | Zone of the study |
    | `N` | list | Three or more increasing meshes of the same family, each twice the previous |

    The other keys of `numerics` stay as they are, so the mesh family, uniform or tanh with
    its `beta`, is that of the zone.

=== "Arguments"

    | Argument | Default | Meaning |
    |---|---|---|
    | `case` | Required | `Pipeline` of the input file |
    | `solid_in` | `<zone>.solid_in_isolated` | Solid entering the zone |
    | `qoi_fn` | `zone_qois` | Function `f(build, sol)` returning `{name: value}` |
    | `verbose` | `True` | Log the progress and the table |

=== "Returned"

    | Returned | Content |
    |---|---|
    | `values` | `{N: {quantity: value}}` |
    | `gcis` | `{quantity: result of gci_celik}` |

## 2 · Read the verdict { #output }

The log ends with one row per quantity, with its value on each mesh, the observed order,
the GCI, the asymptotic ratio and the verdict:

```text
MESH CONVERGENCE — ADSORPTION   (Celik 2008, Fs=1.25, triplet N=[100, 200, 400])
Accepted if  GCI_fine < 5%,  |ratio − 1| < 0.1  and  p ≥ 0.5  (GCI_fine < 0.1%: GCI alone)
QoI                               N=50         N=100         N=200         N=400      p     GCI%   ratio  verdict
q_CO2(z=0) [mol/kg]           0.420591      0.420606      0.420614      0.420618   1.24    0.001   1.000  CONVERGED
q_N2(z=0) [mol/kg]            0.264883      0.265456      0.265832      0.266038   0.86    0.119   1.001  CONVERGED
int q dz [mol·m/kg]           0.171193      0.169291      0.168355      0.167932   1.14    0.260   0.997  CONVERGED
Ts_max [K]                     300.147        300.16       300.169       300.174   0.87    0.002   1.000  CONVERGED
Tg(z=L) [K]                    291.182        291.17       291.163       291.159   0.94    0.002   1.000  CONVERGED
y_CO2 outlet [-]             0.0106913     0.0106882     0.0106869     0.0106864   1.32    0.004   1.000  CONVERGED
recovery [%]                   91.2367       91.2392       91.2402       91.2406   1.32    0.000   1.000  CONVERGED
7/7 QoIs converged on mesh N=400.
```

The tabs below explain the columns, the same numbers in `gcis` and the criteria of the
verdict:

=== "Columns"

    | Column | Meaning |
    |---|---|
    | `N=…` | Value of the quantity on each mesh |
    | `p` | Observed order of convergence |
    | `GCI%` | GCI of the finest mesh, in % |
    | `ratio` | Asymptotic ratio, 1 in the asymptotic range |
    | `verdict` | `CONVERGED` or `CHECK` |

=== "Keys of gcis"

    | Key of `gcis[quantity]` | Content |
    |---|---|
    | `p` | Observed order |
    | `gci21` | GCI of the finest mesh, in % |
    | `gci32` | GCI of the medium mesh, in % |
    | `ratio` | Asymptotic ratio |
    | `phi_ext` | Richardson extrapolation of the value |
    | `e_a21` | Relative change between the two finest meshes, in % |
    | `flag` | `ok`, `oscillatory`, or why the GCI could not be computed |
    | `judgement` | Verdict of the quantity, with `accepted`, `judged` and the values used |

=== "Criteria"

    | Criterion | Default | Key of the protocol |
    |---|---|---|
    | GCI of the finest mesh | Below 5 % | `criteria.gci_max_pct` |
    | Asymptotic ratio | $\lvert \text{ratio} - 1 \rvert$ below 0.10 | `criteria.ratio_tol` |
    | Observed order | At least 0.5 | `criteria.order_min` |
    | GCI below 0.1 % | The GCI alone decides | `criteria.gci_roundoff_pct` |
    | Value near zero | Change between the two finest meshes below the absolute tolerance | `absolute` |

    The defaults are in `convergence_study/protocol.py`, and `is_converged(g)` gives the same
    verdict for any result of `gci_celik`. The complete protocol, for every zone, the
    integrator and the tolerances, is in [Convergence study](../manual/verification.md).

## 3 · Plot it { #plot }

The function `plot_mesh_study` draws the figure at the top from the two outputs of
`mesh_study`:

```python
from pyMBTSA.plots import plot_mesh_study

plot_mesh_study(values, gcis, "mesh_study.png")
```

=== "Elements of a panel"

    | Element | Meaning |
    |---|---|
    | Solid line | Value of the quantity on each mesh |
    | Shaded band | GCI of the finest mesh, around its value |
    | Dashed line | Richardson extrapolation, the value of an infinitely fine mesh |
    | Title of the panel | GCI, observed order $p$ and verdict |

=== "Arguments"

    | Argument | Default | Meaning |
    |---|---|---|
    | `values` | Required | First output of `mesh_study` |
    | `gcis` | Required | Second output of `mesh_study` |
    | `out_path` | Required | Output file |
    | `title` | `None` | Title of the figure |
    | `ncols` | `3` | Panels per row |

## Quantities of interest { #qois }

By default, the function `zone_qois` picks the quantities from the final profile of the
zone, depending on its type:

| Zone | Quantities |
|---|---|
| Adsorption | Loading of each species where the solid leaves, integral of the CO₂ loading, largest solid temperature, gas temperature and $y_{CO_2}$ at the gas outlet, CO₂ removed from the gas |
| Zones with exchanger | Loading of each species where the solid leaves, integral of the CO₂ loading, solid temperature where it leaves, fluid temperature at $z = L$, $y_{CO_2}$ at the gas outlet |
| Cooling without gas | Solid, tube and fluid temperatures |

??? example "Other quantities, with `qoi_fn`"

    ```python
    import numpy as np

    def outlet_temperature(b, sol):
        Ts = np.asarray(sol.ys[-1]).reshape(-1, b.N)[b.spec.block("Ts")]
        return {"Ts(z=0) [K]": float(Ts[0])}

    values, gcis = mesh_study(Pipeline(d), qoi_fn=outlet_temperature)
    ```

??? example "GCI of any three values, with `gci_celik`"

    ```python
    from pyMBTSA import gci_celik

    g = gci_celik({50: 0.171193, 100: 0.169291, 200: 0.168354})
    g["gci21"], g["p"], g["phi_ext"]
    ```

## References

- Celik, I. B. et al. (2008). Procedure for estimation and reporting of uncertainty due to discretization in CFD applications. Journal of Fluids Engineering 130, 078001. <https://doi.org/10.1115/1.2960953>
