# Materials

Each sorbent is a YAML file in `materials/` or a `material` block in the input file. The
function `load_material` reads one alone, to inspect it outside a case:

```python
from pyMBTSA.properties.sorbent import load_material

mat = load_material("activated_carbon_blucher", isotherm="virial")
```

The library ships two sorbents:

<div class="grid cards" markdown>

-   :material-grain:{ .lg .middle } **Activated carbon**

    ---

    `activated_carbon_blucher` · Virial isotherm · Arrhenius kinetics

    Mondino et al. (2022)

-   :material-hexagon-multiple-outline:{ .lg .middle } **Zeolite 13X**

    ---

    `zeolite_13x_mondino2019` · Virial isotherm · Arrhenius kinetics

    Mondino et al. (2019)

</div>

A material file is organized in the blocks below:

| Block | Keys |
|---|---|
| `particle` | `dp_m`, `rho_particle_kg_m3`, `cp_J_kgK`, `eps_particle`, `sphericity`, `tortuosity`, `pore_radius_m`, `thermal_conductivity_W_mK` |
| `isotherms` | Named fits, each with `model` (`sips` or `virial`), `source`, fit range and parameters per species |
| `heat_of_adsorption` | `model` and parameters |
| `kinetics` | `model` and parameters per species |

## Isotherm

The fit used in a case is chosen by `case.isotherm`:

=== "Virial"

    | Quantity | Equation |
    |---|---|
    | Isotherm | $\displaystyle K_{H,i}P_i = q_i^*\exp(\theta_i)$ |
    | Henry constant | $\displaystyle K_{H,i} = K_{H\infty,i}\exp\left(-\frac{\Delta H_i}{RT_s}\right)$ |
    | Exponent | $\displaystyle \theta_i = \tfrac{1}{2}\left(A_iq_T^* + \sum_j A_jq_j^*\right) + \tfrac{1}{3}\left(B_i(q_T^*)^2 + 2q_T^*\sum_j B_jq_j^*\right) + \tfrac{1}{4}\left(C_i(q_T^*)^3 + 3(q_T^*)^2\sum_j C_jq_j^*\right)$ |
    | Total loading | $\displaystyle q_T^* = \sum_j q_j^*$ |
    | Coefficients | $\displaystyle A_i = A_{0,i} + \frac{A_{1,i}}{T_s}, \qquad B_i = B_{0,i} + \frac{B_{1,i}}{T_s}, \qquad C_i = C_{0,i} + \frac{C_{1,i}}{T_s}$ |
    | Units | $P_i$ in bar and $q$ in mol/kg; $K_{H\infty,i}$ is given as `KH_inf_mol_kg_bar` or `KH_inf_mol_kg_kPa`, converted to bar; $C_{0,i}$ and $C_{1,i}$ are optional and zero by default |

    !!! tip "Tabulated isotherm"

        The isotherm is implicit in $q_i^*$, so the library solves it once and tabulates it in
        $T_s$ for each pressure, with the settings of `numerics.virial_table`.

=== "Sips"

    | Quantity | Equation |
    |---|---|
    | Isotherm | $\displaystyle q_i^* = \frac{q_{m,i}(b_iP_i)^{n_i}}{1 + \sum_j (b_jP_j)^{n_j}}$, with $P_i$ in bar and $b_i$ in 1/bar |
    | Affinity | $\displaystyle b_i = b_{0,i}\exp\left[\frac{Q_i}{R}\left(\frac{1}{T_s} - \frac{1}{T_0}\right)\right]$ |
    | Capacity | $\displaystyle q_{m,i} = q_{m0,i}\exp\left[\chi_{0,i}\left(1 - \frac{T_s}{T_0}\right)\right]$ |
    | Heterogeneity | $\displaystyle n_i = n_{0,i} + \kappa_i\left(1 - \frac{T_0}{T_s}\right)$ |

    A Sips fit is written in one of two forms:

    | Form | Keys | Isotherm |
    |---|---|---|
    | Extended | `model: sips`, `mixing: extended`, `T_ref_K` and `parameters` per species | Every adsorbing species in the denominator; those of `independent_species` follow their pure Sips |
    | Per species | `species`, with `model: sips` or `sips_extended` for each species | `sips` is the pure isotherm; `sips_extended` sums the species of `competes_with`, itself included |

    ??? example "Modifiers"

        In the form per species, `modifiers` makes a parameter a function of the loading of
        another adsorbing species, $p\,(1 - f)^m$ with $f = q_{by}/q_{sat}$, applied before
        the temperature laws:

        ```yaml
        modifiers:
          - by: H2O
            q_sat_mol_kg: <q_sat>
            f_max: <f_max>
            exponents: {b0: <m_b0>, qm0: <m_qm0>}
        ```

        Above `f_max` the run warns that the fit is extrapolated, and $f \ge 1$ is an error.
        A competitor that does not adsorb in the case drops out of the sum.

The parameters are read for the adsorbing species of the case, CO₂ and N₂ by default:

| Situation | Result |
|---|---|
| Adsorbing species missing from a block | Error naming the block, the species and the key |
| Species of the material that does not adsorb in the case | Left out, with a message in the log |
| Key the reader does not know | Error |
| Virial isotherm with species other than CO₂ and N₂ | Error, since the Virial fits are binary |

## Heat of adsorption

| `heat_of_adsorption.model` | Heat of adsorption |
|---|---|
| `zero_coverage` | Constant, equal to the Virial value |
| `loading_quadratic` | $\Delta H_i = -\Delta H_{0,i} + R(a_{1,i}q_i + b_{1,i}q_i^2)$ |

## LDF coefficient

The form of the LDF coefficient is chosen by `model.ldf`:

=== "arrhenius"

    $$
    K_{LDF,i} = 15\frac{D_{c0,i}}{r_c^2}\exp\left(-\frac{E_{a,i}}{RT_g}\right)
    $$

=== "empirical"

    $$
    K_{LDF,i} = K_{0,i} + \frac{dK_i}{dT}T_g
    $$

=== "lumped"

    | Quantity | Equation |
    |---|---|
    | LDF coefficient | $\displaystyle \frac{1}{K_{LDF,i}} = \frac{r_p^2(\varepsilon_p + \rho_s\partial q_i^*/\partial C_i)}{15\varepsilon_pD_{p,i}} + \frac{1}{15(D_{c0,i}/r_c^2)\exp(-E_{a,i}/RT_g)} + \frac{r_p(\varepsilon_p + \rho_s\partial q_i^*/\partial C_i)}{3k_{f,i}}$ |
    | Macropore diffusivity | $\displaystyle \frac{1}{D_{p,i}} = \tau\left(\frac{1}{D_{m,i}} + \frac{1}{D_{K,i}}\right)$ |
    | Knudsen diffusivity | $\displaystyle D_{K,i} = \frac{2}{3}r_{pore}\sqrt{\frac{8RT_g}{\pi M_i}}$ |
    | Film coefficient | $\displaystyle k_{f,i} = \frac{Sh\,D_{m,i}}{d_p}, \qquad Sh = 2 + 1.1Re^{0.6}Sc^{1/3}$ |

## References

- Mondino, G. et al. (2019). Moving bed temperature swing adsorption for CO₂ capture from a natural gas combined cycle power plant. International Journal of Greenhouse Gas Control 85, 58–70. <https://doi.org/10.1016/j.ijggc.2019.03.021>
- Mondino, G. et al. (2022). Evaluation of MBTSA technology for CO₂ capture from waste-to-energy plants. International Journal of Greenhouse Gas Control 118, 103685. <https://doi.org/10.1016/j.ijggc.2022.103685>
