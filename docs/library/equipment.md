# Equipment

The `equipment` block gives the bed geometry and the heat exchanger of each zone, and the
exchanger sets which wall coefficients enter the energy balances of the zone. For the
desorption, for example:

```yaml
equipment:
  tube: {outer_side_m: 8.0e-3, inner_diameter_m: 6.0e-3, wall_density_kg_m3: 4420.0,
         wall_cp_J_kgK: 526.0, alpha_gt_m2_m3: 229.0, graetz_length_m: 0.6}
  desorption:
    height_m: 0.8
    diameter_m: 13.3
    bed_void_fraction: 0.5
    exchanger: {type: tubes, tube: tube, path_length_over_height: 150.0}
```

Four types of exchanger are available, each in the zones where it applies:

<div class="grid cards" markdown>

-   :material-pipe:{ .lg .middle } **[`tubes`](#tubes)**

    ---

    Liquid in square tubes · preheating, desorption, precooling, cooling

-   :material-view-sequential-outline:{ .lg .middle } **[`baffle_plates`](#plates)**

    ---

    Hot gas in baffled hollow plates · desorption

-   :material-sine-wave:{ .lg .middle } **[`coil_plates_oil`](#plates)**

    ---

    Oil in a coil inside the plates, without gas phase · cooling

-   :material-wall:{ .lg .middle } **[`none`](#side-wall)**

    ---

    No exchanger, with an optional side-wall loss · adsorption

</div>

## Tubes { #tubes }

The tubes exchange heat with the bed through the gas only, so $h_{gw} = h_{gt}$ and
$h_{sw} = 0$. The exchanger is set by the keys below:

| Key | Options | Meaning |
|---|---|---|
| `model.h_sorbent_tube` | `correlation: mondino_eq11`, `a`, `b`, `k_g_W_mK` | Bed–tube correlation and its parameters; all four keys are required |
| `model.water_film.mode` | `correlation`, `fixed` | Film coefficient inside the tubes |
| `model.water_film.h_W_m2K` | Number | Film coefficient, with `fixed` |
| `model.film_velocity_m_s` | `{<zone>: number}` for each tube zone | Superficial gas velocity of the film Reynolds number of `ldf: lumped`; required with `lumped` and refused otherwise |

| Quantity | Equation | Range |
|---|---|---|
| Bed–tube coefficient | $\displaystyle Nu = \frac{h_{gt}s}{k_g} = a\,Pe^{b}, \qquad Pe = \frac{\rho_b c_{p,s}\lvert v_s\rvert s}{k_g}$ | |
| Water film, laminar | $\displaystyle Nu_f = 3.66 + \frac{0.065\,Gz}{1 + 0.04\,Gz^{2/3}}$ | $Re_f < 2300$ |
| Water film, turbulent | $\displaystyle Nu_{turb} = \frac{(f/8)(Re_f - 1000)Pr_f}{1 + 12.7\sqrt{f/8}(Pr_f^{2/3} - 1)}$ | $Re_f > 4000$ |

Between $Re_f = 2300$ and $Re_f = 4000$, the film coefficient is interpolated linearly.

| Symbol | Meaning |
|---|---|
| $Gz$ | Graetz number, $(d/L)\,Re_f\,Pr_f$ |
| $h_{gt}$ | Bed–tube coefficient |
| $\rho_b$ | Bulk density of the bed, $(1 - \varepsilon - \varepsilon_r)\rho_s$ |
| $s$ | Outer side of the square tube |

## Plates { #plates }

The plate exchangers of the desorption and of the cooling are set by the keys below:

| Key | Options | Meaning |
|---|---|---|
| `desorption.h_wall_solid` | Number, `kim2016` | Solid–plate coefficient of the desorption |
| `desorption.a_h` | Number | Empirical factor of `kim2016`, from 0.7 to 0.9 |
| `cooling.h_wall_solid_W_m2K` | Number | Solid–plate coefficient of the cooling |
| `penetration_k_W_mK` | Number | Conductivity of the penetration model, in the exchanger |

Each tab gives the correlations of one side of the plates:

=== "Gas side"

    | Quantity | Equation | Range |
    |---|---|---|
    | Gas–plate, laminar | $Nu_{gw} = 7.54$ | $Re_c < 2300$ |
    | Gas–plate, turbulent | $Nu_{gw} = Nu_{turb}, \qquad f = (0.790\ln Re_c - 1.64)^{-2}$ | $Re_c > 4000$ |
    | Heating gas in the baffles | $\displaystyle Nu = 0.471Re^{0.5}Pr^{0.33}\left(\frac{\mu_b}{\mu_w}\right)^{0.14}$ | $Re \le 400$ |
    | | $\displaystyle Nu = 0.1Re^{0.76}Pr^{0.33}\left(\frac{\mu_b}{\mu_w}\right)^{0.14}$ | $Re \ge 1000$ |

    Between the laminar and turbulent ranges, $Nu$ is interpolated linearly.

=== "Solid side"

    | Quantity | Equation |
    |---|---|
    | Desorption, `kim2016` | $\displaystyle h_{sw} = 2\sqrt{\frac{k_{pa}\rho_s c_{p,s}(1-\varepsilon)}{\pi\tau_p}}, \qquad k_{pa} = (3.58 - 2.5\varepsilon)k_g\left(\frac{k_s}{k_g}\right)^{0.46(1-\varepsilon)}$ |
    | Packet residence time | $\displaystyle \tau_p = 0.44X^{0.14}\left(\frac{d_p}{d_h}\right)^{0.225}, \qquad X = \frac{9.8\,d_p}{v_{mf}^2(u/v_{mf} - a_h)^2}$ |
    | Cooling, penetration model | $\displaystyle h_{sw} = \frac{2}{\sqrt{\pi}}\sqrt{\frac{k\rho_b c_{p,s}\lvert v_s\rvert}{d_p}}$ |

=== "Oil in the coil"

    | Quantity | Equation | Range |
    |---|---|---|
    | Oil film | $Nu_f = 3.66$ | $Gz < 0.05$ |
    | | $\displaystyle Nu_f = 3.66 + \frac{0.0668\,Gz}{1 + 0.04\,Gz^{2/3}}$ | $Gz \ge 0.05$, $Re_f < 2300$ |
    | | $Nu_f = Nu_{turb}$ | $Re_f > 4000$ |

    Between $Re_f = 2300$ and $Re_f = 4000$, $Nu_f$ is interpolated linearly.

=== "Symbols and sources"

    | Symbol | Meaning |
    |---|---|
    | $d_h$ | Hydraulic diameter of the channel, twice the plate gap |
    | $k_{pa}$ | Conductivity of the particle packet |
    | $k_s$ | Particle thermal conductivity |
    | $Re_c$ | Channel Reynolds number, $\rho_g\lvert v\rvert d_h/\mu_g$ |
    | $\tau_p$ | Residence time of the packet at the plate |
    | $v_{mf}$ | Minimum fluidization velocity, from the Ergun equation |

    | Correlation | Source |
    |---|---|
    | Gas–plate | Shah and London (1978); Gnielinski (1976) |
    | Solid–plate, `kim2016` | Kim et al. (2016); Baskakov et al. (1973) |
    | Heating gas in the baffles | Kakaç et al. (2012) |
    | Oil in the coil | Hausen (1943) |

## Side wall of the adsorption { #side-wall }

The adsorption has no exchanger, but its side wall can lose heat through an overall
coefficient:

| Key | Options | Meaning |
|---|---|---|
| `adsorption.side_wall_U` | `adiabatic`, number, `correlation` | Overall coefficient of the side wall, in W/(m²·K) |

| Quantity | Equation | Range |
|---|---|---|
| Overall coefficient, `correlation` | $\displaystyle U = \left(\frac{1}{h_{in}} + \frac{e_w}{k_w}\right)^{-1}$ | |
| Gas film, laminar | $Nu_{lam} = 7.541(1 - 2.610\alpha + 4.970\alpha^2 - 5.141\alpha^3 + 2.232\alpha^4)$ | $Re < 2300$ |
| Gas film, turbulent | Gnielinski, with $f = (1.82\log_{10}Re - 1.64)^{-2}$ | $Re > 4000$ |

Between $Re = 2300$ and $Re = 4000$ the film coefficient is interpolated linearly, and the
gas film follows Shah and London (1978) and Gnielinski (1976).

| Symbol | Meaning |
|---|---|
| $\alpha$ | Aspect ratio of the rectangular duct |
| $e_w$ | Wall thickness |
| $h_{in}$ | Gas film coefficient inside the wall |
| $k_w$ | Wall conductivity |

## References

- Baskakov, A. P., Berg, B. V., Vitt, O. K., Filippovsky, N. F., Kirakosyan, V. A., Goldobin, J. M. and Maskaev, V. K. (1973). Heat transfer to objects immersed in fluidized beds. *Powder Technology*, 8(5–6), 273–282. <https://doi.org/10.1016/0032-5910(73)80042-6>
- Gnielinski, V. (1976). New equations for heat and mass transfer in turbulent pipe and channel flow. *International Chemical Engineering*, 16, 359–368.
- Hausen, H. (1943). Darstellung des Wärmeüberganges in Rohren durch verallgemeinerte Potenzbeziehungen. *VDI-Zeitschrift, Beiheft Verfahrenstechnik*, 4, 91–98.
- Kakaç, S., Liu, H. and Pramuanjaroenkij, A. (2012). *Heat Exchangers: Selection, Rating, and Thermal Design*, 3rd ed. CRC Press, Boca Raton.
- Kim, H., Miller, D. C., Modekurti, S., Omell, B., Bhattacharyya, D. and Zitney, S. E. (2016). Mathematical modeling of a moving bed reactor for post-combustion CO₂ capture. *AIChE Journal*, 62(11), 3899–3914. <https://doi.org/10.1002/aic.15289>
- Shah, R. K. and London, A. L. (1978). *Laminar Flow Forced Convection in Ducts: A Source Book for Compact Heat Exchanger Analytical Data*. Academic Press.
