# Correlations

The closures of the bed are chosen in the `model` block of the input file, while those of
the exchangers are described in [Equipment](equipment.md), the isotherms and kinetics in
[Materials](materials.md), and the functions in the
[API reference](../reference/api/correlations.md). A typical `model` block reads:

```yaml
model:
  reynolds: gas
  axial_dispersion: wakao
  dispersion_form: mole_fraction
  thermal_dispersion: wakao
  h_gas_particle: wakao
  ldf: arrhenius
  feed_inlet: danckwerts
```

Each key selects one closure:

| Key | Options | Sets |
|---|---|---|
| `reynolds` | `gas`, `relative` | Velocity in $Re$, $u$ or $u - v_s$ |
| `axial_dispersion` | `taylor_aris`, `wakao` | $D_{ax}$ |
| `dispersion_form` | `mole_fraction`, `concentration` | Variable under dispersion, $y_i$ or $C_i$ |
| `thermal_dispersion` | `taylor_aris`, `wakao` | $\lambda_{ax}$ |
| `h_gas_particle` | `gunn`, `wakao`, `akiyama` | $h_{gs}$ |
| `ldf` | `empirical`, `arrhenius`, `lumped` | $K_{LDF}$, in [Materials](materials.md#ldf-coefficient) |
| `feed_inlet` | `danckwerts`, `velocity` | Gas inlet condition |

## Axial dispersion and conduction

Both are per gas volume, and each tab gives one option:

=== "wakao"

    | Quantity | Equation |
    |---|---|
    | Axial dispersion | $\displaystyle D_{ax} = \frac{D_{AB}}{\varepsilon}(20 + 0.5\,Sc\,Re)$ |
    | Axial conduction | $\displaystyle \lambda_{ax} = \frac{k_g}{\varepsilon}(7 + 0.5\,Pr\,Re)$ |

=== "taylor_aris"

    | Quantity | Equation | Range |
    |---|---|---|
    | Axial dispersion | $\displaystyle D_{ax} = D_{AB} + \frac{v^2d_p^2}{192D_{AB}}$ | |
    | Axial conduction | $\displaystyle \lambda_{ax} = k_g + \frac{(\rho_gc_{p,g}vd_p)^2}{192k_g}$ | $Re < 2000$ |
    | | $\lambda_{ax} = k_g + 0.05\rho_gc_{p,g}vd_p\sqrt{Re}$ | $Re > 3000$ |

    Between $Re = 2000$ and $Re = 3000$, $\lambda_{ax}$ is interpolated linearly.

## Gas–solid heat transfer

The coefficient is $h_{gs} = Nu\,k_g/d_p$ for every option, and the options differ in the
Nusselt number:

| `h_gas_particle` | Nusselt number |
|---|---|
| `gunn` | $Nu = (7 - 10\varepsilon + 5\varepsilon^2)(1 + 0.7Re^{0.2}Pr^{1/3}) + (1.33 - 2.4\varepsilon + 1.2\varepsilon^2)Re^{0.7}Pr^{1/3}$ |
| `wakao` | $Nu = 2 + 1.1Re^{0.6}Pr^{1/3}$ |
| `akiyama` | $Nu = 2 + 0.39Re^{0.5}Pr^{1/3}$, for moving beds |

## Dimensionless numbers

The velocity $v_{Re}$ is the superficial gas velocity $u = \varepsilon v$ with
`reynolds: gas` and $u - v_s$ with `reynolds: relative`; only the convective term of
`taylor_aris` uses the interstitial velocity $v$:

| Number | Definition |
|---|---|
| Reynolds | $Re = \rho_g\lvert v_{Re}\rvert d_p/\mu_g$ |
| Prandtl | $Pr = c_{p,g}\mu_g/k_g$ |
| Schmidt | $Sc = \mu_g/(\rho_g D_{AB})$ |

## Gas properties

The gas properties are computed for CO₂ and N₂ from built-in coefficients, and for other
species from the `gases` block of the input file:

| Property | Equation |
|---|---|
| Density | $\displaystyle \rho_g = \frac{PM_g}{RT_g}$ |
| Heat capacity, Shomate, $\tau = T/1000$ | $\displaystyle c_{p,i} = A + B\tau + C\tau^2 + D\tau^3 + \frac{E}{\tau^2}$ |
| Viscosity and thermal conductivity | $\displaystyle \psi_i = \frac{C_1T^{C_2}}{1 + C_3/T + C_4/T^2}$ |
| Molecular diffusivity, Chapman–Enskog | $\displaystyle D_{AB} = \frac{0.0018583\,T_g^{3/2}\sqrt{1/M_A + 1/M_B}}{P\sigma_{AB}^2\Omega_D}$ |

The constant 0.0018583 gives $D_{AB}$ in cm²/s with $T_g$ in K, $P$ in atm, $M_A$ and $M_B$
in g/mol and $\sigma_{AB}$ in Å, and the library converts the result to m²/s.

## Nomenclature

The symbols of this page are listed below; the others are those of
[Model equations](../manual/model-equations.md#nomenclature).

| Symbol | Meaning | Unit |
|---|---|---|
| $D_{AB}$ | Molecular diffusivity | m²/s |
| $k_g$ | Gas thermal conductivity | W/(m·K) |
| $M_A$ | Molar mass of species A | g/mol |
| $M_B$ | Molar mass of species B | g/mol |
| $M_g$ | Molar mass of the gas | kg/mol |
| $\mu_g$ | Gas viscosity | Pa·s |
| $\Omega_D$ | Collision integral for diffusion | – |
| $\psi_i$ | Viscosity or thermal conductivity of species $i$ | Pa·s, W/(m·K) |
| $\sigma_{AB}$ | Collision diameter | Å |
