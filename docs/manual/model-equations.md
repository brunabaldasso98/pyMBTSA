# Model equations

This page presents the model of a zone: the assumptions, the mass and energy balances, the
boundary and initial conditions, and the nomenclature. All zones share the same balances
and differ in the boundary conditions and in the exchanger. The correlations, isotherms and
exchangers that close the balances are in [Correlations](../library/correlations.md),
[Materials](../library/materials.md) and [Equipment](../library/equipment.md).

## Assumptions

**All zones**

- One-dimensional, axial model.
- Gas rises and solid descends.
- Spherical, homogeneous particles with constant properties.
- Solid in plug flow at constant velocity.
- Ideal gas.
- Gas in axially dispersed plug flow.
- Constant pressure.
- Quasi-steady gas velocity.
- Danckwerts condition at the gas inlets.
- No viscous dissipation, compression work or radiation.
- Gas–solid mass transfer by the linear driving force (LDF) model.
- Dry CO₂/N₂ gas by default.
- Other gas species declared in `case.species`.

**Adsorption**

- No exchanger.
- Heat lost to the ambient through the side wall.
- Optional fixed packing.

**Zones with exchanger**

- No heat loss to the surroundings.
- Fluid in plug flow along its path, projected on the zone height.
- Exchanger wall between fluid and bed, without axial conduction.
- Fluid and wall balances solved only in these zones.
- Tubes exchange heat with the bed through the gas only.

## Mass balances

| Balance | Equation |
|---|---|
| Solid | $\displaystyle \frac{\partial q_i}{\partial t} = -v_s\frac{\partial q_i}{\partial z} + K_{LDF,i}(q_i^* - q_i)$ |
| Gas | $\displaystyle \frac{\partial C_i}{\partial t} = -\frac{\partial (vC_i)}{\partial z} + \frac{\partial}{\partial z}\left(C_TD_{ax}\frac{\partial y_i}{\partial z}\right) - \frac{\varepsilon_s\rho_s}{\varepsilon}K_{LDF,i}(q_i^* - q_i)$ |
| Continuity | $\displaystyle \frac{\partial (vC_T)}{\partial z} = -\frac{\varepsilon_s\rho_s}{\varepsilon}\sum_{i=1}^{N_c} K_{LDF,i}(q_i^* - q_i)$ |

## Energy balances

| Balance | Equation |
|---|---|
| Gas | $\displaystyle \begin{aligned} \frac{\partial T_g}{\partial t} = {}& -v\frac{\partial T_g}{\partial z} + \frac{1}{\rho_gc_{p,g}}\frac{\partial}{\partial z}\left(\lambda_{ax}\frac{\partial T_g}{\partial z}\right) \\ & + \frac{h_{gs}a_{sg}(T_s - T_g) + h_{gw}a_{gw}(T_w - T_g)}{\varepsilon\rho_gc_{p,g}} \end{aligned}$ |
| Solid | $\displaystyle \begin{aligned} \varepsilon_s\rho_sc_{p,s}\frac{\partial T_s}{\partial t} = {}& -\varepsilon_s\rho_sc_{p,s}v_s\frac{\partial T_s}{\partial z} + h_{gs}a_{sg}(T_g - T_s) + h_{sw}a_{sw}(T_w - T_s) \\ & + \varepsilon_s\rho_s \sum_{i} (-\Delta H_i)K_{LDF,i}(q_i^* - q_i) \end{aligned}$ |
| Exchanger fluid | $\displaystyle \frac{\partial T_f}{\partial t} = -v_f\frac{L_z}{L_x}\frac{\partial T_f}{\partial z} - \frac{h_{ft}a_{ft}}{\rho_fc_{p,f}}(T_f - T_w)$ |
| Exchanger wall | $\displaystyle \varepsilon_w\rho_mc_{p,w}\frac{\partial T_w}{\partial t} = a_{wl}\left[h_{gw}(T_g - T_w) + h_{sw}(T_s - T_w)\right] + a_{wf}h_{ft}(T_f - T_w)$ |

## Auxiliary relations

| Relation | Equation |
|---|---|
| Total concentration | $C_T = \dfrac{P}{R\,T_g}$ |
| Balance species | $C_{bal} = C_T - \sum_i C_i$, over the explicit species |
| Solid volume fraction | $\varepsilon_s = 1 - \varepsilon - \varepsilon_r$ |
| Gas–solid area | $a_{sg} = \dfrac{6\,\varepsilon_s}{d_p}$ |
| Wall volume fraction | $\varepsilon_w = \dfrac{V_w}{V_{zone}}$ |

## Boundary conditions

The gas enters at the bottom, $z = 0$, and the solid at the top, $z = L$. The conditions
adopted in each zone, at each end of the bed, are:

| Zone | Variable | $z = 0$ | $z = L$ |
|---|---|---|---|
| **Adsorption** | $C_i$ | $\dfrac{\partial C_i}{\partial z} = \dfrac{v}{D_{ax}}\,(C_i - C_{i,feed})$ | $\dfrac{\partial C_i}{\partial z} = 0$ |
|  | $T_g$ | $\dfrac{\partial T_g}{\partial z} = \dfrac{v\,\rho_g\,c_{p,g}}{\lambda_{ax}}\,(T_g - T_{feed})$ | $\dfrac{\partial T_g}{\partial z} = 0$ |
|  | $q_i$ | — | $q_i = q_{i,in}$ |
|  | $T_s$ | — | $T_s = T_{s,in}$ |
|  | $T_f$ | — | — |
| **Preheating and desorption** | $C_i$ | $\dfrac{\partial C_i}{\partial z} = 0$ | $\dfrac{\partial C_i}{\partial z} = 0$, or $C_i = \dfrac{y_{i,top}\,P}{R\,T_{g,top}}$ with gas entering the top |
|  | $T_g$ | $\dfrac{\partial T_g}{\partial z} = 0$ | $\dfrac{\partial T_g}{\partial z} = 0$, or $T_g = T_{g,top}$ with gas entering the top |
|  | $q_i$ | — | $q_i = q_{i,in}$ |
|  | $T_s$ | — | $T_s = T_{s,in}$ |
|  | $T_f$ | $T_f = T_{f,in}$ | — |
| **Precooling and cooling** | $C_i$ | $\dfrac{\partial C_i}{\partial z} = \dfrac{v}{D_{ax}}\,(C_i - C_{i,in})$ | $\dfrac{\partial C_i}{\partial z} = 0$ |
|  | $T_g$ | $\dfrac{\partial T_g}{\partial z} = \dfrac{v\,\rho_g\,c_{p,g}}{\lambda_{ax}}\,(T_g - T_{g,in})$ | $\dfrac{\partial T_g}{\partial z} = 0$ |
|  | $q_i$ | — | $q_i = q_{i,in}$ |
|  | $T_s$ | — | $T_s = T_{s,in}$ |
|  | $T_f$ | $T_f = T_{f,in}$ | — |

The gas velocity follows from the continuity equation, which needs one condition per zone:

| Zone | End | Condition | Key |
|---|---|---|---|
| Adsorption | $z = 0$ | $v\,C_T = \dfrac{\dot n_{feed}}{\varepsilon\,A}$ | `adsorption.gas.inlet` |
| Preheating | $z = 0$ | $v = v_s$ | `preheating.gas.bottom: moves_with_solid` |
| Preheating | $z = 0$ | $v = 0$ | `preheating.gas.bottom: wall` |
| Desorption | $z = L$ | $v\,C_T = v_s\,C_{T,carried}$ | `desorption.gas.top: moves_with_solid` |
| Desorption | $z = L$ | $v\,C_T = -\dfrac{r\,\dot n_{feed}}{\varepsilon\,A}$, with $r$ = `top_feed_ratio` | `desorption.gas.top: feed` |
| Desorption | $z = L$ | $v = 0$ | `desorption.gas.top: wall` |
| Precooling | $z = 0$ | $v\,C_T = \dfrac{\dot n_{in}}{\varepsilon\,A}$ | `precooling.gas.inlet` |
| Cooling | $z = 0$ | $v\,C_T = \dfrac{\dot n_{purge}}{\varepsilon\,A}$ | `cooling.gas.purge` |

## Initial conditions

The profiles start uniform along the bed, as in a unit already in operation. In the
preheating and desorption, which have no gas feed, the bed starts with the gas carried in
the voids of the solid, with its concentration taken at the temperature of the entering
solid:

| Variable | Adsorption | Preheating | Desorption | Precooling | Cooling |
|---|---|---|---|---|---|
| $C_i$ | See below | $y_{i,0}\,P/(R\,T_{s,in})$ | See below | $C_{i,in}$ | $C_{i,in}$ |
| $q_i$ | $q_{i,in}$ | $q_{i,in}$ | $q_{i,in}$ | $q_{i,in}$ | $q_{i,in}$ |
| $T_g$ | $T_{feed}$ | $T_{s,in}$ | $T_{s,in}$ | $T_{g,in}$ | $T_{g,in}$ |
| $T_s$ | $T_{s,in}$ | $T_{s,in}$ | $T_{s,in}$ | $T_{s,in}$ | $T_{s,in}$ |
| $T_f$ | $T_{f,in}$ | $T_{f,in}$ | $T_{f,in}$ | $T_{f,in}$ | $T_{f,in}$ |
| $T_w$ | $T_{s,in}$ | $T_{s,in}$ | $T_{s,in}$ | $T_{s,in}$ | $T_{s,in}$ |

The wall and fluid rows apply only to zones with an exchanger. With plate exchangers, $T_w$
starts at $T_{s,in}$ only in the first pass and then at the wall profile of the previous
pass. The initial gas of the zones and the initial bed temperature are chosen in the input
file:

| Key | Value | Initial concentration |
|---|---|---|
| `numerics.initial_condition` | `feed` | $C_i = C_{i,feed}$ |
| `numerics.initial_condition` | `equilibrium` | In equilibrium with the entering solid, $q_i^*(C_i, T_{s,in}) = q_{i,in}$; only with one explicit gas species |
| `numerics.initial_bed_T_C` | float | Adsorption: $T_s$ starts at this temperature, except at the solid inlet; without the key, at $T_{s,in}$ |
| `numerics.initial_gas_y_<sp>.preheating` | float | $C_i = y_{i,0}\,P/(R\,T_{s,in})$ |
| `numerics.initial_gas_y_<sp>.desorption` | float | $C_i = y_{i,0}\,P/(R\,T_{s,in})$ |
| `numerics.initial_gas_y_<sp>.desorption` | `carried` | $C_i = C_{i,carried}$ |

## Nomenclature

| Symbol | Meaning | Unit |
|---|---|---|
| $A$ | Bed cross-section of the zone | m² |
| $a_{ft}$ | Wall–fluid area per fluid volume | m²/m³ |
| $a_{gw}$ | Gas–wall area per bed volume | m²/m³ |
| $a_{sg}$ | Gas–solid area per bed volume | m²/m³ |
| $a_{sw}$ | Solid–wall area per bed volume | m²/m³ |
| $a_{wf}$ | Wall–fluid area per zone volume | m²/m³ |
| $a_{wl}$ | Wall–bed area per zone volume | m²/m³ |
| $C_{bal}$ | Gas concentration of the balance species | mol/m³ |
| $C_i$ | Gas concentration of species $i$ | mol/m³ |
| $C_{i,carried}$ | Gas concentration carried by the entering solid | mol/m³ |
| $C_{i,feed}$ | Gas concentration of the feed | mol/m³ |
| $C_{i,in}$ | Gas concentration entering the bottom | mol/m³ |
| $C_T$ | Total gas concentration | mol/m³ |
| $C_{T,carried}$ | Total gas concentration carried by the entering solid | mol/m³ |
| $c_{p,f}$ | Heat capacity of the fluid | J/(kg·K) |
| $c_{p,g}$ | Heat capacity of the gas | J/(kg·K) |
| $c_{p,s}$ | Heat capacity of the solid | J/(kg·K) |
| $c_{p,w}$ | Heat capacity of the wall | J/(kg·K) |
| $D_{ax}$ | Axial dispersion coefficient | m²/s |
| $d_p$ | Particle diameter | m |
| $\Delta H_i$ | Heat of adsorption | J/mol |
| $\varepsilon$ | Bed void fraction | – |
| $\varepsilon_r$ | Packing volume fraction | – |
| $\varepsilon_s$ | Solid volume fraction | – |
| $\varepsilon_w$ | Exchanger wall volume fraction | – |
| $h_{ft}$ | Wall–fluid coefficient | W/(m²·K) |
| $h_{gs}$ | Gas–solid coefficient | W/(m²·K) |
| $h_{gw}$ | Gas–wall coefficient | W/(m²·K) |
| $h_{sw}$ | Solid–wall coefficient | W/(m²·K) |
| $K_{LDF,i}$ | LDF coefficient | 1/s |
| $L$ | Height of the zone | m |
| $L_x$ | Path length of the exchanger fluid | m |
| $L_z$ | Height of the zone, in the fluid balance | m |
| $\lambda_{ax}$ | Axial thermal conductivity of the gas | W/(m·K) |
| $N_c$ | Number of explicit gas species | – |
| $\dot n_{feed}$ | Molar flow of the feed | mol/s |
| $\dot n_{in}$ | Molar flow of the gas entering the bottom | mol/s |
| $\dot n_{purge}$ | Molar flow of the purge | mol/s |
| $P$ | Total pressure | Pa |
| $q_i$ | Loading | mol/kg |
| $q_i^*$ | Equilibrium loading | mol/kg |
| $q_{i,in}$ | Loading of the solid arriving at the top | mol/kg |
| $R$ | Gas constant | J/(mol·K) |
| $\rho_f$ | Fluid density | kg/m³ |
| $\rho_g$ | Gas density | kg/m³ |
| $\rho_m$ | Wall material density | kg/m³ |
| $\rho_s$ | Particle density | kg/m³ |
| $T_f$ | Fluid temperature | K |
| $T_{f,in}$ | Fluid inlet temperature | K |
| $T_{feed}$ | Feed temperature | K |
| $T_g$ | Gas temperature | K |
| $T_{g,in}$ | Gas temperature entering the bottom | K |
| $T_s$ | Solid temperature | K |
| $T_{s,in}$ | Temperature of the solid arriving at the top | K |
| $T_w$ | Wall temperature | K |
| $V_w$ | Volume of the exchanger wall | m³ |
| $V_{zone}$ | Volume of the zone | m³ |
| $v$ | Interstitial gas velocity | m/s |
| $v_f$ | Fluid velocity along its path | m/s |
| $v_s$ | Solid velocity, negative downwards | m/s |
| $y_i$ | Gas mole fraction | – |
| $y_{i,0}$ | Initial gas mole fraction | – |
| $z$ | Axial coordinate, from the bottom | m |
