# Correlations

Functions of the closure relations. The [Correlations](../../library/correlations.md) page gives the one each zone uses and how to choose it in the input file.

```python
from pyMBTSA.correlations import adsorption, heat_transfer, mass_transfer, momentum
```

## Adsorption

| Name | Description |
|---|---|
| [`adsorption_enthalpy(...)`](generated/pyMBTSA.correlations.adsorption.adsorption_enthalpy.md) | Heat of adsorption with a quadratic loading correction [J/mol] |
| [`regularized_power(...)`](generated/pyMBTSA.correlations.adsorption.regularized_power.md) | Power `u**n` with a linear tail below `u_min` [-] |
| [`modifier_factors(...)`](generated/pyMBTSA.correlations.adsorption.modifier_factors.md) | Factors of the isotherm modifiers |
| [`modifier_fractions(...)`](generated/pyMBTSA.correlations.adsorption.modifier_fractions.md) | Fraction `f = q_by/q_sat` of each modifier [-] |
| [`adsorption_isotherms(...)`](generated/pyMBTSA.correlations.adsorption.adsorption_isotherms.md) | Equilibrium loadings by the Sips isotherms, with temperature-dependent parameters [mol/kg] |
| [`heat_of_adsorption(...)`](generated/pyMBTSA.correlations.adsorption.heat_of_adsorption.md) | Heat of adsorption of one species, by the isotherm of the zone [J/mol] |
| [`equilibrium_loadings(...)`](generated/pyMBTSA.correlations.adsorption.equilibrium_loadings.md) | Equilibrium loadings by the isotherm of the zone [mol/kg] |
| [`virial_coefficients(...)`](generated/pyMBTSA.correlations.adsorption.virial_coefficients.md) | Virial coefficients and Henry constant at the solid temperature |
| [`virial_theta(...)`](generated/pyMBTSA.correlations.adsorption.virial_theta.md) | Exponent `theta_i` of the multicomponent Virial isotherm [-] |
| [`virial_pressures(...)`](generated/pyMBTSA.correlations.adsorption.virial_pressures.md) | Equilibrium partial pressures for given loadings, by the Virial isotherm [bar] |
| [`virial_stable(...)`](generated/pyMBTSA.correlations.adsorption.virial_stable.md) | Stability test of the Virial isotherm on the log-space Jacobian |
| [`virial_residual(...)`](generated/pyMBTSA.correlations.adsorption.virial_residual.md) | Residual of the Virial isotherm in log space, with `u = ln q` [-] |
| [`virial_solve_loadings(...)`](generated/pyMBTSA.correlations.adsorption.virial_solve_loadings.md) | Equilibrium loadings on the physical branch of the Virial isotherm [mol/kg] |
| [`virial_isotherms(...)`](generated/pyMBTSA.correlations.adsorption.virial_isotherms.md) | Equilibrium loadings by the multicomponent Virial isotherm [mol/kg] |
| [`virial_dq_dP(...)`](generated/pyMBTSA.correlations.adsorption.virial_dq_dP.md) | Local slope `dq*_i/dp_i` of the Virial isotherm [mol/(kg·bar)] |
| [`virial_isosteric_heat(...)`](generated/pyMBTSA.correlations.adsorption.virial_isosteric_heat.md) | Isosteric heat consistent with the Virial fit, dependent on the loading [J/mol] |
| [`virial_dq_dC(...)`](generated/pyMBTSA.correlations.adsorption.virial_dq_dC.md) | Local slope `dq*/dC` of the Virial isotherm, per species [m³/kg] |

## Heat transfer

| Name | Description |
|---|---|
| [`nusselt_gunn(...)`](generated/pyMBTSA.correlations.heat_transfer.nusselt_gunn.md) | Particle Nusselt number in a packed bed, Gunn (1978) [-] |
| [`overall_heat_transfer_wall(...)`](generated/pyMBTSA.correlations.heat_transfer.overall_heat_transfer_wall.md) | Overall heat transfer coefficient from the gas to the wall [W/(m²·K)] |
| [`axial_thermal_conductivity(...)`](generated/pyMBTSA.correlations.heat_transfer.axial_thermal_conductivity.md) | Effective axial thermal conductivity of the gas [W/(m·K)] |
| [`fluid_tube_heat_transfer(...)`](generated/pyMBTSA.correlations.heat_transfer.fluid_tube_heat_transfer.md) | Coefficient between the heating gas and the wall of a circular serpentine tube [W/(m²·K)] |
| [`fluid_baffle_heat_transfer(...)`](generated/pyMBTSA.correlations.heat_transfer.fluid_baffle_heat_transfer.md) | Coefficient between the heating gas and the wall of the baffled ducts of the desorption plates [W/(m²·K)] |
| [`gas_plate_heat_transfer(...)`](generated/pyMBTSA.correlations.heat_transfer.gas_plate_heat_transfer.md) | Coefficient between the gas and the plates of a channel between parallel plates [W/(m²·K)] |
| [`nusselt_akiyama(...)`](generated/pyMBTSA.correlations.heat_transfer.nusselt_akiyama.md) | Particle Nusselt number in a countercurrent moving bed, Akiyama et al. (1993) [-] |
| [`nusselt_wakao(...)`](generated/pyMBTSA.correlations.heat_transfer.nusselt_wakao.md) | Particle Nusselt number, Wakao et al. (1979) [-] |
| [`axial_thermal_conductivity_wakao(...)`](generated/pyMBTSA.correlations.heat_transfer.axial_thermal_conductivity_wakao.md) | Effective axial thermal conductivity of the gas, Wakao et al. (1979) [W/(m·K)] |
| [`minimum_fluidization_velocity(...)`](generated/pyMBTSA.correlations.heat_transfer.minimum_fluidization_velocity.md) | Minimum fluidization velocity, from the Ergun equation [m/s] |
| [`kim_renewal_bracket(...)`](generated/pyMBTSA.correlations.heat_transfer.kim_renewal_bracket.md) | Packet-renewal group of Kim et al. (2016), Eqs. 26-27 [-] |
| [`kim_packet_fraction(...)`](generated/pyMBTSA.correlations.heat_transfer.kim_packet_fraction.md) | Fraction of time the wall is covered by a solid packet, Kim et al. (2016) [-] |
| [`kim_wall_to_gas_heat_transfer(...)`](generated/pyMBTSA.correlations.heat_transfer.kim_wall_to_gas_heat_transfer.md) | Coefficient between the wall and the gas of a moving bed, Kim et al. (2016), Eqs. 20-21 [W/(m²·K)] |
| [`kim_wall_to_solid_heat_transfer(...)`](generated/pyMBTSA.correlations.heat_transfer.kim_wall_to_solid_heat_transfer.md) | Coefficient between the wall and the solid of a moving bed [W/(m²·K)] |
| [`sorbent_tube_heat_transfer_mondino(...)`](generated/pyMBTSA.correlations.heat_transfer.sorbent_tube_heat_transfer_mondino.md) | Coefficient between the sorbent and the tubes, measured by Mondino et al. (2022) [W/(m²·K)] |
| [`liquid_tube_heat_transfer(...)`](generated/pyMBTSA.correlations.heat_transfer.liquid_tube_heat_transfer.md) | Coefficient between a liquid and the inner wall of a tube [W/(m²·K)] |
| [`oil_tube_heat_transfer(...)`](generated/pyMBTSA.correlations.heat_transfer.oil_tube_heat_transfer.md) | Coefficient between oil and the wall of a circular serpentine tube, node by node [W/(m²·K)] |

## Mass transfer

| Name | Description |
|---|---|
| [`binary_diffusivity(...)`](generated/pyMBTSA.correlations.mass_transfer.binary_diffusivity.md) | Binary molecular diffusivity, Chapman-Enskog [m²/s] |
| [`axial_dispersion(...)`](generated/pyMBTSA.correlations.mass_transfer.axial_dispersion.md) | Axial dispersion coefficient, Taylor (1953) and Aris (1956) [m²/s] |
| [`axial_dispersion_wakao(...)`](generated/pyMBTSA.correlations.mass_transfer.axial_dispersion_wakao.md) | Axial dispersion coefficient, Wakao & Funazkri (1978) [m²/s] |

## Momentum

| Name | Description |
|---|---|
| [`ergun_gradient(...)`](generated/pyMBTSA.correlations.momentum.ergun_gradient.md) | Pressure gradient by the Ergun equation, with sign [Pa/m] |
| [`energies2017_gradient(...)`](generated/pyMBTSA.correlations.momentum.energies2017_gradient.md) | Pressure gradient by Mondino et al., Energies 10 (2017) 745, Eq. A8 [Pa/m] |
| [`pressure_profile(...)`](generated/pyMBTSA.correlations.momentum.pressure_profile.md) | Pressure profile from the pressure gradient [Pa] |
