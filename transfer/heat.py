"""
Heat transfer coefficients of the bed.
"""
from functools import partial

import jax.numpy as jnp
from jax import jit, vmap

from pyMBTSA.correlations.heat_transfer import (axial_thermal_conductivity,
                                                axial_thermal_conductivity_wakao, nusselt_akiyama,
                                                nusselt_gunn, nusselt_wakao,
                                                overall_heat_transfer_wall)
from pyMBTSA.dimensionless.numbers import prandtl, reynolds
from pyMBTSA.utils.modes import mode, pick


NUSSELT            = {}
AXIAL_CONDUCTIVITY = {}
SIDE_WALL_U        = {}


@jit
def gas_solid_heat_transfer(Nu, kg, dp):
    """
    Gas-particle heat transfer coefficient, `h_gs = Nu*kg/dp` [W/(m²·K)].

    Args:
        Nu (float | jax.Array): Particle Nusselt number [-].
        kg (float | jax.Array): Gas thermal conductivity [W/(m·K)].
        dp (float): Particle diameter [m].

    Returns:
        float | jax.Array: Heat transfer coefficient [W/(m²·K)].
    """
    return Nu * kg / dp


@partial(jit, static_argnames=('nu_mode', 'lambda_mode'))
def gas_transport_props(rhog, mug, kg, cp_gas, v_gas, v_rel, dp, ead,
                        nu_mode="gunn", lambda_mode="taylor_aris"):
    """
    Reynolds, Prandtl and Nusselt numbers, `h_gs` and axial thermal conductivity of the gas.

    `Re`, `Nu` and `h_gs` use the gas-solid relative velocity `v_rel`; the Taylor-Aris
    `lambda_ax` uses the interstitial gas velocity `v_gas`. `lambda_ax` is per gas volume,
    since the gas energy balance applies it as `eps * d/dz(lambda_ax * dTg/dz)`. The Wakao
    value is an effective bed conductivity and is divided by `eps`.

    Args:
        rhog (float | jax.Array): Gas density [kg/m³].
        mug (float | jax.Array): Gas viscosity [Pa·s].
        kg (float | jax.Array): Gas thermal conductivity [W/(m·K)].
        cp_gas (float | jax.Array): Gas heat capacity [J/(kg·K)].
        v_gas (float | jax.Array): Interstitial gas velocity [m/s].
        v_rel (float | jax.Array): Gas-solid relative velocity [m/s].
        dp (float): Particle diameter [m].
        ead (float): Bed void fraction [-].
        nu_mode (str): `gunn` (packed bed), `akiyama` (countercurrent moving bed) or
            `wakao` (Mondino et al., 2019, Tab. B8). Static.
        lambda_mode (str): `taylor_aris` or `wakao`, `kg*(7 + 0.5*Pr*Re)` (Mondino et al.,
            2019, Tab. B8). Static.

    Returns:
        tuple: `(Re, Pr, Nu, hgs, lambda_ax)`: dimensionless numbers [-], gas-solid
            coefficient [W/(m²·K)] and axial thermal conductivity [W/(m·K)].
    """
    Re = reynolds(rhog, v_rel, dp, mug)
    Pr = prandtl(cp_gas, mug, kg)
    gas = dict(Re=Re, Pr=Pr, rhog=rhog, mug=mug, kg=kg, cp_gas=cp_gas, v_gas=v_gas,
               v_rel=v_rel, dp=dp, ead=ead)
    Nu = pick(NUSSELT, nu_mode, "nu_mode")(gas)
    hgs = gas_solid_heat_transfer(Nu, kg, dp)
    lambda_ax = pick(AXIAL_CONDUCTIVITY, lambda_mode, "lambda_mode")(gas)

    return Re, Pr, Nu, hgs, lambda_ax


def side_wall_U(params, u, rhog, mug, kg, cp_mass):
    """
    Overall heat transfer coefficient from the gas to the side wall [W/(m²·K)].

    Args:
        params (object): Zone parameters; `params.U_mode` is `adiabatic`, `fixed` or
            `correlation`.
        u (jax.Array): Gas velocity at each node [m/s].
        rhog (jax.Array): Gas density at each node [kg/m³].
        mug (jax.Array): Gas viscosity at each node [Pa·s].
        kg (jax.Array): Gas thermal conductivity at each node [W/(m·K)].
        cp_mass (jax.Array): Gas heat capacity at each node [J/(kg·K)].

    Returns:
        jax.Array: Overall coefficient at each node [W/(m²·K)].
    """
    return pick(SIDE_WALL_U, params.U_mode, "U_mode")(params, u, rhog, mug, kg, cp_mass)


@mode(NUSSELT, "gunn")
def _nu_gunn(g):
    """Gunn (1978), packed bed."""
    return nusselt_gunn(g["rhog"], g["v_rel"], g["mug"], g["kg"], g["cp_gas"], g["dp"], g["ead"])


@mode(NUSSELT, "akiyama")
def _nu_akiyama(g):
    """Akiyama et al. (1993), countercurrent moving bed."""
    return nusselt_akiyama(g["Re"], g["Pr"])


@mode(NUSSELT, "wakao")
def _nu_wakao(g):
    """Wakao et al. (1979), as in Mondino et al. (2019), Tab. B8."""
    return nusselt_wakao(g["Re"], g["Pr"])


@mode(AXIAL_CONDUCTIVITY, "taylor_aris")
def _lambda_taylor_aris(g):
    """Molecular conduction plus Taylor-Aris dispersion, per gas volume."""
    return axial_thermal_conductivity(g["Re"], g["Pr"], g["kg"], g["v_gas"], g["dp"],
                                      g["rhog"], g["cp_gas"])


@mode(AXIAL_CONDUCTIVITY, "wakao")
def _lambda_wakao(g):
    """Wakao et al. (1979), a bed conductivity divided by the void fraction to be per gas volume."""
    return axial_thermal_conductivity_wakao(g["Re"], g["Pr"], g["kg"]) / g["ead"]


@mode(SIDE_WALL_U, "adiabatic")
def _U_adiabatic(params, u, rhog, mug, kg, cp_mass):
    """No heat through the side wall."""
    return jnp.zeros_like(rhog)


@mode(SIDE_WALL_U, "fixed")
def _U_fixed(params, u, rhog, mug, kg, cp_mass):
    """One `U_fixed` for every node."""
    return jnp.full_like(rhog, params.U_fixed)


@mode(SIDE_WALL_U, "correlation")
def _U_correlation(params, u, rhog, mug, kg, cp_mass):
    """Gas film inside and conduction through the wall (thickness `ew`, conductivity `kw`)."""
    g = params.geometry
    return vmap(lambda vg, r_i, m_i, k_i, c_i: overall_heat_transfer_wall(
        vg, r_i, m_i, k_i, c_i, g.Dw, g.ew, g.kw, None, g.aspect_ratio)
    )(u, rhog, mug, kg, cp_mass)
