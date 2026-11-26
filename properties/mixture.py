"""
Ideal-gas mixture properties and mole-fraction helpers.
"""
from functools import partial

import jax.numpy as jnp
from jax import jit

from pyMBTSA.properties.gas import CATALOG, pure_conductivity, pure_cp, pure_viscosity
from pyMBTSA.utils.constants import R


CO2_N2 = (CATALOG["CO2"], CATALOG["N2"])


def weighted(y, values):
    """
    Weighted sum `y[0]*values[0] + y[1]*values[1] + ...`, in this order.

    Args:
        y (sequence): Weights.
        values (sequence): Values, one per weight.

    Returns:
        float | jax.Array: Weighted sum.
    """
    total = y[0] * values[0]
    for i in range(1, len(values)):
        total = total + y[i] * values[i]
    return total


@partial(jit, static_argnames=("gases",))
def mixture_properties(T, P_Pa, y, gases):
    """
    Properties of an ideal-gas mixture at one point.

    Args:
        T (float | jax.Array): Temperature [K].
        P_Pa (float | jax.Array): Pressure [Pa].
        y (jax.Array): Mole fractions, shape `(n_gas,)`, in the order of `gases` [-].
        gases (tuple): `GasData` of each species. Static.

    Returns:
        tuple: `(rhog, mug, kg, cp_molar, cp_mass, M_mix)`: density [kg/m³], viscosity
            [Pa·s], thermal conductivity [W/(m·K)], molar heat capacity [J/(mol·K)], mass
            heat capacity [J/(kg·K)] and molar mass [kg/mol].
    """
    y = [y[i] for i in range(len(gases))]
    M = [g.M for g in gases]
    M_mix = jnp.maximum(weighted(y, M), 1e-12)
    rhog = P_Pa * M_mix / (R * T)
    mug = weighted(y, [pure_viscosity(T, g) for g in gases])
    kg = weighted(y, [pure_conductivity(T, g) for g in gases])
    cp = [pure_cp(T, g) for g in gases]
    cp_molar = weighted(y, cp)
    w = [y_i * M_i / M_mix for y_i, M_i in zip(y, M)]
    cp_mass = weighted(w, [c / M_i for c, M_i in zip(cp, M)])
    return rhog, mug, kg, cp_molar, cp_mass, M_mix


def fractions_from_explicit(y_explicit, gas_index, balance_index):
    """
    Mole fractions of every gas species from those of the explicit species [-].

    The explicit fractions are clipped to the range 0 to 1. The balance species takes
    `1 - sum(y_explicit)`, floored at 0 when there is more than one explicit species.

    Args:
        y_explicit (jax.Array): Mole fractions of the explicit species [-].
        gas_index (tuple): Position of each explicit species in the gas.
        balance_index (int): Position of the balance species in the gas.

    Returns:
        jax.Array: Mole fractions of every gas species, shape `(n_gas,)` [-].
    """
    y_e = [jnp.clip(y_explicit[i], 0.0, 1.0) for i in range(len(gas_index))]
    y_bal = 1.0 - y_e[0]
    for y in y_e[1:]:
        y_bal = y_bal - y
    if len(y_e) > 1:
        y_bal = jnp.maximum(y_bal, 0.0)
    y = [None] * (len(gas_index) + 1)
    for i, g in enumerate(gas_index):
        y[g] = y_e[i]
    y[balance_index] = y_bal
    return jnp.stack(y)


def binary_fractions(y_first):
    """
    Mole fractions `[y, 1 - y]` of a two-species gas [-].

    Args:
        y_first (float | jax.Array): Mole fraction of the first species, clipped to the
            range 0 to 1 [-].

    Returns:
        jax.Array: Mole fractions, shape `(2,)` [-].
    """
    return fractions_from_explicit(jnp.atleast_1d(y_first), (0,), 1)


@jit
def gas_properties(T, P_Pa, y_co2, tables=None):
    """
    Properties of a CO₂/N₂ mixture, the heating gas of the exchanger plates.

    Args:
        T (float | jax.Array): Temperature [K].
        P_Pa (float | jax.Array): Pressure [Pa].
        y_co2 (float | jax.Array): CO₂ mole fraction [-].
        tables (object): Not used.

    Returns:
        tuple: `(rhog, mug, kg, cp_molar, cp_mass, M_mix)`, as in `mixture_properties`.
    """
    return mixture_properties(T, P_Pa, binary_fractions(y_co2), CO2_N2)


def cross_lj_energy(eps_k_1, eps_k_2):
    """
    Cross Lennard-Jones energy parameter, `sqrt(eps_k_1*eps_k_2)` [K].

    Args:
        eps_k_1 (float): Energy parameter `epsilon/k` of species 1 [K].
        eps_k_2 (float): Energy parameter `epsilon/k` of species 2 [K].

    Returns:
        float: Cross energy parameter [K].
    """
    return jnp.sqrt(eps_k_1 * eps_k_2)


def inverse_molar_mass_sum(M1, M2):
    """
    Sum `1/M1 + 1/M2` of the Chapman-Enskog diffusivity [mol/kg].

    Args:
        M1 (float): Molar mass of species 1 [kg/mol].
        M2 (float): Molar mass of species 2 [kg/mol].

    Returns:
        float: `1/M1 + 1/M2` [mol/kg].
    """
    return 1.0 / M1 + 1.0 / M2


def mean_molecular_diameter(sigma_1, sigma_2):
    """
    Mean collision diameter, `(sigma_1 + sigma_2)/2` [Å].

    Args:
        sigma_1 (float): Collision diameter of species 1 [Å].
        sigma_2 (float): Collision diameter of species 2 [Å].

    Returns:
        float: Mean collision diameter [Å].
    """
    return (sigma_1 + sigma_2) / 2.0
