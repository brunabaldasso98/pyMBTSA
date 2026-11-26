"""
Liquid heat-transfer fluids, read as property tables from the `fluids` block of an input file.
"""
import jax.numpy as jnp

from pyMBTSA.utils.constants import ZERO_C_K


LIQUID_KEYS = {"T_C": "T_C", "rho_kg_m3": "rho", "cp_J_kgK": "cp", "mu_Pa_s": "mu",
               "k_W_mK": "k"}


def liquid_table(block: dict, name: str = "fluid") -> dict:
    """
    Liquid table of a `fluids` block.

    The block has `phase: liquid` and `properties: {T_C, rho_kg_m3, cp_J_kgK, mu_Pa_s,
    k_W_mK}`. Each property is a list with one value per point of `T_C`, or one number,
    constant in temperature.

    Args:
        block (dict): Block of the fluid.
        name (str): Fluid name, for the error messages.

    Returns:
        dict: Arrays `T_C`, `rho`, `cp`, `mu` and `k`, in SI units and °C.

    Raises:
        ValueError: The phase is not liquid, a key is missing or unknown, `T_C` has fewer
            than 2 points or does not increase, or a property is malformed or not positive.
    """
    if block.get("phase") != "liquid":
        raise ValueError(f"fluids.{name}: phase {block.get('phase')!r} is not liquid")
    props = block.get("properties")
    if not isinstance(props, dict):
        raise ValueError(f"fluids.{name}.properties must be a table {sorted(LIQUID_KEYS)}")
    missing = sorted(set(LIQUID_KEYS) - set(props))
    extra = sorted(set(props) - set(LIQUID_KEYS))
    if missing or extra:
        raise ValueError(f"fluids.{name}.properties: missing {missing}, unknown {extra}")
    T = props["T_C"]
    n = len(T)
    if n < 2:
        raise ValueError(f"fluids.{name}.properties.T_C needs at least 2 points")
    if any(b <= a for a, b in zip(T, T[1:])):
        raise ValueError(f"fluids.{name}.properties.T_C must increase")
    cols = {}
    for k in LIQUID_KEYS:
        v = props[k]
        if k != "T_C" and isinstance(v, (int, float)) and not isinstance(v, bool):
            v = [v] * n
        if not isinstance(v, list) or len(v) != n:
            raise ValueError(f"fluids.{name}.properties.{k}: one number or the {n} points of T_C")
        if k != "T_C" and any(x <= 0 for x in v):
            raise ValueError(f"fluids.{name}.properties.{k} must be positive")
        cols[LIQUID_KEYS[k]] = jnp.array(v, dtype=float)
    return cols


def liquid_properties(table: dict, Tf_K):
    """
    Liquid properties interpolated from a liquid table.

    Args:
        table (dict): Table of `liquid_table`.
        Tf_K (float | jax.Array): Fluid temperature [K].

    Returns:
        tuple: `(mu, rho, k, cp)`: viscosity [Pa·s], density [kg/m³], thermal conductivity
            [W/(m·K)] and heat capacity [J/(kg·K)].
    """
    Tf_C = Tf_K - ZERO_C_K
    T = table["T_C"]
    return (jnp.interp(Tf_C, T, table["mu"]), jnp.interp(Tf_C, T, table["rho"]),
            jnp.interp(Tf_C, T, table["k"]), jnp.interp(Tf_C, T, table["cp"]))


def coolant_properties(hx, Tf_K):
    """
    Properties of the coolant of an exchanger, from its `liquid` table.

    Args:
        hx (HeatExchangerParams): Exchanger parameters.
        Tf_K (float | jax.Array): Fluid temperature [K].

    Returns:
        tuple: `(mu, rho, k, cp)`, as in `liquid_properties`.

    Raises:
        ValueError: The exchanger has no liquid table.
    """
    if hx.liquid is None:
        raise ValueError("the exchanger has no coolant: the input needs the liquid in its fluids "
                         "block, named by the fluid of the zone")
    return liquid_properties(hx.liquid, Tf_K)
