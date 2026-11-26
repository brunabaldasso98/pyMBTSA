"""
Pure-gas properties per species, from the `GasData` of each species.
"""
import math
from dataclasses import dataclass

from jax import jit, lax

from pyMBTSA.utils.constants import (CP_CO2_298_1200, CP_CO2_1200_6000, CP_N2_100_500,
                                     CP_N2_500_2000, CP_N2_2000_6000, DM, EAB_K, K_CO2, K_N2,
                                     M_CO2, M_N2, MOLAR_MASS, MU_CO2, MU_N2)


@dataclass(frozen=True)
class GasData:
    """
    Pure-gas data of one species.

    ```text
    mu, k = C1*T**C2 / (1 + C3/T + C4/T**2)
    cp    = A + B*t + C*t**2 + D*t**3 + E/t**2,   t = T/1000
    ```

    Attributes:
        name (str): Species name.
        M (float): Molar mass [kg/mol].
        eps_k (float): Lennard-Jones energy parameter `epsilon/k` [K].
        sigma (float): Lennard-Jones collision diameter [Å].
        mu (tuple): `(C1, C2, C3, C4)` of the viscosity [Pa·s].
        k (tuple): `(C1, C2, C3, C4)` of the thermal conductivity [W/(m·K)].
        cp (tuple): Shomate ranges `((T_upper, upper_included, (A, B, C, D, E)), ...)`,
            with `T_upper` in K and the last `T_upper = inf`; `cp` in J/(mol·K).
    """
    name: str
    M: float
    eps_k: float
    sigma: float
    mu: tuple
    k: tuple
    cp: tuple


CATALOG = {
    "CO2": GasData("CO2", M_CO2, EAB_K[0], DM[0], MU_CO2, K_CO2,
                   ((1200.0, True, CP_CO2_298_1200), (math.inf, True, CP_CO2_1200_6000))),
    "N2": GasData("N2", M_N2, EAB_K[1], DM[1], MU_N2, K_N2,
                  ((500.0, False, CP_N2_100_500), (2000.0, False, CP_N2_500_2000),
                   (math.inf, False, CP_N2_2000_6000))),
}

GAS_KEYS = {"source", "lennard_jones", "viscosity", "thermal_conductivity", "heat_capacity"}


def sutherland(T, c):
    """
    Sutherland-type correlation `C1*T**C2 / (1 + C3/T + C4/T**2)`.

    Args:
        T (float | jax.Array): Temperature [K].
        c (tuple): Coefficients `(C1, C2, C3, C4)`.

    Returns:
        float | jax.Array: Value of the property, in the unit of `C1`.
    """
    C1, C2, C3, C4 = c
    return (C1 * T**C2) / (1.0 + C3 / T + C4 / T**2)


def pure_viscosity(T, g: GasData):
    """
    Dynamic viscosity of a pure gas [Pa·s].

    Args:
        T (float | jax.Array): Temperature [K].
        g (GasData): Data of the species.

    Returns:
        float | jax.Array: Viscosity [Pa·s].
    """
    return sutherland(T, g.mu)


def pure_conductivity(T, g: GasData):
    """
    Thermal conductivity of a pure gas [W/(m·K)].

    Args:
        T (float | jax.Array): Temperature [K].
        g (GasData): Data of the species.

    Returns:
        float | jax.Array: Thermal conductivity [W/(m·K)].
    """
    return sutherland(T, g.k)


def pure_cp(T, g: GasData):
    """
    Molar heat capacity of a pure gas, Shomate equation by temperature range [J/(mol·K)].

    Args:
        T (float | jax.Array): Temperature [K].
        g (GasData): Data of the species.

    Returns:
        float | jax.Array: Heat capacity [J/(mol·K)].
    """
    t = T / 1000.0

    def cp(A, B, C, D, E):
        return A + B * t + C * t**2 + D * t**3 + E / t**2

    def pick(ranges):
        (T_hi, included, c), rest = ranges[0], ranges[1:]
        if not rest:
            return cp(*c)
        below = T <= T_hi if included else T < T_hi
        return lax.cond(below, lambda _: cp(*c), lambda _: pick(rest), operand=None)

    return pick(g.cp)


pure_cp_jit = jit(pure_cp, static_argnums=1)


def species_cp(T, g: GasData):
    """
    Molar heat capacity of a gas species, compiled with `g` static [J/(mol·K)].

    Args:
        T (float | jax.Array): Temperature [K].
        g (GasData): Data of the species, e.g. `Species.gas_data("CO2")`.

    Returns:
        float | jax.Array: Heat capacity [J/(mol·K)].
    """
    return pure_cp_jit(T, g)


def gas_data(name: str, block: dict) -> GasData:
    """
    `GasData` of a species from its block of `gases:` in the input file.

    ```text
    lennard_jones:        {eps_k_K, sigma_A, source}
    viscosity,
    thermal_conductivity: {sutherland: [C1, C2, C3, C4], source}
                          or {same_as: <species of CATALOG>, source}
    heat_capacity:        {shomate: [{T_max_K, A, B, C, D, E}, ...], source}
                          or {same_as: <species of CATALOG>, source}
    ```

    The Shomate ranges are in increasing `T_max_K`, the last with `.inf`. The molar mass is
    taken from `utils.constants.MOLAR_MASS`. Every property is required; none has a default.

    Args:
        name (str): Species name.
        block (dict): Block of the species in `gases:`.

    Returns:
        GasData: Data of the species.

    Raises:
        ValueError: A key is unknown or missing, the species has no molar mass, or a
            property is malformed.
    """
    extra = sorted(set(block) - GAS_KEYS)
    if extra:
        raise ValueError(f"gases.{name}: unknown keys {extra} (allowed: {sorted(GAS_KEYS)})")
    missing = sorted(GAS_KEYS - {"source"} - set(block))
    if missing:
        raise ValueError(f"gases.{name}: missing {missing}")
    if name not in MOLAR_MASS:
        raise ValueError(f"gases.{name}: no molar mass in utils/constants.MOLAR_MASS")

    def borrowed(prop, field):
        """Field of the `same_as` species, or None."""
        ref = block[prop].get("same_as")
        if ref is None:
            return None
        if ref not in CATALOG:
            raise ValueError(f"gases.{name}.{prop}.same_as = {ref!r}: use one of {list(CATALOG)}")
        return getattr(CATALOG[ref], field)

    def coefficients(prop, field):
        b = borrowed(prop, field)
        if b is not None:
            return b
        c = block[prop].get("sutherland")
        if c is None or len(c) != 4:
            raise ValueError(f"gases.{name}.{prop}: give sutherland: [C1, C2, C3, C4] or same_as")
        return tuple(float(x) for x in c)

    cp = borrowed("heat_capacity", "cp")
    if cp is None:
        ranges = block["heat_capacity"].get("shomate")
        if not ranges:
            raise ValueError(f"gases.{name}.heat_capacity: give shomate ranges or same_as")
        cp = tuple((float(r["T_max_K"]), True, tuple(float(r[k]) for k in "ABCDE"))
                   for r in ranges)
        if cp[-1][0] != math.inf:
            raise ValueError(f"gases.{name}.heat_capacity: the last range needs T_max_K: .inf")
    lj = block["lennard_jones"]
    return GasData(name, MOLAR_MASS[name], float(lj["eps_k_K"]), float(lj["sigma_A"]),
                   coefficients("viscosity", "mu"), coefficients("thermal_conductivity", "k"), cp)
