"""
Velocities from flow rates.
"""
from pyMBTSA.utils.constants import S_PER_H, S_PER_MIN


def solid_velocity(mass_flow_kg_min, rho_bulk, A):
    """
    Solid velocity, vs = -(ṁ/60)/(ρ_bulk·A).

    Args:
        mass_flow_kg_min (float): Solid mass flow [kg/min].
        rho_bulk (float): Bed bulk density [kg/m³], (1 - ε)·ρ_p or a measured value.
        A (float): Cross-section available to the solid [m²].

    Returns:
        float: Solid velocity [m/s], negative (the solid flows in -z).
    """
    return -(mass_flow_kg_min / S_PER_MIN) / (rho_bulk * A)


def gas_velocity(Qg_m3h, A):
    """
    Superficial gas velocity, v = (Qg/3600)/A.

    Args:
        Qg_m3h (float): Volumetric gas flow [m³/h].
        A (float): Cross-section [m²].

    Returns:
        float: Superficial velocity [m/s].
    """
    return (Qg_m3h / S_PER_H) / A
