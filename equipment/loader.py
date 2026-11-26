"""
Equipment files.
"""
import dataclasses
import math
import os
from functools import lru_cache

import yaml

from pyMBTSA.models.params import ParticleParams
from pyMBTSA.properties.sorbent import Material, particle_from_material
from pyMBTSA.utils.flow import solid_velocity
from pyMBTSA.utils.geometry import cross_sectional_area


EQUIPMENT_DIR = os.path.dirname(os.path.abspath(__file__))

ZONES = ("adsorption", "preheating", "desorption", "precooling", "cooling")
EXCHANGER_TYPES = ("coil_plates", "baffle_plates", "coil_plates_oil", "tubes")
TUBE_KEYS = ("outer_side_m", "inner_diameter_m", "wall_density_kg_m3", "wall_cp_J_kgK",
             "alpha_gt_m2_m3")
TUBE_OPTIONAL = ("graetz_length_m",)
PACKING_KEYS = {"fraction", "density_kg_m3", "cp_J_kgK", "conductivity_W_mK",
                "advected_heat_capacity_J_m3K"}


def equipment_path(name_or_path: str) -> str:
    """
    Path of an equipment file.

    Args:
        name_or_path (str): A file path, or the name of a file in `equipment/` (with or
            without the .yaml extension).

    Returns:
        str: The path.

    Raises:
        FileNotFoundError: No such file.
    """
    if os.path.isfile(name_or_path):
        return name_or_path
    p = os.path.join(EQUIPMENT_DIR, name_or_path
                     if name_or_path.endswith((".yaml", ".yml")) else name_or_path + ".yaml")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"equipment not found: {name_or_path!r} (looked in {p}).")
    return p


def require(block: dict, keys, where: str):
    """Raises ValueError if a key of `keys` is missing from `block` or is a negative number."""
    missing = [k for k in keys if k not in block]
    if missing:
        raise ValueError(f"{where}: missing {missing}")
    for k in keys:
        v = block[k]
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0:
            raise ValueError(f"{where}.{k} = {v} must not be negative")


def check_zone(name: str, z: dict):
    """Raises ValueError if the zone block lacks its height, void fraction or bulk density,
    flow area, or has an invalid packing, side wall or exchanger type."""
    where = f"equipment zone '{name}'"
    require(z, ("height_m",), where)
    if z["height_m"] <= 0:
        raise ValueError(f"{where}.height_m must be positive")
    if "bed_void_fraction" in z:
        if not 0.0 < z["bed_void_fraction"] < 1.0:
            raise ValueError(f"{where}.bed_void_fraction = {z['bed_void_fraction']} is not in (0, 1)")
    elif "bulk_density_kg_m3" not in z:
        raise ValueError(f"{where}: needs bed_void_fraction or bulk_density_kg_m3")
    if "packing" in z:
        check_packing(z, where)
    if "side_wall" in z:
        require(z["side_wall"], ("width_m", "depth_m", "thickness_m", "conductivity_W_mK"),
                where + ".side_wall")
    if "free_area_m2" not in z and "side_wall" not in z and "diameter_m" not in z:
        raise ValueError(f"{where}: needs free_area_m2, diameter_m or side_wall (width × depth) "
                         "for the solid velocity")
    hx = z.get("exchanger")
    if hx in (None, "none"):
        return
    if not isinstance(hx, dict) or hx.get("type") not in EXCHANGER_TYPES:
        kind = hx.get("type") if isinstance(hx, dict) else hx
        raise ValueError(f"{where}.exchanger.type = {kind!r}; "
                         f"use one of {EXCHANGER_TYPES}")


def check_packing(z: dict, where: str):
    """The structured packing of a zone: volume fraction ξ and the packing material."""
    pk = z["packing"]
    where = where + ".packing"
    if not isinstance(pk, dict):
        raise ValueError(f"{where} must be a block with {sorted(PACKING_KEYS)}")
    extra = sorted(set(pk) - PACKING_KEYS)
    if extra:
        raise ValueError(f"{where}: unknown keys {extra} (allowed: {sorted(PACKING_KEYS)})")
    require(pk, ("fraction", "density_kg_m3", "cp_J_kgK", "conductivity_W_mK"), where)
    for k, v in pk.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{where}.{k} = {v!r} is not a number")
    if not 0.0 <= pk["fraction"] < 1.0:
        raise ValueError(f"{where}.fraction = {pk['fraction']} is not in [0, 1)")
    if "bed_void_fraction" in z and z["bed_void_fraction"] + pk["fraction"] >= 1.0:
        raise ValueError(f"{where}: bed_void_fraction + fraction = "
                         f"{z['bed_void_fraction'] + pk['fraction']} leaves no room for the solid")
    full = pk["fraction"] * pk["density_kg_m3"] * pk["cp_J_kgK"]
    if pk.get("advected_heat_capacity_J_m3K", 0.0) > full:
        raise ValueError(f"{where}.advected_heat_capacity_J_m3K is larger than the whole "
                         f"packing capacity ξ·ρ·cp = {full}")


def load_equipment(source) -> dict:
    """
    Equipment of a case; every zone block is checked.

    Args:
        source (dict | str): The equipment block of an input file, or the name or path of
            an equipment YAML.

    Returns:
        dict: The equipment, one block per zone.

    Raises:
        ValueError: An invalid zone block.
        FileNotFoundError: No such equipment file.
    """
    if isinstance(source, dict):
        check_equipment(source)
        return source
    return load_equipment_file(source)


@lru_cache(maxsize=None)
def load_equipment_file(name_or_path: str) -> dict:
    """Read and check an equipment YAML (cached by name or path)."""
    with open(equipment_path(name_or_path), encoding="utf-8") as f:
        eq = yaml.safe_load(f)
    check_equipment(eq)
    return eq


def check_equipment(eq: dict):
    """Check every zone block, and the tube block referenced by a "tubes" exchanger."""
    for name in ZONES:
        if name in eq:
            check_zone(name, eq[name])
            hx = eq[name].get("exchanger")
            if isinstance(hx, dict) and hx["type"] == "tubes":
                where = f"equipment zone '{name}'.exchanger"
                require(hx, ("tube", "path_length_over_height"), where)
                if hx["tube"] not in eq:
                    raise ValueError(f"{where}.tube = {hx['tube']!r}: no such block in the equipment")
                tub = eq[hx["tube"]]
                require(tub, TUBE_KEYS, f"equipment.{hx['tube']}")
                extra = sorted(set(tub) - set(TUBE_KEYS) - set(TUBE_OPTIONAL))
                if extra:
                    raise ValueError(f"equipment.{hx['tube']}: unknown keys {extra} (allowed: "
                                     f"{sorted(TUBE_KEYS + TUBE_OPTIONAL)}); the wall areas "
                                     "come from the tube geometry")


def zone(eq: dict, name: str) -> dict:
    """The block of zone `name`; raises ValueError if the equipment has none."""
    if name not in eq:
        raise ValueError(f"the equipment {eq.get('name')!r} has no zone {name!r}")
    return eq[name]


def zone_particle(z: dict, material: Material) -> ParticleParams:
    """
    The particle of the material in the bed of the zone.

    The bed volume is gas ε, packing ξ and solid 1 − ε − ξ (Mondino et al., 2022, App. A):
    ε is `bed_void_fraction`, or 1 − ξ − ρ_bulk/ρ_p from the measured bulk density; ξ and
    the packing material come from the `packing` block (none: ξ = 0). The packing carried
    with the solid in the advective term is `advected_heat_capacity_J_m3K` (absent: all
    of it, Eq. A.9).

    Args:
        z (dict): The zone block of the equipment.
        material (Material): The sorbent.

    Returns:
        ParticleParams: The particle, bed void fraction and packing of the zone.

    Raises:
        ValueError: The bulk density gives a void fraction outside (0, 1 − ξ).
    """
    pk = z.get("packing")
    xi = pk["fraction"] if pk else 0.0
    if "bed_void_fraction" in z:
        ead = z["bed_void_fraction"]
    else:
        ead = 1.0 - xi - z["bulk_density_kg_m3"] / float(material.particle["rho_particle_kg_m3"])
        if not 0.0 < ead < 1.0 - xi:
            raise ValueError(f"bulk density {z['bulk_density_kg_m3']} and particle density "
                             f"{material.particle['rho_particle_kg_m3']} give ε = {ead}")
    particle = particle_from_material(material, ead, xi)
    if not pk or xi == 0.0:
        return particle
    full = xi * pk["density_kg_m3"] * pk["cp_J_kgK"]
    return dataclasses.replace(
        particle, rho_pack=float(pk["density_kg_m3"]), cp_pack=float(pk["cp_J_kgK"]),
        lambda_pack=float(pk["conductivity_W_mK"]),
        pack_advected_fraction=float(pk.get("advected_heat_capacity_J_m3K", full)) / full)


def zone_flow_area(z: dict) -> float:
    """Cross-section of the zone for the solid and the gas [m²]."""
    if "free_area_m2" in z:
        return z["free_area_m2"]
    if "diameter_m" in z:
        return math.pi * z["diameter_m"] ** 2 / 4.0
    return cross_sectional_area(z["side_wall"]["width_m"], z["side_wall"]["depth_m"])


def zone_solid_velocity(zeolite_flow_kg_min: float, z: dict, particle: ParticleParams) -> float:
    """
    Solid velocity in the zone.

    Args:
        zeolite_flow_kg_min (float): Solid mass flow [kg/min].
        z (dict): The zone block of the equipment.
        particle (ParticleParams): The particle of the zone; its bulk density
            (1 − ε − ξ)·ρ_p is used when the zone has no `bulk_density_kg_m3`.

    Returns:
        float: Solid velocity [m/s], negative (the solid moves down).
    """
    area = zone_flow_area(z)
    rho_bulk = z.get("bulk_density_kg_m3")
    if rho_bulk is None:
        rho_bulk = (1.0 - particle.ead - particle.xi_pack) * particle.rhos
    return solid_velocity(zeolite_flow_kg_min, rho_bulk, area)
