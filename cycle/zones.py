"""
Zones of a complete input file.
"""
import dataclasses
import logging
import os
import time
from dataclasses import dataclass

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from pyMBTSA import models as zm
from pyMBTSA.correlations.adsorption import modifier_fractions
from pyMBTSA.correlations.virial_table import build_virial_table, outside_virial_domain
from pyMBTSA.cycle.case import CaseError, check_structure, mesh_study_block
from pyMBTSA.equipment.assembler import (build_adsorption_params, build_cooling_params,
                                         build_desorption_params)
from pyMBTSA.equipment.loader import (check_equipment, zone_flow_area, zone_particle,
                                      zone_solid_velocity)
from pyMBTSA.equipment.plate_exchanger import baffle_plate_params, coil_plate_oil_params
from pyMBTSA.equipment.tube_exchanger import tube_exchanger_from_input
from pyMBTSA.models.adsorption import initialize_conditions as adsorption_ic
from pyMBTSA.models.cooling import (initialize_conditions as thermal_ic,
                                    initialize_conditions_purge as purge_ic)
from pyMBTSA.models.desorption import initialize_conditions as desorption_ic
from pyMBTSA.models.params import CoolingInputs, DesorptionInputs, OperatingInputs, gas_tables
from pyMBTSA.models.precooling import initialize_conditions as precooling_ic
from pyMBTSA.models.species import DRY_CO2_N2, Species
from pyMBTSA.numerics.mesh import MESH_SIDES
from pyMBTSA.properties.fluids import liquid_table
from pyMBTSA.properties.gas import CATALOG, gas_data
from pyMBTSA.properties.sorbent import load_material
from pyMBTSA.utils.constants import ZERO_C_K as K, R
from pyMBTSA.utils.flow import gas_velocity


log = logging.getLogger(__name__)

SPECS = {"adsorption": zm.ADSORPTION, "preheating": zm.PREHEATING,
         "desorption": zm.DESORPTION, "precooling": zm.PRECOOLING,
         "cooling": zm.COOLING_PURGE}
MODEL_KEYS = {"ldf", "h_gas_particle", "axial_dispersion", "dispersion_form",
              "thermal_dispersion", "reynolds", "wall", "pressure", "h_sorbent_tube",
              "water_film", "film_velocity_m_s", "feed_inlet"}
FEED_INLETS = {"danckwerts": zm.DANCKWERTS, "velocity": zm.FEED_INLET}
EXCHANGERS = {"preheating": {"tubes"}, "desorption": {"tubes", "baffle_plates"},
              "precooling": {"tubes"}, "cooling": {"tubes", "coil_plates_oil"}}
MODEL_FIELDS = {"ldf": "kldf_mode", "h_gas_particle": "nu_mode",
                "thermal_dispersion": "lambda_mode", "axial_dispersion": "dz_mode",
                "dispersion_form": "disp_mode", "reynolds": "re_mode"}
ZONE_NUMERICS = {"solver", "mesh", "beta", "mesh_side", "dt0", "rtol", "atol", "max_steps",
                 "atol_per_block", "t_final_over_t_res", "scheme", "limiter"}
ZONE_NUMERICS_REQUIRED = ("solver", "mesh", "dt0", "rtol", "atol", "max_steps", "atol_per_block",
                          "t_final_over_t_res")
NUMERICS_KEYS = ({"N", "scheme", "limiter", "initial_condition", "initial_bed_T_C",
                  "steady_rtol", "steady_atol", "n_save", "virial_table",
                  "tear", "n_cycles", "mesh_study", "output_dir", "save_figures", "save_animations",
                  "timing_reps"}
                 | ZONE_NUMERICS | set(SPECS))
CASE_KEYS = {"name", "source", "isotherm", "zones", "regime", "species"}
SPECIES_KEYS = ("gas", "balance", "adsorbing")
ZONE_KEYS = {"solid_in_isolated", "pressure_kPa", "gas", "fluid"}
GAS_KEYS = {"adsorption": {"inlet", "outlet", "inlet_isolated"},
            "preheating": {"outlet", "bottom"}, "desorption": {"outlet", "top", "top_isolated", "top_feed_ratio"},
            "precooling": {"inlet", "outlet", "inlet_guess"},
            "cooling": {"inlet", "outlet", "purge"}}
GAS_INLETS = {"adsorption": ("inlet_isolated", ("velocity_m_s", "T_C")),
              "precooling": ("inlet_guess", ("flow_mol_s", "T_C")),
              "cooling": ("purge", ("flow_mol_s", "T_C"))}
PURGE_FROM_KEYS = ("flow_mol_s", "T_C", "from")
GAS_ENDS = {"preheating": ("bottom", {"wall": zm.CLOSED_BOTTOM,
                                     "moves_with_solid": zm.BOTTOM_WITH_SOLID}),
            "desorption": ("top", {"wall": zm.CLOSED_TOP, "moves_with_solid": zm.TOP_WITH_SOLID,
                                   "feed": zm.TOP_WITH_SOLID})}
TOP_GAS_KEYS = ("T_C",)
FLUID_KEYS = {"name", "circuit", "flow_kg_s", "T_in_C", "T_in_guess_C"}
PLATE_FLUID_KEYS = {"baffle_plates": ("name", "y_CO2", "flow_m3_h", "T_in_C"),
                    "coil_plates_oil": ("name", "flow_m3_h", "T_in_C")}
FLUID_BLOCK_KEYS = {"name", "source", "phase", "valid_range_C", "properties"}
FEED_KEYS = (("flow_kg_s", "T_C", "P_kPa"), ("flow_m3_h", "T_C"))
TEAR_KEYS = ("water_K", "solid_T_K", "solid_q_mol_kg", "gas_mol_s", "gas_y", "gas_T_K")
CYCLE_TARGETS = ("{p}_purity_pct", "{p}_capture_pct", "{p}_captured_kg_s",
                 "productivity_kg{p}_t_h", "thermal_duty_MJ_kg{p}", "y_{p}_vent",
                 "y_{p}_product", "y_{p}_product_mean", "{p}_recovery_pct",
                 "{p}_recovery_linear_pct", "{p}_recovery_exact_pct",
                 "delta_q_{p}_ads_mol_kg", "delta_q_{p}_des_mol_kg")
ZONE_TARGETS = ("T_solid_in_C", "T_solid_out_C", "T_rise_C", "T_fluid_out_C", "q_{a}_out_mol_kg",
                "q_{a}_bottom_mol_kg", "y_{e}_bottom", "y_{e}_top", "y_{e}_max")
WATER_TARGETS = {"heat_duty_MW", "T_water_out_C"}
H_SORBENT_TUBE = {"correlation": "mondino_eq11", "a": None, "b": None, "k_g_W_mK": None}
WATER_FILM = {"correlation": set(), "fixed": {"h_W_m2K"}}


def require(d, keys, where):
    """
    Checks that `d` is a block holding `keys`.

    Args:
        d (dict): Block of the input.
        keys (Iterable[str]): Required keys.
        where (str): Name of the block, for the message.

    Raises:
        CaseError: `d` is not a dict or misses a key.
    """
    if not isinstance(d, dict):
        raise CaseError(f"{where} must be a block, got {d!r}")
    missing = [k for k in keys if k not in d]
    if missing:
        raise CaseError(f"{where}: missing {missing}")


def only(d, allowed, where):
    """
    Checks that `d` has no key outside `allowed`.

    Args:
        d (dict): Block of the input.
        allowed (Iterable[str]): Allowed keys.
        where (str): Name of the block, for the message.

    Raises:
        CaseError: `d` has an unknown key.
    """
    extra = sorted(set(d) - set(allowed))
    if extra:
        raise CaseError(f"{where}: unknown keys {extra} (allowed: {sorted(allowed)})")


def exactly(d, keys, where):
    """
    Checks that `d` holds exactly `keys`.

    Args:
        d (dict): Block of the input.
        keys (Iterable[str]): Keys.
        where (str): Name of the block, for the message.

    Raises:
        CaseError: A key is missing or unknown.
    """
    require(d, keys, where)
    only(d, keys, where)


def numbers(d, keys, where, positive=False):
    """
    Checks that the values of `keys` in `d` are numbers (not booleans).

    Args:
        d (dict): Block of the input.
        keys (Iterable[str]): Keys to check.
        where (str): Name of the block, for the message.
        positive (bool): Also requires values > 0.

    Raises:
        CaseError: A value is not a number, or not positive when required.
    """
    for k in keys:
        v = d[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise CaseError(f"{where}.{k} = {v!r} is not a number")
        if positive and v <= 0:
            raise CaseError(f"{where}.{k} = {v} must be positive")


def y_keys(d: dict, suffix: str = "") -> tuple:
    """
    Keys `y_<sp><suffix>` of the explicit species of the case.

    Args:
        d (dict): The input.
        suffix (str): Suffix of the keys, such as `"_guess"`.

    Returns:
        tuple: The keys.
    """
    return tuple(f"y_{x}{suffix}" for x in case_species(d).explicit)


def solid_keys(d: dict, carried: bool = False) -> tuple:
    """
    Keys of a solid block of the input.

    Args:
        d (dict): The input.
        carried (bool): Adds `gas_<sp>_mol_m3` of the explicit species (gas carried with the solid).

    Returns:
        tuple: `T_C` and `q_<sp>_mol_kg` of the adsorbing species, then the carried gas keys.
    """
    sp = case_species(d)
    keys = ("T_C",) + tuple(f"q_{x}_mol_kg" for x in sp.adsorbing)
    return keys + (tuple(f"gas_{x}_mol_m3" for x in sp.explicit) if carried else ())


def targets(names, d: dict) -> set:
    """
    Expands target name templates for the species of the case.

    Args:
        names (Iterable[str]): Templates with `{p}` (product), `{a}` (each adsorbing) or
            `{e}` (each explicit species).
        d (dict): The input.

    Returns:
        set: The target names.
    """
    sp = case_species(d)
    out = set()
    for n in names:
        if "{a}" in n:
            out |= {n.format(a=x) for x in sp.adsorbing}
        elif "{e}" in n:
            out |= {n.format(e=x) for x in sp.explicit}
        else:
            out.add(n.format(p=sp.product))
    return out


def check_species(d: dict):
    """
    Checks `case.species` and the `gases` block of the species outside the catalog.

    Args:
        d (dict): The input.

    Raises:
        CaseError: The species or their properties are not valid.
    """
    sp = d["case"].get("species")
    if sp is None:
        if d.get("gases"):
            raise CaseError("gases: is read only with case.species (without it the case is "
                            "the dry binary CO2/N2)")
        return
    require(sp, SPECIES_KEYS, "case.species")
    only(sp, SPECIES_KEYS + ("condensable",), "case.species")
    for k in ("gas", "adsorbing") + (("condensable",) if "condensable" in sp else ()):
        if not isinstance(sp[k], list) or not all(isinstance(x, str) for x in sp[k]):
            raise CaseError(f"case.species.{k} = {sp[k]!r}: a list of species names")
    extra = [x for x in (d.get("gases") or {}) if x not in sp["gas"]]
    if extra:
        raise CaseError(f"gases: {extra} are not in case.species.gas")
    try:
        case_species(d)
    except CaseError:
        raise
    except (ValueError, KeyError, TypeError) as e:
        raise CaseError(f"case.species / gases: {e}") from None


def gas_block(d: dict, zone: str) -> dict:
    """
    Gas block of a zone.

    Args:
        d (dict): The input.
        zone (str): Zone.

    Returns:
        dict: The block; empty for a zone without gas phase (`gas: none`).
    """
    g = d[zone]["gas"]
    return {} if g == "none" else g


def exchanger_type(d: dict, zone: str):
    """
    Exchanger type of a zone.

    Args:
        d (dict): The input.
        zone (str): Zone.

    Returns:
        str | None: `equipment.<zone>.exchanger.type`, or None without an exchanger.
    """
    hx = d["equipment"][zone].get("exchanger", "none")
    return hx.get("type") if isinstance(hx, dict) else None


def check_model(d: dict):
    """
    Checks the `model` block.

    Args:
        d (dict): The input.

    Raises:
        CaseError: The block is not valid for the zones of the case.
    """
    model, zones = d["model"], d["case"]["zones"]
    only(model, MODEL_KEYS, "model")
    require(model, MODEL_FIELDS, "model")
    if "adsorption" in zones:
        require(model, ("feed_inlet",), "model")
        if model["feed_inlet"] not in FEED_INLETS:
            raise CaseError(f"model.feed_inlet = {model['feed_inlet']!r}: use "
                                f"{' or '.join(FEED_INLETS)}")
    elif "feed_inlet" in model:
        raise CaseError("model.feed_inlet is read only with an adsorption zone")
    if model.get("wall", "gas_only") != "gas_only":
        raise CaseError("model.wall: the tube exchanger exchanges only with the gas (gas_only)")
    if model.get("pressure", "fixed") != "fixed":
        raise CaseError("model.pressure: the zone model takes a fixed pressure per zone")
    tubes = [z for z in zones if exchanger_type(d, z) == "tubes"]
    if not tubes:
        only(model, MODEL_KEYS - {"h_sorbent_tube", "water_film", "film_velocity_m_s"}, "model")
        return
    require(model, ("h_sorbent_tube", "water_film"), "model")
    hs = model["h_sorbent_tube"]
    exactly(hs, H_SORBENT_TUBE, "model.h_sorbent_tube")
    if hs["correlation"] != H_SORBENT_TUBE["correlation"]:
        raise CaseError(f"model.h_sorbent_tube.correlation = {hs['correlation']!r}: the "
                            f"zone model has {H_SORBENT_TUBE['correlation']!r} (Eq. 11)")
    numbers(hs, ("a", "b", "k_g_W_mK"), "model.h_sorbent_tube", positive=True)
    film = model["water_film"]
    require(film, ("mode",), "model.water_film")
    if film["mode"] not in WATER_FILM:
        raise CaseError(f"model.water_film.mode = {film['mode']!r}: use {list(WATER_FILM)}")
    exactly(film, {"mode"} | WATER_FILM[film["mode"]], f"model.water_film ({film['mode']})")
    numbers(film, WATER_FILM[film["mode"]], "model.water_film", positive=True)
    if model["ldf"] == "lumped":
        require(model, ("film_velocity_m_s",), "model (ldf lumped)")
        exactly(model["film_velocity_m_s"], tubes, "model.film_velocity_m_s")
        numbers(model["film_velocity_m_s"], tubes, "model.film_velocity_m_s", positive=True)
    elif "film_velocity_m_s" in model:
        raise CaseError(f"model.film_velocity_m_s is read only with ldf: lumped "
                            f"(ldf: {model['ldf']})")


def zone_numerics(d: dict, zone: str) -> dict:
    """
    Numerics of one zone.

    Args:
        d (dict): The input.
        zone (str): Zone.

    Returns:
        dict: For each key of `ZONE_NUMERICS`, the value of `numerics.<zone>`, else that of
            `numerics`, else None.
    """
    num = d["numerics"]
    blk = num.get(zone, {})
    return {k: blk.get(k, num.get(k)) for k in ZONE_NUMERICS}


def steady_stop(d: dict) -> bool:
    """Whether the zones stop at the steady state (`numerics.steady_rtol` given)."""
    return "steady_rtol" in d["numerics"]


def check_numerics(d: dict):
    """
    Checks the `numerics` block and the `numerics.<zone>` blocks.

    Args:
        d (dict): The input.

    Raises:
        CaseError: The block is not valid.
    """
    num, zones = d["numerics"], d["case"]["zones"]
    y0_keys = tuple(f"initial_gas_{k}" for k in y_keys(d))
    only(num, NUMERICS_KEYS | set(y0_keys), "numerics")
    require(num, ("N", "scheme"), "numerics")
    for z in set(SPECS) & set(num):
        if z not in zones:
            raise CaseError(f"numerics.{z}: {z!r} is not in case.zones")
        only(num[z], ZONE_NUMERICS, f"numerics.{z}")
    for z in zones:
        zn = zone_numerics(d, z)
        missing = [k for k in ZONE_NUMERICS_REQUIRED if zn[k] is None]
        if missing:
            raise CaseError(f"numerics: {missing} for {z} (in numerics or numerics.{z})")
        if zn["mesh"] not in ("uniform", "nonuniform"):
            raise CaseError(f"numerics mesh of {z} = {zn['mesh']!r}: uniform or nonuniform")
        if (zn["mesh"] == "nonuniform") != (zn["beta"] is not None):
            raise CaseError(f"numerics beta of {z}: given with mesh nonuniform only, and "
                                "required by it")
        if zn["mesh_side"] is not None:
            if zn["mesh"] != "nonuniform":
                raise CaseError(f"numerics mesh_side of {z}: given with mesh nonuniform only")
            if zn["mesh_side"] not in MESH_SIDES:
                raise CaseError(f"numerics mesh_side of {z} = {zn['mesh_side']!r}: "
                                f"one of {MESH_SIDES}")
        numbers(zn, ("dt0", "rtol", "atol", "max_steps", "t_final_over_t_res"),
                f"numerics ({z})", positive=True)
        if not isinstance(zn["atol_per_block"], bool):
            raise CaseError(f"numerics atol_per_block of {z} must be true or false")
    if num["scheme"] == "vf":
        require(num, ("limiter",), "numerics")
    elif "limiter" in num:
        raise CaseError("numerics.limiter is read only with scheme: vf")
    for z in zones:
        zn = zone_numerics(d, z)
        if zn["scheme"] not in ("df", "vf"):
            raise CaseError(f"numerics scheme of {z} = {zn['scheme']!r}: df or vf")
        if zn["scheme"] == "vf" and zn["limiter"] is None:
            raise CaseError(f"numerics: {z} runs with vf and needs a limiter")
        if zn["scheme"] == "df" and num.get(z, {}).get("limiter") is not None:
            raise CaseError(f"numerics.{z}.limiter is read only with scheme: vf")
    exactly(num["N"], zones, "numerics.N")
    if ("steady_rtol" in num) != ("steady_atol" in num):
        raise CaseError("numerics: give steady_rtol and steady_atol (stop at the steady "
                            "state), or neither (run to t_final, saving n_save times)")
    if steady_stop(d):
        numbers(num, ("steady_rtol", "steady_atol"), "numerics", positive=True)
    else:
        require(num, ("n_save",), "numerics (no steady_rtol)")
        numbers(num, ("n_save",), "numerics", positive=True)
    if material_of(d).virial is not None:
        require(num, ("virial_table",), "numerics (Virial isotherm)")
        exactly(num["virial_table"], ("T_min_C", "T_max_C", "n_T"), "numerics.virial_table")
    elif "virial_table" in num:
        raise CaseError("numerics.virial_table is read only with a Virial isotherm")
    if "adsorption" in zones:
        require(num, ("initial_condition",), "numerics")
    else:
        only(num, (NUMERICS_KEYS | set(y0_keys)) - {"initial_condition", "initial_bed_T_C"},
             "numerics")
    gas0 = [z for z in ("preheating", "desorption") if z in zones]
    for key in y0_keys:
        if not gas0:
            if key in num:
                raise CaseError(f"numerics.{key} is read only for preheating and desorption")
            continue
        require(num, (key,), "numerics")
        exactly(num[key], gas0, f"numerics.{key}")
        for z in gas0:
            v = num[key][z]
            if v == "carried":
                gas = key.replace("initial_gas_y_", "gas_") + "_mol_m3"
                if z != "desorption":
                    raise CaseError(f"numerics.{key}: carried is for the desorption")
                if gas not in d[z]["solid_in_isolated"]:
                    raise CaseError(f"numerics.{key}.desorption: carried needs "
                                    f"desorption.solid_in_isolated.{gas}")
            else:
                numbers(num[key], (z,), f"numerics.{key}")
    carried = {num[k].get("desorption") == "carried" for k in y0_keys if "desorption" in num[k]}
    if len(carried) > 1:
        raise CaseError(f"numerics {list(y0_keys)}.desorption: carried for every explicit "
                        "species or for none")
    if "n_cycles" in num and (isinstance(num["n_cycles"], bool)
                              or not isinstance(num["n_cycles"], int) or num["n_cycles"] < 1):
        raise CaseError(f"numerics.n_cycles = {num['n_cycles']!r}: a whole number ≥ 1")
    if "mesh_study" in num:
        mesh_study_block(num["mesh_study"], zones)
    if "output_dir" in num and not isinstance(num["output_dir"], str):
        raise CaseError(f"numerics.output_dir = {num['output_dir']!r}: a folder")
    if "timing_reps" in num and (isinstance(num["timing_reps"], bool)
                                 or not isinstance(num["timing_reps"], int) or num["timing_reps"] < 0):
        raise CaseError(f"numerics.timing_reps = {num['timing_reps']!r}: a whole number ≥ 0")
    for key in ("save_figures", "save_animations"):
        if key in num and not isinstance(num[key], bool):
            raise CaseError(f"numerics.{key} = {num[key]!r}: true or false")
    if "tear" in num:
        exactly(num["tear"], TEAR_KEYS, "numerics.tear")
        numbers(num["tear"], TEAR_KEYS, "numerics.tear", positive=True)


ZONE_EXTRA_KEYS = {"adsorption": {"side_wall_U", "side_wall_T_C", "partial_contact",
                                  "axial_dispersion_factor"},
                   "desorption": {"h_wall_solid", "a_h"},
                   "cooling": {"h_wall_solid_W_m2K"}}


def check_zone(d: dict, z: str):
    """
    Checks the block of one zone, its gas and its exchanger fluid.

    Args:
        d (dict): The input.
        z (str): Zone.

    Raises:
        CaseError: The block is not valid.
    """
    zd, e = d[z], d["equipment"][z]
    only(zd, ZONE_KEYS | ZONE_EXTRA_KEYS.get(z, set()), z)
    require(zd, ("solid_in_isolated", "gas", "fluid"), z)
    carried = any(k.startswith("gas_") for k in zd["solid_in_isolated"])
    keys = solid_keys(d, carried)
    exactly(zd["solid_in_isolated"], keys, f"{z}.solid_in_isolated")
    numbers(zd["solid_in_isolated"], keys, f"{z}.solid_in_isolated")
    hx = exchanger_type(d, z)
    if z == "adsorption":
        check_side_wall(d)
        check_partial_contact(d, z)
        check_axial_dispersion_factor(d, z)
    if zd["gas"] == "none":
        if hx != "coil_plates_oil":
            raise CaseError(f"{z}.gas: none (no gas phase) is the thermal-only cooling with "
                                "the oil coil plates")
        if "pressure_kPa" in zd:
            raise CaseError(f"{z}.pressure_kPa is read only with a gas phase")
    else:
        require(zd, ("pressure_kPa",), z)
        numbers(zd, ("pressure_kPa",), z, positive=True)
        check_zone_gas(d, z)
    if z == "adsorption":
        if hx is not None:
            raise CaseError("equipment.adsorption: the adsorption has no exchanger")
        return
    if hx not in EXCHANGERS[z]:
        raise CaseError(f"equipment.{z}.exchanger.type = {hx!r}: the zone model has "
                            f"{sorted(EXCHANGERS[z])} for the {z}")
    if hx == "tubes":
        check_tube_fluid(d, z)
    else:
        check_plate_fluid(d, z, hx)
    if hx == "baffle_plates":
        require(zd, ("h_wall_solid",), z)
        h = zd["h_wall_solid"]
        if h == "kim2016":
            require(zd, ("a_h",), f"{z} (h_wall_solid: kim2016)")
        elif isinstance(h, bool) or not isinstance(h, (int, float)) or h <= 0:
            raise CaseError(f"{z}.h_wall_solid = {h!r}: kim2016 or a value in W/(m²·K)")
        if "a_h" in zd:
            numbers(zd, ("a_h",), z, positive=True)
    else:
        for k in ZONE_EXTRA_KEYS.get(z, set()) & {"h_wall_solid", "a_h"}:
            if k in zd:
                raise CaseError(f"{z}.{k} is read only with the baffled plates")
    if "h_wall_solid_W_m2K" in zd:
        if hx != "coil_plates_oil":
            raise CaseError(f"{z}.h_wall_solid_W_m2K is read only with the oil coil plates")
        numbers(zd, ("h_wall_solid_W_m2K",), z, positive=True)


PARTIAL_CONTACT_KEYS = ("gas_bypass_fraction", "contacted_solid_fraction")


def check_partial_contact(d: dict, z: str):
    """
    Checks `<zone>.partial_contact: {gas_bypass_fraction: phi, contacted_solid_fraction: f}`.

    A fraction phi of the gas (0 <= phi < 1) crosses the zone without meeting the solid,
    and the gas that does meet it (1 - phi) meets only a fraction f of the solid
    (0 < f <= 1); the rest of the solid (1 - f) crosses the zone without exchanging mass
    or heat. Both are calibration parameters of the real contactor (gas maldistribution,
    channeling, dead zones), not properties of the material.

    The contacted solid moves at the solid velocity of the zone (same residence time) in a
    region of f of the cross-section: the zone is solved with the flow area f*A, the solid
    flow f*ms and the gas flow (1 - phi)*Q, so the gas that meets the solid has the
    superficial velocity (1 - phi)*u/f. The streams that bypass the zone are mixed with its
    outlets by the pipeline (pipeline.bypass_outlet, pipeline.zone_solid_out).

    Args:
        d (dict): The input.
        z (str): Zone.

    Raises:
        CaseError: The block is not valid or a fraction is out of range.
    """
    zd = d[z]
    if "partial_contact" not in zd:
        return
    pc = zd["partial_contact"]
    if not isinstance(pc, dict):
        raise CaseError(f"{z}.partial_contact: a block with {list(PARTIAL_CONTACT_KEYS)}")
    exactly(pc, PARTIAL_CONTACT_KEYS, f"{z}.partial_contact")
    numbers(pc, PARTIAL_CONTACT_KEYS, f"{z}.partial_contact")
    phi, f = float(pc["gas_bypass_fraction"]), float(pc["contacted_solid_fraction"])
    if not 0.0 <= phi < 1.0:
        raise CaseError(f"{z}.partial_contact.gas_bypass_fraction = {phi!r}: a number in [0, 1)")
    if not 0.0 < f <= 1.0:
        raise CaseError(f"{z}.partial_contact.contacted_solid_fraction = {f!r}: "
                        f"a number in (0, 1]")


def check_axial_dispersion_factor(d: dict, z: str):
    """
    Checks `<zone>.axial_dispersion_factor: x` (optional, read only in the adsorption).

    The axial dispersion of the gas species given by model.axial_dispersion is multiplied
    by x > 0. A calibration parameter of the real contactor (backmixing of the gas,
    maldistribution, gas crossing the zone without effective contact), not a property of
    the material. Without the key the dispersion is that of the correlation.

    Args:
        d (dict): The input.
        z (str): Zone.

    Raises:
        CaseError: The factor is not a positive number.
    """
    zd = d[z]
    if "axial_dispersion_factor" in zd:
        numbers(zd, ("axial_dispersion_factor",), z, positive=True)


def partial_contact(d: dict, z: str):
    """
    Partial contact of a zone.

    Args:
        d (dict): The input.
        z (str): Zone.

    Returns:
        tuple | None: `(phi, f)`, the gas bypass fraction and the contacted solid fraction;
            None when the contact is ideal (no `partial_contact` block).
    """
    pc = d[z].get("partial_contact") if isinstance(d.get(z), dict) else None
    if pc is None:
        return None
    return float(pc["gas_bypass_fraction"]), float(pc["contacted_solid_fraction"])


def check_side_wall(d: dict):
    """
    Checks the side wall of the adsorption (`side_wall_U`, `side_wall_T_C`).

    Args:
        d (dict): The input.

    Raises:
        CaseError: The side wall is not valid.
    """
    zd, e = d["adsorption"], d["equipment"]["adsorption"]
    require(zd, ("side_wall_U",), "adsorption")
    U = zd["side_wall_U"]
    if U == "adiabatic":
        if "side_wall_T_C" in zd:
            raise CaseError("adsorption.side_wall_T_C is read only with a side wall "
                                "(side_wall_U not adiabatic)")
        return
    if U != "correlation" and (isinstance(U, bool) or not isinstance(U, (int, float)) or U < 0):
        raise CaseError(f"adsorption.side_wall_U = {U!r}: correlation, adiabatic or a "
                            "value in W/(m²·K)")
    if "side_wall" not in e:
        raise CaseError(f"adsorption.side_wall_U = {U!r} needs equipment.adsorption.side_wall")
    require(zd, ("side_wall_T_C",), "adsorption (side wall)")
    numbers(zd, ("side_wall_T_C",), "adsorption")


def check_zone_gas(d: dict, z: str):
    """
    Checks the gas block of a zone: its inlet, ends and top gas.

    Args:
        d (dict): The input.
        z (str): Zone.

    Raises:
        CaseError: The block is not valid.
    """
    zd = d[z]
    only(zd["gas"], GAS_KEYS[z], f"{z}.gas")
    if z in GAS_INLETS and not (z == "adsorption" and zd["gas"].get("inlet") == "feed"
                                and "inlet_isolated" not in zd["gas"]):
        key, keys = GAS_INLETS[z]
        keys = keys + y_keys(d)
        require(zd["gas"], (key,), f"{z}.gas")
        if key == "purge" and "from" in zd["gas"][key]:
            keys = PURGE_FROM_KEYS + y_keys(d, "_guess")
        exactly(zd["gas"][key], keys, f"{z}.gas.{key}")
        numbers(zd["gas"][key], [k for k in keys if k != "from"], f"{z}.gas.{key}")
    if z == "adsorption" and "inlet_isolated" not in zd["gas"] and "flow_m3_h" not in d["feed"]:
        raise CaseError("adsorption.gas: without inlet_isolated the zone run alone takes "
                            "the feed, which then needs flow_m3_h")
    if z in GAS_ENDS:
        end, modes = GAS_ENDS[z]
        require(zd["gas"], (end,), f"{z}.gas")
        if zd["gas"][end] not in modes:
            raise CaseError(f"{z}.gas.{end} = {zd['gas'][end]!r}: use {' or '.join(modes)}")
    if z == "desorption":
        if zd["gas"]["top"] == "feed":
            require(zd["gas"], ("top_feed_ratio",), f"{z}.gas")
            numbers(zd["gas"], ("top_feed_ratio",), f"{z}.gas")
            if float(zd["gas"]["top_feed_ratio"]) < 0:
                raise CaseError(f"{z}.gas.top_feed_ratio: zero or positive")
        elif "top_feed_ratio" in zd["gas"]:
            raise CaseError(f"{z}.gas.top_feed_ratio is used only with top: feed")
        if zd["gas"]["top"] in ("moves_with_solid", "feed"):
            require(zd["gas"], ("top_isolated",), f"{z}.gas")
            keys = TOP_GAS_KEYS + y_keys(d)
            exactly(zd["gas"]["top_isolated"], keys, f"{z}.gas.top_isolated")
            numbers(zd["gas"]["top_isolated"], keys, f"{z}.gas.top_isolated")
        elif "top_isolated" in zd["gas"]:
            raise CaseError(f"{z}.gas.top_isolated is used only with top: moves_with_solid or feed")


def check_tube_fluid(d: dict, z: str):
    """
    Checks the liquid of a tube exchanger.

    Args:
        d (dict): The input.
        z (str): Zone.

    Raises:
        CaseError: The block is not valid.
    """
    f = d[z]["fluid"]
    only(f, FLUID_KEYS, f"{z}.fluid")
    require(f, ("name", "circuit", "flow_kg_s"), f"{z}.fluid")
    if ("T_in_C" in f) == ("T_in_guess_C" in f):
        raise CaseError(f"{z}.fluid: give T_in_C (fixed inlet) or T_in_guess_C (inlet "
                            "from the circuit, guess when run alone), not both")
    T_key = "T_in_C" if "T_in_C" in f else "T_in_guess_C"
    numbers(f, ("flow_kg_s",), f"{z}.fluid", positive=True)
    numbers(f, (T_key,), f"{z}.fluid")
    check_fluid_range(d, z, T_key)


def check_plate_fluid(d: dict, z: str, hx: str):
    """
    Checks the fluid of a plate exchanger (gas for the baffled plates, liquid for the oil coil).

    Args:
        d (dict): The input.
        z (str): Zone.
        hx (str): Exchanger type.

    Raises:
        CaseError: The block is not valid.
    """
    f, keys = d[z]["fluid"], PLATE_FLUID_KEYS[hx]
    exactly(f, keys, f"{z}.fluid")
    numbers(f, keys[1:], f"{z}.fluid")
    numbers(f, ("flow_m3_h",), f"{z}.fluid", positive=True)
    phase = "gas" if hx == "baffle_plates" else "liquid"
    if d["fluids"][f["name"]].get("phase") != phase:
        raise CaseError(f"{z}.fluid: the {hx} take a {phase}; fluids.{f['name']} is not "
                            f"phase: {phase}")
    check_fluid_range(d, z, "T_in_C")


def check_fluid_range(d: dict, z: str, T_key: str):
    """
    Checks that the inlet temperature of a fluid lies in the valid range of its table.

    Args:
        d (dict): The input.
        z (str): Zone.
        T_key (str): Key of the inlet temperature in `<zone>.fluid`.

    Raises:
        CaseError: The temperature is out of range or the fluid block has unknown keys.
    """
    f = d[z]["fluid"]
    block = d["fluids"][f["name"]]
    only(block, FLUID_BLOCK_KEYS, f"fluids.{f['name']}")
    lo, hi = block.get("valid_range_C", (-float("inf"), float("inf")))
    if not lo <= f[T_key] <= hi:
        raise CaseError(f"{z}.fluid.{T_key} = {f[T_key]} is outside the valid range "
                            f"{lo}–{hi} °C of {f['name']!r}")


def check_cycle(d: dict):
    """
    Checks the blocks of the coupled cycle (case, solid, feed, recycle, targets) and the streams.

    Args:
        d (dict): The input.

    Raises:
        CaseError: A block is not valid.
    """
    case, zones = d["case"], d["case"]["zones"]
    only(case, CASE_KEYS, "case")
    if case.get("regime", "steady_state") != "steady_state":
        raise CaseError("case.regime: the zone model runs to steady state (steady_state)")
    flow = [k for k in ("flow_kg_s", "flow_kg_min") if k in d["solid"]]
    if len(flow) != 1:
        raise CaseError("solid: give flow_kg_s or flow_kg_min")
    exactly(d["solid"], (flow[0], "initial"), "solid")
    numbers(d["solid"], flow, "solid", positive=True)
    exactly(d["solid"]["initial"], solid_keys(d), "solid.initial")
    numbers(d["solid"]["initial"], solid_keys(d), "solid.initial")
    if "feed" in d:
        keys = FEED_KEYS[0] if "flow_kg_s" in d["feed"] else FEED_KEYS[1]
        exactly(d["feed"], keys + y_keys(d), "feed")
        numbers(d["feed"], keys, "feed", positive=True)
        numbers(d["feed"], y_keys(d), "feed")
        if any(float(d["feed"][k]) < 0.0 for k in y_keys(d)) or \
                sum(float(d["feed"][k]) for k in y_keys(d)) > 1.0:
            raise CaseError(f"feed: {list(y_keys(d))} must be ≥ 0 and add up to at most 1")
    if "recycle" in d:
        exactly(d["recycle"], ("enabled", "to"), "recycle")
        if not isinstance(d["recycle"]["enabled"], bool):
            raise CaseError("recycle.enabled must be true or false")
        if d["recycle"]["to"] != "feed":
            raise CaseError(f"recycle.to = {d['recycle']['to']!r}: the recycle goes to the feed")
    for k, t in (d.get("targets") or {}).items():
        if k != "cycle" and k not in zones:
            raise CaseError(f"targets.{k}: use cycle or a zone of case.zones")
        require(t, (), f"targets.{k}")
        if k == "cycle":
            allowed = targets(CYCLE_TARGETS, d)
        else:
            allowed = targets(ZONE_TARGETS, d) | (WATER_TARGETS if d[k]["fluid"] != "none"
                                                  else set())
        only(t, allowed, f"targets.{k}")
        numbers(t, t, f"targets.{k}")
    check_streams(d)


def check_streams(d: dict):
    """
    Checks the gas and water joining the zones, beyond `check_structure`.

    Args:
        d (dict): The input.

    Raises:
        CaseError: A connection is not valid.
    """
    zones = d["case"]["zones"]
    for z in zones:
        src = gas_block(d, z).get("inlet")
        if src in zones and gas_block(d, src).get("outlet") != z:
            raise CaseError(f"{z}.gas.inlet = {src!r}, but {src}.gas.outlet is "
                                f"{d[src]['gas'].get('outlet')!r}")
        if src == "feed" and "P_kPa" in d["feed"] and \
                float(d["feed"]["P_kPa"]) != float(d[z]["pressure_kPa"]):
            raise CaseError(f"feed.P_kPa = {d['feed']['P_kPa']} differs from "
                                f"{z}.pressure_kPa = {d[z]['pressure_kPa']}")
        purge = gas_block(d, z).get("purge") or {}
        if "from" in purge and (purge["from"] not in zones or
                                gas_block(d, purge["from"]).get("outlet") != "atmosphere"):
            raise CaseError(f"{z}.gas.purge.from = {purge['from']!r}: use a zone of "
                                "case.zones whose gas.outlet is atmosphere (the CO2-free product)")
    recycled = [z for z in zones if gas_block(d, z).get("outlet") == "recycle"]
    if recycled and not (d.get("recycle") or {}).get("enabled"):
        raise CaseError(f"{recycled}: gas.outlet recycle needs recycle.enabled: true")
    if (d.get("recycle") or {}).get("enabled") and not recycled:
        raise CaseError("recycle.enabled: true, but no zone has gas.outlet: recycle")
    for i, z in enumerate(zones):
        below = zones[i + 1] if i + 1 < len(zones) else None
        if gas_block(d, z).get("bottom") == "moves_with_solid" and "df" in (
                zone_numerics(d, x)["scheme"] for x in (z, below) if x is not None):
            raise CaseError(f"{z}.gas.bottom: moves_with_solid runs with scheme: vf in {z} "
                                f"and {below} (with df "
                                "the first-order upwind switches side at the stagnation point "
                                "and the implicit solver stalls)")
        if gas_block(d, z).get("bottom") == "moves_with_solid" and (
                below is None or gas_block(d, below).get("top") != "moves_with_solid"):
            raise CaseError(f"{z}.gas.bottom: moves_with_solid needs the next zone in "
                                f"case.zones with gas.top: moves_with_solid (got {below!r})")
        above = zones[i - 1] if i > 0 else None
        if gas_block(d, z).get("top") == "moves_with_solid" and (
                above is None or gas_block(d, above).get("bottom") != "moves_with_solid"):
            raise CaseError(f"{z}.gas.top: moves_with_solid needs the zone above in "
                                f"case.zones with gas.bottom: moves_with_solid (got {above!r})")
    water_loops(d)


def water_loops(d: dict) -> dict:
    """
    Liquid circuits that join two zones: the liquid leaving one enters the other.

    Args:
        d (dict): The input.

    Returns:
        dict: `{circuit: (first, second)}`, zones in the order of the solid.

    Raises:
        CaseError: A circuit of one zone has no fixed `T_in_C`, or a circuit is not valid.
    """
    zones, circuits, loops = d["case"]["zones"], {}, {}
    for z in zones:
        if exchanger_type(d, z) == "tubes":
            circuits.setdefault(d[z]["fluid"]["circuit"], []).append(z)
    for c, zs in circuits.items():
        f = [d[z]["fluid"] for z in zs]
        if len(zs) == 1:
            if "T_in_C" not in f[0]:
                raise CaseError(f"{zs[0]}.fluid: circuit {c!r} has only this zone, so "
                                    "the inlet is fixed (T_in_C, not T_in_guess_C)")
            continue
        if len(zs) > 2:
            raise CaseError(f"fluid.circuit {c!r} joins {zs}: the cycle joins two zones")
        if any("T_in_C" in x for x in f):
            raise CaseError(f"fluid.circuit {c!r}: the inlets of {zs} come from the "
                                "circuit (T_in_guess_C, not T_in_C)")
        if f[0]["name"] != f[1]["name"] or float(f[0]["flow_kg_s"]) != float(f[1]["flow_kg_s"]):
            raise CaseError(f"fluid.circuit {c!r}: {zs} need the same fluid and flow_kg_s")
        loops[c] = tuple(zs)
    return loops


def check_runnable(d: dict):
    """
    Checks what the coupled cycle needs beyond a valid file.

    Args:
        d (dict): The input.

    Raises:
        CaseError: The case cannot run as a coupled cycle.
    """
    zones = d["case"]["zones"]
    if "n_cycles" not in d["numerics"]:
        raise CaseError("the coupled cycle needs numerics.n_cycles (most passes)")
    if gas_block(d, zones[0]).get("inlet") != "feed":
        raise CaseError(f"the coupled cycle starts at the zone with the feed "
                            f"({zones[0]}.gas.inlet = {d[zones[0]]['gas'].get('inlet')!r})")
    for z in zones:
        src = gas_block(d, z).get("inlet")
        if src in zones and zones.index(src) > zones.index(z) and "inlet_guess" not in d[z]["gas"]:
            raise CaseError(f"{z}.gas: the gas from {src} comes later in the pass, so it "
                                "needs inlet_guess")


def check_zone_case(d: dict):
    """
    Checks the whole input file for the zone model.

    Args:
        d (dict): The input.

    Raises:
        CaseError: The file does not describe a valid case.
    """
    check_structure(d)
    only(d["case"], CASE_KEYS, "case")
    check_species(d)
    require(d, ("model", "numerics"), "input file")
    check_model(d)
    check_numerics(d)
    try:
        check_equipment(d["equipment"])
        for name in {d[z]["fluid"]["name"] for z in d["case"]["zones"] if d[z]["fluid"] != "none"}:
            if d["fluids"][name].get("phase") == "liquid":
                liquid_table(d["fluids"][name], name)
    except ValueError as e:
        raise CaseError(str(e)) from None
    for z in d["case"]["zones"]:
        if z not in SPECS:
            raise CaseError(f"zone {z!r}: the zone model has {list(SPECS)}")
        check_zone(d, z)
    check_cycle(d)


def material_of(d: dict):
    """
    Adsorbent of the case.

    Args:
        d (dict): The input.

    Returns:
        Material: The material with the isotherm of `case.isotherm`.
    """
    return load_material(d["material"], isotherm=d["case"]["isotherm"], species=case_species(d))


def case_species(d: dict) -> Species:
    """
    Species of the case.

    Args:
        d (dict): The input.

    Returns:
        Species: From `case.species`, or the dry binary CO2/N2 when it is absent.

    Raises:
        CaseError: A species is neither in the catalog nor in `gases`.
    """
    sp = d["case"].get("species")
    if sp is None:
        return DRY_CO2_N2
    gases = d.get("gases") or {}
    data = []
    for x in sp["gas"]:
        if x in CATALOG:
            if x in gases:
                raise CaseError(f"gases.{x}: {x} is in the catalog of properties.gas; the "
                                "gases: block is for the other species")
            data.append(CATALOG[x])
        elif x in gases:
            data.append(gas_data(x, gases[x]))
        else:
            raise CaseError(f"case.species.gas: {x} is not in the catalog ({list(CATALOG)}); "
                            f"give its properties in gases.{x}")
    return Species(gas=tuple(sp["gas"]), balance=sp["balance"],
                   adsorbing=tuple(sp["adsorbing"]), condensable=tuple(sp.get("condensable", ())),
                   data=tuple(data))


def solid_state(d: dict, s: dict) -> dict:
    """
    Solid state from a solid block of the input.

    Args:
        d (dict): The input.
        s (dict): `{T_C, q_<sp>_mol_kg[, gas_<sp>_mol_m3]}`.

    Returns:
        dict: `{T_K, q_<sp>[, Cg_<sp>]}`.
    """
    sp = case_species(d)
    out = dict(T_K=K + float(s["T_C"]))
    out.update({f"q_{x}": float(s[f"q_{x}_mol_kg"]) for x in sp.adsorbing})
    out.update({f"Cg_{x}": float(s[f"gas_{x}_mol_m3"]) for x in sp.explicit
                if f"gas_{x}_mol_m3" in s})
    return out


def isolated_solid(d: dict, zone: str) -> dict:
    """Solid state of `<zone>.solid_in_isolated` (the zone run alone)."""
    return solid_state(d, d[zone]["solid_in_isolated"])


def isolated_purge(d: dict) -> dict:
    """
    Purge of the cooling run alone.

    Args:
        d (dict): The input.

    Returns:
        dict: `{flow_mol_s, y_<sp>, T_C}`; with `from`, `y_<sp>` is `y_<sp>_guess`.
    """
    p = d["cooling"]["gas"]["purge"]
    out = dict(flow_mol_s=p["flow_mol_s"], T_C=p["T_C"])
    for x in case_species(d).explicit:
        out[f"y_{x}"] = p.get(f"y_{x}", p.get(f"y_{x}_guess"))
    return out


def gas_y(d: dict, g: dict) -> jnp.ndarray:
    """
    Mole fractions of the explicit species of a gas block.

    Args:
        d (dict): The input.
        g (dict): Gas block with `y_<sp>`.

    Returns:
        jnp.ndarray: Shape (n_explicit,).
    """
    return jnp.array([float(g[f"y_{x}"]) for x in case_species(d).explicit])


def solid_q(d: dict, s: dict) -> jnp.ndarray:
    """
    Loadings of the adsorbing species of a solid state.

    Args:
        d (dict): The input.
        s (dict): Solid state with `q_<sp>` [mol/kg].

    Returns:
        jnp.ndarray: Shape (n_adsorbing,).
    """
    return jnp.array([s[f"q_{x}"] for x in case_species(d).adsorbing])


def solid_flow_kg_min(d: dict) -> float:
    """Solid flow of the input [kg/min]."""
    s = d["solid"]
    return float(s["flow_kg_min"]) if "flow_kg_min" in s else 60.0 * float(s["flow_kg_s"])


def solid_flow_kg_s(d: dict) -> float:
    """Solid flow of the input [kg/s]."""
    s = d["solid"]
    return float(s["flow_kg_s"]) if "flow_kg_s" in s else float(s["flow_kg_min"]) / 60.0


def isolated_water_T_C(d: dict, zone: str) -> float:
    """Inlet temperature of the exchanger liquid of the zone run alone [°C]."""
    f = d[zone]["fluid"]
    return float(f["T_in_C"] if "T_in_C" in f else f["T_in_guess_C"])


@dataclass
class ZoneBuild:
    """
    One zone ready to integrate.

    Attributes:
        zone (str): Zone.
        spec (ZoneSpec): State layout and boundary conditions.
        params (object): Parameters of the right-hand side.
        ic (Callable): `ic(params)` returns the initial state.
        N (int): Mesh points.
        L (float): Height [m].
        A (float): Flow area [m²] (f·A under a partial contact).
        P (float): Pressure [Pa]; None without gas.
        vs (float): Solid velocity [m/s], negative.
        t_res (float): Residence time [s].
        t_final (float): End time of the integration [s].
        timing (dict): Cost of the solve (`solve_timing`), with `numerics.timing_reps` > 0.
    """
    zone: str
    spec: object
    params: object
    ic: object
    N: int
    L: float
    A: float
    P: float
    vs: float
    t_res: float
    t_final: float
    timing: dict = None


def model_fields(model: dict) -> dict:
    """Model choices of the `model` block as fields of the parameters (`MODEL_FIELDS`)."""
    return {f: model[k] for k, f in MODEL_FIELDS.items()}


def zone_spec(d: dict, zone: str):
    """
    Specification of a zone with the species, gas ends, film velocity and scheme of the input.

    Args:
        d (dict): The input.
        zone (str): Zone.

    Returns:
        ZoneSpec: The specification.
    """
    num, spec = zone_numerics(d, zone), SPECS[zone]
    spec = dataclasses.replace(spec, species=case_species(d))
    if zone in GAS_ENDS:
        end, modes = GAS_ENDS[zone]
        spec = dataclasses.replace(spec, gas_bc=modes[d[zone]["gas"][end]])
    if zone != "adsorption" and d["model"]["ldf"] == "lumped":
        spec = dataclasses.replace(spec, u_film=float(d["model"]["film_velocity_m_s"][zone]))
    if num["scheme"] == "vf":
        spec = dataclasses.replace(spec, scheme="vf", limiter=num["limiter"])
    return spec


def uniform_dz(p, N):
    """Parameters with a scalar `geometry.dz` expanded to an array of N - 1 spacings."""
    if np.ndim(p.geometry.dz) == 0:
        p = dataclasses.replace(p, geometry=dataclasses.replace(
            p.geometry, dz=np.full(N - 1, float(p.geometry.dz))))
    return p


def build_zone(d: dict, zone: str, mat=None, solid_in: dict = None, water_T_C: float = None,
               gas_in: dict = None, wall_in=None) -> ZoneBuild:
    """
    Builds one zone of a checked input file. The inputs not given are those of the zone run alone.

    Args:
        d (dict): The input.
        zone (str): Zone.
        mat (Material): Adsorbent. Default: `material_of(d)`.
        solid_in (dict): `{T_K, q_<sp>}` of the adsorbing species, and `Cg_<sp>` of the gas
            carried with the solid when `numerics.initial_gas_y_<sp>.desorption` is `carried`.
        water_T_C (float): Inlet temperature of the exchanger liquid [°C].
        gas_in (dict): Adsorption: `{velocity_m_s | flow_m3_h, y_<sp>, T_C}`; precooling and
            cooling: `{flow_mol_s, y_<sp>, T_C}`; desorption with `gas.top` not `wall`:
            `{y_<sp>, T_C}` and, from the zone above, `flow_mol_s` (without it, the gas
            entering with the solid, ε·|v_s|·P/(R·T)).
        wall_in (Array): Exchanger wall profile of the previous pass (plate zones); None for
            a cold start.

    Returns:
        ZoneBuild: The zone.
    """
    mat = mat or material_of(d)
    eq = d["equipment"][zone]
    z = dict(zone=zone, mat=mat, eq=eq, zd=d[zone], num=zone_numerics(d, zone),
             solid_in=solid_in or isolated_solid(d, zone), N=int(d["numerics"]["N"][zone]),
             L=float(eq["height_m"]), A=zone_flow_area(eq), particle=zone_particle(eq, mat),
             spec=zone_spec(d, zone))
    pc = partial_contact(d, zone)
    if pc is not None:
        z["A"] = pc[1] * z["A"]
    z["tables"] = gas_tables(z["spec"].species)
    z["vs"] = zone_solid_velocity(solid_flow_kg_min(d), eq, z["particle"])
    z["P"] = float(d[zone]["pressure_kPa"]) * 1e3 if d[zone]["gas"] != "none" else None
    if zone == "adsorption":
        return build_adsorption(d, z, gas_in)
    hx = exchanger_type(d, zone)
    if hx == "baffle_plates":
        return build_baffle_desorption(d, z, wall_in, gas_in)
    if hx == "coil_plates_oil":
        return build_thermal_cooling(d, z, wall_in)
    return build_tube_zone(d, z, water_T_C, gas_in)


def equilibrium(mat) -> dict:
    """Isotherm, heat of adsorption and kinetics arguments of the `build_*_params` of a material."""
    if mat.virial is not None:
        return dict(isotherm_mode="virial", virial=mat.virial, kinetics=mat.kinetics)
    return dict(isotherm_mode="sips", isotherms=mat.sips, enthalpy=mat.enthalpy,
                kinetics=mat.kinetics)


def with_model(d: dict, p, mat):
    """Parameters with the model choices of the input and, for a Virial isotherm, the tabulated Virial mode."""
    if mat.virial is not None:
        p = dataclasses.replace(p, isotherm_mode="virial_tab", virial=mat.virial,
                                kinetics=mat.kinetics)
    return dataclasses.replace(p, **model_fields(d["model"]))


def mesh_args(z: dict) -> dict:
    """Mesh of the zone; without mesh_side, the refined end is the default of the builder."""
    n = z["num"]
    a = dict(mesh_type=n["mesh"], beta=1.0 if n["mesh"] == "uniform" else float(n["beta"]))
    if n["mesh_side"] is not None:
        a["side"] = n["mesh_side"]
    return a


def zone_build(z: dict, params, ic, L: float, t_res: float) -> ZoneBuild:
    """ZoneBuild from the working dict of `build_zone`; t_final = numerics.t_final_over_t_res · t_res."""
    return ZoneBuild(zone=z["zone"], spec=z["spec"], params=params, ic=ic, N=z["N"], L=L,
                     A=z["A"], P=z["P"], vs=z["vs"], t_res=t_res,
                     t_final=float(z["num"]["t_final_over_t_res"]) * t_res)


def build_adsorption(d: dict, z: dict, gas_in: dict = None) -> ZoneBuild:
    """
    Builds the adsorption, with the gas entering from below.

    The gas is `gas_in`, else `gas.inlet_isolated`, else the feed. With a side wall, the
    column wall is at `side_wall_T_C`. t_res is the longer of the solid and gas residence times.

    Args:
        d (dict): The input.
        z (dict): Working dict of `build_zone`.
        gas_in (dict): Gas entering the zone.

    Returns:
        ZoneBuild: The zone.
    """
    zd, mat, N, L, A, P, vs = z["zd"], z["mat"], z["N"], z["L"], z["A"], z["P"], z["vs"]
    s = z["solid_in"]
    g = gas_in or zd["gas"].get("inlet_isolated") or d["feed"]
    pc = partial_contact(d, "adsorption")
    if "velocity_m_s" in g:
        u_in = float(g["velocity_m_s"])
        if pc is not None:
            u_in = u_in / pc[1]
        Qg = u_in * A * 3600.0
    else:
        Qg = float(g["flow_m3_h"])
        u_in = gas_velocity(Qg, A)
    if pc is not None:
        u_in, Qg = (1.0 - pc[0]) * u_in, (1.0 - pc[0]) * Qg
    y_in, Tg_in = gas_y(d, g), K + float(g["T_C"])
    T_lat = K + float(zd["side_wall_T_C"]) if "side_wall_T_C" in zd else s["T_K"]
    inp = OperatingInputs(Tg_in=Tg_in, Ts_in=s["T_K"], T_lat=T_lat, pressure_Pa=P,
                          y_in=y_in, q_in=solid_q(d, s), vs_ads=vs, u_feed=u_in, Qg=Qg)
    p = build_adsorption_params(inp, N=N, L=L, tables=z["tables"], particle=z["particle"],
                                side_wall=z["eq"].get("side_wall"), **mesh_args(z),
                                **equilibrium(mat))
    U = zd["side_wall_U"]
    if isinstance(U, str):
        p = dataclasses.replace(p, U_mode=U)
    else:
        p = dataclasses.replace(p, U_mode="fixed", U_fixed=float(U))
    p = with_model(d, p, mat)
    if "axial_dispersion_factor" in zd:
        p = dataclasses.replace(p, dax_factor=float(zd["axial_dispersion_factor"]))
    num = d["numerics"]
    if "initial_bed_T_C" in num:
        Ts_ic = K + float(num["initial_bed_T_C"])

        def ic(pp):
            p_ic = dataclasses.replace(pp, inputs=dataclasses.replace(pp.inputs, Ts_in=Ts_ic))
            y0 = adsorption_ic(p_ic, N, ic_mode=num["initial_condition"], spec=z["spec"])
            return y0.at[(z["spec"].block("Ts") + 1) * N - 1].set(s["T_K"])
    else:
        def ic(pp):
            return adsorption_ic(pp, N, ic_mode=num["initial_condition"], spec=z["spec"])
    z["spec"] = dataclasses.replace(z["spec"], gas_bc=FEED_INLETS[d["model"]["feed_inlet"]])
    return zone_build(z, p, ic, L, max(L / abs(vs), L / abs(u_in)))


def build_baffle_desorption(d: dict, z: dict, wall_in=None, gas_in: dict = None) -> ZoneBuild:
    """
    Builds the desorption heated by a gas through the baffled plates.

    Args:
        d (dict): The input.
        z (dict): Working dict of `build_zone`.
        wall_in (Array): Plate wall profile of the previous pass; None for a cold start.
        gas_in (dict): With `gas.top` `moves_with_solid` or `feed`, the gas entering at the
            top with the solid, `{flow_mol_s, y_<sp>, T_C}`. Default: `gas.top_isolated`.

    Returns:
        ZoneBuild: The zone.

    Raises:
        CaseError: `gas_in` is given with `gas.top: wall`.
    """
    zd, mat, N, vs, P = z["zd"], z["mat"], z["N"], z["vs"], z["P"]
    s, f = z["solid_in"], zd["fluid"]
    Qg = float(f["flow_m3_h"])
    hx = baffle_plate_params(z["eq"], Qg, float(f["y_CO2"]))
    h = zd["h_wall_solid"]
    if h == "kim2016":
        hx = dataclasses.replace(hx, h_wp_mode="kim2016")
    else:
        hx = dataclasses.replace(hx, h_wp=float(h))
    if "a_h" in zd:
        hx = dataclasses.replace(hx, a_h=float(zd["a_h"]))
    hx = dataclasses.replace(hx, tf_mode="baffle")
    inp = DesorptionInputs(Ts_in=s["T_K"], Tg_in=s["T_K"], q_in=solid_q(d, s),
                           Cg_in=initial_gas(d, "desorption", s, P),
                           y_co2_fluid=float(f["y_CO2"]), y_ref=plate_gas_y(d, f),
                           Tf_in=K + float(f["T_in_C"]), vs_des=vs, Qg=Qg, pressure_Pa=P)
    if zd["gas"]["top"] != "wall":
        g = gas_in or zd["gas"]["top_isolated"]
        Tg_top = K + float(g["T_C"])
        F = (float(g["flow_mol_s"]) / z["A"] if "flow_mol_s" in g
             else -z["particle"].ead * vs * P / (R * Tg_top))
        inp = dataclasses.replace(inp, F_top_mol_m2_s=F, y_top=gas_y(d, g), Tg_top=Tg_top)
    elif gas_in is not None:
        raise CaseError("desorption: gas_in is the gas entering the top, used only with "
                        "gas.top: moves_with_solid or feed")
    p = build_desorption_params(inp, N=N, tables=z["tables"], particle=z["particle"], hx=hx,
                                side_wall=z["eq"].get("side_wall"), **equilibrium(mat),
                                **mesh_args(z))
    p = with_model(d, p, mat)

    def ic(pp):
        return desorption_ic(pp, N, Tw_prev=wall_in, spec=z["spec"])
    return zone_build(z, p, ic, hx.Lz, hx.Lz / abs(vs))


def initial_gas(d: dict, zone: str, s: dict, P: float) -> jnp.ndarray:
    """
    Gas in the bed at t = 0 of a zone without a gas inlet.

    Args:
        d (dict): The input.
        zone (str): Zone.
        s (dict): Solid entering the zone.
        P (float): Pressure [Pa].

    Returns:
        jnp.ndarray: Concentrations [mol/m³], shape (n_explicit,): `numerics.initial_gas_y_<sp>.<zone>`
            at the solid inlet T, or `Cg_<sp>` of `s` when `carried`.
    """
    out = []
    for x in case_species(d).explicit:
        y0 = d["numerics"][f"initial_gas_y_{x}"][zone]
        out.append(s[f"Cg_{x}"] if y0 == "carried" else float(y0) * P / (R * s["T_K"]))
    return jnp.array(out)


def plate_gas_y(d: dict, f: dict) -> jnp.ndarray:
    """
    Mole fractions of the explicit species in the heating gas of the plates (CO2/N2, `fluid.y_CO2`).

    Args:
        d (dict): The input.
        f (dict): The `<zone>.fluid` block.

    Returns:
        jnp.ndarray: Shape (n_explicit,); the reference composition of the regularized Sips.
    """
    fluid = {"CO2": float(f["y_CO2"])}
    return jnp.array([fluid.get(x, 0.0) for x in case_species(d).explicit])


def build_thermal_cooling(d: dict, z: dict, wall_in=None) -> ZoneBuild:
    """
    Builds the cooling without gas through the oil coil plates (state [Ts, T_hx, Tf]).

    Args:
        d (dict): The input.
        z (dict): Working dict of `build_zone`.
        wall_in (Array): Wall profile of the previous pass; None for a cold start.

    Returns:
        ZoneBuild: The zone.
    """
    zd, N, L, vs = z["zd"], z["N"], z["L"], z["vs"]
    f = zd["fluid"]
    liquid = liquid_table(d["fluids"][f["name"]], f["name"])
    inp = CoolingInputs(Ts_in=z["solid_in"]["T_K"], Tf_in=K + float(f["T_in_C"]), vs_res=vs)
    H_SW = float(zd["h_wall_solid_W_m2K"]) if "h_wall_solid_W_m2K" in zd else None
    p = build_cooling_params(inp, N=N, L=L, particle=z["particle"],
                             hx=coil_plate_oil_params(z["eq"], z["particle"], vs,
                                                      float(f["flow_m3_h"]), liquid),
                             side_wall=z["eq"].get("side_wall"), **mesh_args(z),
                             H_SW_override=H_SW)
    z["spec"] = dataclasses.replace(zm.COOLING_THERMAL, scheme=z["spec"].scheme,
                                    limiter=z["spec"].limiter, species=z["spec"].species)

    def ic(pp):
        return thermal_ic(pp, N, Tt_prev=wall_in)
    return zone_build(z, p, ic, L, L / abs(vs))


def build_tube_zone(d: dict, z: dict, water_T_C: float = None, gas_in: dict = None) -> ZoneBuild:
    """
    Builds a zone with gas and tubes carrying a liquid (Mondino et al., 2022).

    Args:
        d (dict): The input.
        z (dict): Working dict of `build_zone`.
        water_T_C (float): Inlet temperature of the liquid [°C].
        gas_in (dict): Gas entering the zone (see `build_zone`).

    Returns:
        ZoneBuild: The zone.

    Raises:
        CaseError: `gas_in` does not fit the gas ends of the zone.
    """
    zone, mat, model, num = z["zone"], z["mat"], d["model"], d["numerics"]
    zd, N, L, A, P, vs, particle = z["zd"], z["N"], z["L"], z["A"], z["P"], z["vs"], z["particle"]
    Ts_in = z["solid_in"]["T_K"]
    tables, spec = z["tables"], z["spec"]
    explicit = spec.species.explicit
    fluid = zd["fluid"]
    Tf_in = K + float(water_T_C if water_T_C is not None else isolated_water_T_C(d, zone))
    liquid = liquid_table(d["fluids"][fluid["name"]], fluid["name"])
    hx, _ = tube_exchanger_from_input(d["equipment"], zone, fluid, liquid, Tf_in, model,
                                      particle, vs)
    kw = dict(Ts_in=Ts_in, Tg_in=Ts_in, q_in=solid_q(d, z["solid_in"]), y_co2_fluid=0.0,
              y_ref=jnp.zeros(len(explicit)), Tf_in=Tf_in, vs_des=vs, Qg=0.0, pressure_Pa=P)
    if zone == "preheating":
        kw["Cg_in"] = initial_gas(d, "preheating", z["solid_in"], P)
    elif zone == "desorption":
        if zd["gas"]["top"] == "wall":
            if gas_in is not None:
                raise CaseError("desorption: gas_in is the gas entering the top, "
                                    "used only with gas.top: moves_with_solid")
        else:
            g = gas_in or zd["gas"]["top_isolated"]
            ys = {f"y_{x}" for x in explicit}
            if set(g) not in (ys | {"T_C"}, ys | {"flow_mol_s", "T_C"}):
                raise CaseError(f"desorption: gas_in {sorted(g)}: give {sorted(ys)}, T_C "
                                    "and, from the zone above, flow_mol_s")
            Tg_top = K + float(g["T_C"])
            F = (float(g["flow_mol_s"]) / A if "flow_mol_s" in g
                 else -particle.ead * vs * P / (R * Tg_top))
            kw.update(F_top_mol_m2_s=F, y_top=gas_y(d, g), Tg_top=Tg_top)
    elif zone in ("precooling", "cooling"):
        g = gas_in or (zd["gas"]["inlet_guess"] if zone == "precooling" else isolated_purge(d))
        n, Tg = float(g["flow_mol_s"]), K + float(g["T_C"])
        y = [float(g[f"y_{x}"]) for x in explicit]
        kw.update(Tg_in=Tg, Cg_in=jnp.array([v * P / (R * Tg) for v in y]),
                  F_purge_mol_m2_s=n / (particle.ead * A), y_purge=jnp.array(y))
        if zone == "precooling" and gas_in is not None and model["ldf"] == "lumped":
            spec = dataclasses.replace(spec, u_film=n / (A * P / (R * Tg)))
    p = build_desorption_params(DesorptionInputs(**kw), N=N, tables=tables,
                                particle=particle, hx=hx, **equilibrium(mat), **mesh_args(z))
    p = uniform_dz(p, N)
    p = with_model(d, p, mat)
    if zone == "desorption":
        Ct0 = P / (R * Ts_in)
        y0 = [num[f"initial_gas_y_{x}"]["desorption"] for x in explicit]
        Cg0 = [z["solid_in"][f"Cg_{x}"] if v == "carried" else float(v) * Ct0
               for x, v in zip(explicit, y0)]

        def ic(pp):
            pp = dataclasses.replace(pp, inputs=dataclasses.replace(
                pp.inputs, Cg_in=jnp.array(Cg0)))
            return desorption_ic(pp, N, spec=spec)
    elif zone == "precooling":
        def ic(pp):
            return precooling_ic(pp, N, spec=spec)
    else:
        def ic(pp):
            return purge_ic(pp, N, spec=spec)

    z["spec"] = spec
    return zone_build(z, p, ic, L, L / abs(vs))


VIRIAL_TABLES = {}
CACHE_ENV = "PYMBTSA_CACHE"


def virial_cache_file(mat, key) -> str:
    """
    Cache file of a Virial table.

    Args:
        mat (Material): Adsorbent with a Virial isotherm.
        key (tuple): Key of the table in `VIRIAL_TABLES`.

    Returns:
        str | None: Path under $PYMBTSA_CACHE, or None when it is unset.
    """
    folder = os.environ.get(CACHE_ENV)
    if not folder:
        return None
    import hashlib

    from pyMBTSA.correlations import adsorption, virial_table as vt
    h = hashlib.sha1()
    for f in dataclasses.fields(mat.virial):
        h.update(np.asarray(getattr(mat.virial, f.name), dtype=np.float64).tobytes())
    h.update(repr(key[1:]).encode())
    for module in (vt, adsorption):
        with open(module.__file__, "rb") as fh:
            h.update(fh.read())
    return os.path.join(folder, f"virial_{h.hexdigest()[:16]}.npz")


def load_virial_table(path) -> dict:
    """Virial table saved by `virial_table` in a `.npz` file."""
    with np.load(path) as f:
        tab = {k: jax.numpy.asarray(f[k]) for k in f.files if k not in ("P_Pa", "n_filled")}
        tab["P_Pa"], tab["n_filled"] = float(f["P_Pa"]), int(f["n_filled"])
    return tab


def virial_table(d: dict, mat, P: float):
    """
    Tabulated Virial at pressure P, kept for the session and, when set, in $PYMBTSA_CACHE.

    Args:
        d (dict): The input.
        mat (Material): Adsorbent with a Virial isotherm.
        P (float): Pressure [Pa].

    Returns:
        dict: The table.
    """
    t = d["numerics"]["virial_table"]
    key = (id(mat.virial), P, float(t["T_min_C"]), float(t["T_max_C"]), int(t["n_T"]))
    if key not in VIRIAL_TABLES:
        path = virial_cache_file(mat, key)
        if path and os.path.isfile(path):
            VIRIAL_TABLES[key] = load_virial_table(path)
            log.info(f"  Virial table at {P / 1e3:.1f} kPa: {path}")
            return VIRIAL_TABLES[key]
        t0 = time.time()
        VIRIAL_TABLES[key] = build_virial_table(mat.virial, P, T_min_C=key[2],
                                                     T_max_C=key[3], n_T=key[4])
        log.info(f"  Virial table at {P / 1e3:.1f} kPa, {key[2]:g}–{key[3]:g} °C, "
                 f"{key[4]} points: {time.time() - t0:.0f} s")
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path[:-4] + f".{os.getpid()}.tmp.npz"
            np.savez(tmp, **{k: np.asarray(v) for k, v in VIRIAL_TABLES[key].items()})
            os.replace(tmp, path)
    return VIRIAL_TABLES[key]


def with_table(d: dict, b: ZoneBuild, mat) -> ZoneBuild:
    """Zone with its tabulated Virial; unchanged with a Sips isotherm or without gas."""
    if mat.virial is None or b.spec.gas == "none":
        return b
    return dataclasses.replace(b, params=dataclasses.replace(
        b.params, virial_tab=virial_table(d, mat, b.P)))


class VirialDomainError(RuntimeError):
    """
    Error raised when the final state has nodes where the tabulated Virial has no root or leaves its grid.

    Attributes:
        build (ZoneBuild): The zone.
        solution (diffrax.Solution): Its solution, for inspection.
    """

    def __init__(self, msg, build, solution):
        super().__init__(msg)
        self.build, self.solution = build, solution


def check_virial_domain(b: ZoneBuild, sol):
    """
    Checks the final state against the domain of the tabulated Virial (`outside_virial_domain`).

    Outside the domain the table returns values filled from its neighbors, not from the model.

    Args:
        b (ZoneBuild): The zone.
        sol (diffrax.Solution): Its solution.

    Raises:
        VirialDomainError: A node of the final state is outside the domain.
    """
    blocks = np.asarray(sol.ys[-1]).reshape(-1, b.N)
    N = b.N
    Cg = blocks[b.spec.block(f"Cg_{b.spec.species.explicit[0]}")]
    Tg, Ts = blocks[b.spec.block("Tg")], blocks[b.spec.block("Ts")]
    y_co2 = np.clip(Cg * R * Tg / b.P, 0.0, 1.0)
    bad = outside_virial_domain(Ts, b.P, y_co2, b.params.virial_tab)
    if not bad.any():
        return
    T_K = np.asarray(b.params.virial_tab["T_K"])
    k = np.where(bad)[0]
    z = np.linspace(0.0, b.L, N)
    raise VirialDomainError(
        f"{b.zone}: {k.size}/{N} nodes of the steady state are outside the Virial domain "
        f"at {b.P / 1e3:.1f} kPa (z {z[k].min():.3f}–{z[k].max():.3f} m, "
        f"T_s {Ts[k].min() - 273.15:.1f}–{Ts[k].max() - 273.15:.1f} °C, "
        f"y_CO2 {y_co2[k].min():.4f}–{y_co2[k].max():.4f}; table "
        f"{T_K[0] - 273.15:g}–{T_K[-1] - 273.15:g} °C). There the isotherm has no root on "
        f"the physical branch or the table clips to its edge, so q* is not the model's.",
        b, sol)


def check_modifiers(b: ZoneBuild, sol):
    """
    Checks the loading fractions f = q_by/q_sat of the isotherm modifiers over the saved states.

    Args:
        b (ZoneBuild): The zone.
        sol (diffrax.Solution): Its solution.

    Raises:
        ValueError: f ≥ 1, where the modifier is floored at 0. f above the `f_max` of the
            fit only logs a warning.
    """
    iso = getattr(b.params, "isotherms", None)
    if getattr(b.params, "isotherm_mode", None) != "sips" or not iso.modifiers:
        return
    sp = b.spec.species
    ys = np.asarray(sol.ys)
    ys = ys[np.all(np.isfinite(ys), axis=1)].reshape(-1, ys.shape[1] // b.N, b.N)
    q = np.stack([ys[:, b.spec.block(f"q_{x}")] for x in sp.adsorbing])
    for j, ((i, par, by), f) in enumerate(zip(iso.modifiers,
                                              modifier_fractions(iso, q))):
        f_top = float(np.max(f))
        what = (f"{b.zone}: modifier of {par} of {sp.adsorbing[i]} by {sp.adsorbing[by]}, "
                f"f = q/q_sat up to {f_top:.3f}")
        if f_top >= 1.0:
            raise ValueError(f"{what} ≥ 1: the loading passes q_sat and the modifier is "
                             "floored at 0")
        if f_top > iso.mod_f_max[j]:
            log.warning(f"{what}, above f_max = {iso.mod_f_max[j]:g} of the fit")


def outside(name, lo_hi, values, what):
    """
    Message when `values` leave the range `lo_hi`.

    Args:
        name (str): Name of the range, for the message.
        lo_hi (tuple): `(low, high)`, or None for no range.
        values (Array): Values to check.
        what (str): Name of the values, for the message.

    Returns:
        str | None: The message, or None when the values are inside.
    """
    if lo_hi is None:
        return None
    lo, hi = lo_hi
    v = np.asarray(values)
    if v.min() < lo or v.max() > hi:
        return f"{what} {v.min():.1f}–{v.max():.1f} leaves the range {lo:g}–{hi:g} of {name}"
    return None


def check_ranges(d: dict, b: ZoneBuild, sol, mat):
    """
    Logs a warning when the final state leaves the fit ranges of the material or of the fluid table.

    Args:
        d (dict): The input.
        b (ZoneBuild): The zone.
        sol (diffrax.Solution): Its solution.
        mat (Material): Adsorbent.
    """
    blocks = np.asarray(sol.ys[-1]).reshape(-1, b.N)
    fit = d["case"]["isotherm"]
    if b.spec.gas == "none":
        msgs, Tf = [], blocks[2]
    else:
        Ts_C = blocks[b.spec.block("Ts")] - K
        Tf = blocks[b.spec.block("Tf")] if b.spec.exchanger else None
        msgs = [outside(f"the isotherm {fit} (°C)", mat.isotherm_range_C, Ts_C, "T_s"),
                outside(f"the isotherm {fit} (kPa)", mat.isotherm_range_kPa, [b.P / 1e3], "P"),
                outside("the kinetics (°C)", mat.kinetics_range_C, Ts_C, "T_s")]
    if Tf is not None:
        f = d[b.zone]["fluid"]
        rng = d["fluids"][f["name"]].get("valid_range_C")
        msgs.append(outside(f"fluids.{f['name']} (°C)", rng, Tf - K, "T_f"))
    for m in msgs:
        if m:
            log.warning(f"  {b.zone}: {m}")


def _load() -> float:
    """1-min load average for the timing record (nan where unavailable, such as Windows)."""
    return os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")


def run_zone(d: dict, zone: str, mat=None, **inputs):
    """
    Builds and integrates one zone.

    With `numerics.steady_rtol`/`steady_atol` the integration stops at the steady state;
    otherwise it runs to t_final and saves `numerics.n_save` times.

    Args:
        d (dict): The input.
        zone (str): Zone.
        mat (Material): Adsorbent. Default: `material_of(d)`.
        **inputs: Keywords of `build_zone` (`solid_in`, `water_T_C`, `gas_in`, `wall_in`).

    Returns:
        tuple: `(ZoneBuild, diffrax.Solution)`.

    Raises:
        RuntimeError: The solver stops before t_final without reaching the steady state.
        VirialDomainError: The final state leaves the domain of the tabulated Virial.
        ValueError: A loading passes q_sat of an isotherm modifier.
    """
    mat = mat or material_of(d)
    b = with_table(d, build_zone(d, zone, mat, **inputs), mat)
    num, zn = d["numerics"], zone_numerics(d, zone)
    log.info(f"  {zone}: N = {b.N}, L = {b.L} m, v_s = {b.vs * 1e3:.2f} mm/s, gas {b.spec.gas}, "
             f"t_res = {b.t_res:.1f} s, t_final ≤ {b.t_final:.0f} s, {zn['solver']}")
    hx = b.params.hx if exchanger_type(d, zone) == "tubes" else None
    if hx is not None:
        h_f = "Eq. 6" if hx.hft_mode == "correlation" else f"{hx.H_WF:g} W/m²K"
        log.info(f"  {zone}: tubes, h_gt = {hx.h_ext_fixed:.1f} W/m²K, h_f {h_f}, "
                 f"u_f,z = {hx.uf_oil_z * 1e3:.2f} mm/s, T_f,in = {b.params.inputs.Tf_in - K:.1f} °C")
    steady = steady_stop(d)
    y0 = b.ic(b.params)

    def timed():
        """(solution, wall s, CPU s of this process), timed up to block_until_ready (on a GPU the call returns when the work is queued)."""
        t, c = time.perf_counter(), time.process_time()
        s = zm.solve(b.spec, b.params, y0, b.t_final, solver=zn["solver"],
                     rtol=float(zn["rtol"]), atol=float(zn["atol"]),
                     scale_atol=zn["atol_per_block"], stop_at_steady_state=steady,
                     ss_rtol=float(num["steady_rtol"]) if steady else None,
                     ss_atol=float(num["steady_atol"]) if steady else None,
                     dt0=float(zn["dt0"]), max_steps=int(zn["max_steps"]),
                     n_save=2 if steady else int(num["n_save"]))
        jax.block_until_ready((s.ts, s.ys))
        return s, time.perf_counter() - t, time.process_time() - c

    t0 = time.time()
    load0 = _load()
    sol, first_s, _ = timed()
    reps = int(num.get("timing_reps", 0))
    if reps:
        wall, cpu = zip(*[timed()[1:] for _ in range(reps)])
        b = dataclasses.replace(b, timing=solve_timing(d, zone, sol, y0.shape[0], b.t_final,
                                                       first_s, list(wall), list(cpu),
                                                       (load0, _load())))
        log.info(f"  {zone}: solve {b.timing['solve_median_s']:.2f} s (median of {reps}), "
                 f"compile {b.timing['compile_s']:.1f} s")
    log.info(f"  {zone}: t = {float(sol.ts[-1]):.0f} s ({float(sol.ts[-1]) / b.t_res:.1f}·t_res), "
             f"{int(sol.stats['num_steps'])} steps, {time.time() - t0:.0f} s, {sol.result}")
    check_finished(zone, sol, steady)
    check_ranges(d, b, sol, mat)
    if getattr(b.params, "isotherm_mode", None) == "virial_tab":
        check_virial_domain(b, sol)
    check_modifiers(b, sol)
    return b, sol


def result_name(result) -> str:
    """Name of a diffrax result, such as "successful", "event_occurred" or "max_steps_reached"."""
    for name in diffrax.RESULTS._name_to_item:
        if bool(result == getattr(diffrax.RESULTS, name)):
            return name
    return str(result)


def solve_timing(d: dict, zone: str, sol, n_states: int, t_final: float, first_s: float,
                 reps_s: list, cpu_s: list = None, load: tuple = None) -> dict:
    """
    Cost record of one zone solve.

    The compilation time is first − median. With the process pinned to one core
    (cpu_affinity) and one XLA thread, cpu_over_wall is 1 when the core was not shared and
    below 1 when it was; unpinned it is about 2 (a runtime thread spins).

    Args:
        d (dict): The input.
        zone (str): Zone.
        sol (diffrax.Solution): Solution of the first solve.
        n_states (int): Size of the state.
        t_final (float): End time [s].
        first_s (float): Wall time of the first solve, with the jit compilation [s].
        reps_s (list): Wall times of the solves timed after it [s].
        cpu_s (list): CPU times of the process in the same solves [s].
        load (tuple): 1-min load average before and after.

    Returns:
        dict: Device, settings, times, steps and result of the solve.
    """
    num, zn = d["numerics"], zone_numerics(d, zone)
    dev = next(iter(sol.ys.devices()))
    stats = {k: int(np.asarray(v)) for k, v in sol.stats.items()
             if k in ("num_steps", "num_accepted_steps", "num_rejected_steps")}
    ts = np.asarray(sol.ts)
    finite = ts[np.isfinite(ts)]
    median = float(np.median(reps_s))
    return dict(
        device=dev.platform, device_kind=str(dev.device_kind), device_id=int(dev.id),
        cpu_threads=len(os.sched_getaffinity(0)), cpu_affinity=sorted(os.sched_getaffinity(0)),
        x64=bool(jax.config.jax_enable_x64),
        n_states=int(n_states), solver=zn["solver"], rtol=float(zn["rtol"]),
        atol=float(zn["atol"]), scheme=zn["scheme"], mesh=zn["mesh"], beta=zn["beta"],
        mesh_side=zn["mesh_side"],
        first_solve_s=first_s, solve_s=list(reps_s), solve_median_s=median,
        solve_min_s=min(reps_s), solve_max_s=max(reps_s),
        solve_std_s=float(np.std(reps_s, ddof=1)) if len(reps_s) > 1 else None,
        compile_s=first_s - median,
        cpu_solve_s=list(cpu_s) if cpu_s else None,
        cpu_solve_median_s=float(np.median(cpu_s)) if cpu_s else None,
        cpu_over_wall=float(np.median(cpu_s)) / median if cpu_s and median > 0 else None,
        load_avg_1min=list(load) if load else None, n_cpus=os.cpu_count(),
        xla_flags=os.environ.get("XLA_FLAGS", ""),
        steps=stats.get("num_steps"), accepted_steps=stats.get("num_accepted_steps"),
        rejected_steps=stats.get("num_rejected_steps"),
        ms_per_step=1e3 * median / stats["num_steps"] if stats.get("num_steps") else None,
        t_final_s=float(t_final), t_reached_s=float(finite[-1]) if finite.size else 0.0,
        stop_at_steady_state=steady_stop(d), result=result_name(sol.result))


def check_finished(zone, sol, steady):
    """
    Checks that the solver finished.

    Args:
        zone (str): Zone, for the message.
        sol (diffrax.Solution): Solution.
        steady (bool): The integration stops at the steady state (an event is a success).

    Raises:
        RuntimeError: The solver stopped before t_final without reaching the steady state.
    """
    ok = [diffrax.RESULTS.successful] + ([diffrax.RESULTS.event_occurred] if steady else [])
    if not any(bool(sol.result == r) for r in ok):
        ys_ok = np.all(np.isfinite(np.asarray(sol.ys)), axis=1)
        t_ok = float(np.asarray(sol.ts)[ys_ok][-1]) if ys_ok.any() else 0.0
        raise RuntimeError(f"{zone}: the solver stopped ({sol.result}); last finite state "
                           f"at t = {t_ok:.1f} s")
