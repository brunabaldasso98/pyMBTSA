"""
Adsorbent materials, read from `materials/<name>.yaml`, and the particle they define.
"""
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import jax.numpy as jnp
import yaml

from pyMBTSA.models.params import (EmpiricalKineticParams, EnthalpyParams, IsothermParams,
                                   KineticParams, ParticleParams, VirialParams)
from pyMBTSA.models.species import DRY_CO2_N2, Species


log = logging.getLogger(__name__)

MATERIALS_DIR = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "materials"))


@dataclass
class Material:
    """
    Adsorbent in the package units and conventions, for the adsorbing species of a case.

    Attributes:
        name (str): Material name.
        path (str): Source file, or `<input file>` for a block of the input file.
        particle (dict): `particle` block of the material, as read.
        species (Species): Species of the case; the parameter arrays follow
            `species.adsorbing`.
        isotherm_fit (str | None): Name of the chosen isotherm fit.
        virial (VirialParams | None): Virial parameters, for a Virial fit.
        sips (IsothermParams | None): Sips parameters, for a Sips fit.
        enthalpy (EnthalpyParams | None): Loading-dependent heat of adsorption.
        kinetics (KineticParams | EmpiricalKineticParams | None): LDF kinetic parameters.
        isotherm_range_C (tuple | None): Temperature range of the isotherm fit [°C].
        isotherm_range_kPa (tuple | None): Pressure range of the isotherm fit [kPa].
        kinetics_range_C (tuple | None): Temperature range of the kinetic fit [°C].
        checks (dict): `checks` block of the material.
    """
    name:        str
    path:        str
    particle:    dict
    species:     Species = DRY_CO2_N2
    isotherm_fit: Optional[str] = None
    virial:      Optional[VirialParams] = None
    sips:        Optional[IsothermParams] = None
    enthalpy:    Optional[EnthalpyParams] = None
    kinetics:    Optional[object] = None
    isotherm_range_C: Optional[tuple] = None
    isotherm_range_kPa: Optional[tuple] = None
    kinetics_range_C: Optional[tuple] = None
    checks:      dict = field(default_factory=dict)


def material_path(name_or_path: str) -> str:
    """
    Path of a material file.

    Args:
        name_or_path (str): File path, or name of a material in `materials/`, with or
            without the `.yaml` extension.

    Returns:
        str: Path of the file.

    Raises:
        FileNotFoundError: The material does not exist.
    """
    if os.path.isfile(name_or_path):
        return name_or_path
    p = os.path.join(MATERIALS_DIR, name_or_path
                     if name_or_path.endswith((".yaml", ".yml")) else name_or_path + ".yaml")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"material not found: {name_or_path!r} (looked in {p}).")
    return p


def per_species(par, key, species, optional=False, default=0.0, where=""):
    """
    Array of `par[sp][key]` for each species of `species`.

    Args:
        par (dict): Parameters per species.
        key (str): Parameter key.
        species (tuple): Species, in the order of the result.
        optional (bool): Allows a missing key, replaced by `default`.
        default (float): Value of a missing optional key.
        where (str): Prefix of the error messages.

    Returns:
        jax.Array: One value per species.

    Raises:
        KeyError: A species is missing, or a required key is missing for a species.
    """
    vals = []
    for sp in species:
        if sp not in par:
            raise KeyError(f"{where}the material has no parameters for {sp}")
        if key not in par[sp]:
            if optional:
                vals.append(default)
                continue
            raise KeyError(f"{where}missing '{key}' for {sp}")
        vals.append(float(par[sp][key]))
    return jnp.array(vals)


def check_keys(block: dict, allowed, where: str):
    """
    Rejects keys of a block that the loader does not read.

    Args:
        block (dict): Block of the material.
        allowed (iterable): Allowed keys.
        where (str): Location of the block, for the error message.

    Raises:
        ValueError: The block has a key outside `allowed`.
    """
    extra = sorted(set(block) - set(allowed))
    if extra:
        raise ValueError(f"{where}: keys {extra} are not read (allowed: {sorted(allowed)})")


def unused_species(par: dict, species: tuple, where: str):
    """
    Logs the species of a block that do not adsorb in the case.

    Args:
        par (dict): Parameters per species.
        species (tuple): Adsorbing species of the case.
        where (str): Location of the block, for the message.
    """
    rest = [sp for sp in par if sp not in species]
    if rest:
        log.info(f"{where}: {rest} in the material and not adsorbing in the case: not used")


VIRIAL_KEYS = {"KH_inf_mol_kg_kPa", "KH_inf_mol_kg_bar", "minus_dH_J_mol",
               "A0_kg_mol", "A1_K_kg_mol", "B0_kg2_mol2", "B1_K_kg2_mol2", "C0_kg3_mol3",
               "C1_K_kg3_mol3"}


def virial_params(iso, species: Species) -> VirialParams:
    """
    Virial parameters of an isotherm fit, in the package units.

    `K_H,inf` is accepted in mol/(kg·kPa), converted to mol/(kg·bar), or in mol/(kg·bar).
    `C0` and `C1` are optional and default to 0.

    Args:
        iso (dict): Isotherm fit, with `parameters:` per species.
        species (Species): Species of the case; gas and adsorbing species must be CO₂ and N₂.

    Returns:
        VirialParams: Virial parameters, in the order of `species.adsorbing`.

    Raises:
        ValueError: The case is not the CO₂/N₂ binary, or a key is unknown.
        KeyError: A required parameter is missing.
    """
    if species.adsorbing != ("CO2", "N2") or species.gas != ("CO2", "N2"):
        raise ValueError("the Virial isotherm is the CO2/N2 binary: the case must have gas "
                         "[CO2, N2] and adsorbing [CO2, N2]")
    par = iso["parameters"]
    ads = species.adsorbing
    for sp in ads:
        check_keys(par.get(sp, {}), VIRIAL_KEYS, f"isotherm virial, {sp}")
    unused_species(par, ads, "isotherm virial")
    if "KH_inf_mol_kg_kPa" in par[ads[0]]:
        KH = per_species(par, "KH_inf_mol_kg_kPa", ads) * 100.0
    else:
        KH = per_species(par, "KH_inf_mol_kg_bar", ads)
    return VirialParams(
        KH_inf=KH,
        delh=per_species(par, "minus_dH_J_mol", ads),
        A0=per_species(par, "A0_kg_mol", ads),
        A1=per_species(par, "A1_K_kg_mol", ads),
        B0=per_species(par, "B0_kg2_mol2", ads),
        B1=per_species(par, "B1_K_kg2_mol2", ads),
        C0=per_species(par, "C0_kg3_mol3", ads, optional=True),
        C1=per_species(par, "C1_K_kg3_mol3", ads, optional=True),
    )


SIPS_KEYS = {"b0_1_bar": "b0", "qm0_mol_kg": "qm0", "X0": "X0", "Q_J_mol": "Q", "n0": "n0",
             "k": "k"}
SPECIES_KEYS = set(SIPS_KEYS) | {"model", "T_ref_K", "competes_with", "modifiers", "source"}
MODIFIER_KEYS = {"by", "q_sat_mol_kg", "f_max", "exponents", "source"}
LEGACY_FIT_KEYS = {"source", "model", "form", "mixing", "independent_species", "T_ref_K",
                   "fit_range_C", "fit_range_kPa", "parameters"}
FIT_KEYS = {"source", "form", "T_ref_K", "fit_range_C", "fit_range_kPa", "species"}


def sips_params(iso, species: Species, fit: str = "") -> IsothermParams:
    """
    Sips parameters of an isotherm fit, for the adsorbing species of the case.

    `b0` is in 1/bar; `b`, `q_m` and `n` depend on temperature. Two forms of the fit are read:

    - `model: sips` with `parameters:` per species and `mixing: extended`: the extended
      Sips, every adsorbing species in the denominator of the others, except those of
      `independent_species`, which follow their pure Sips and still enter the
      denominator of the others.
    - `species:` per species with `model: sips` (pure) or `sips_extended` with
      `competes_with`, `T_ref_K` and `modifiers`
      `[{by, q_sat_mol_kg, f_max, exponents: {b0|qm0|X0|Q|n0|k: m}}]` (see `IsothermParams`).

    Competitors that do not adsorb in the case drop out of the sum (`y = 0`).

    Args:
        iso (dict): Isotherm fit.
        species (Species): Species of the case.
        fit (str): Name of the fit, for the error messages.

    Returns:
        IsothermParams: Sips parameters, in the order of `species.adsorbing`.

    Raises:
        ValueError: The form, a model, a mixing rule or a modifier is not supported, or a
            key is unknown.
        KeyError: A species, `T_ref_K` or a required parameter is missing.
    """
    if iso.get("form", "eqs_15_17") != "eqs_15_17":
        raise ValueError(f"Sips form {iso.get('form')!r} is not implemented")
    ads = species.adsorbing
    where = f"isotherm {fit}"
    if "species" in iso:
        check_keys(iso, FIT_KEYS, where)
        blocks = iso["species"]
        for sp in ads:
            if sp not in blocks:
                raise KeyError(f"{where}: the material has no parameters for {sp}")
            check_keys(blocks[sp], SPECIES_KEYS, f"{where}, {sp}")
        models = {sp: blocks[sp].get("model") for sp in ads}
        bad = {sp: m for sp, m in models.items() if m not in ("sips", "sips_extended")}
        if bad:
            raise ValueError(f"{where}: model {bad} (use sips or sips_extended)")
        competes = []
        for sp in ads:
            if models[sp] == "sips":
                if "competes_with" in blocks[sp]:
                    raise ValueError(f"{where}, {sp}: competes_with is for sips_extended")
                competes.append((ads.index(sp),))
                continue
            cw = blocks[sp].get("competes_with")
            if not cw or sp not in cw:
                raise ValueError(f"{where}, {sp}: sips_extended needs competes_with, "
                                 "including the species itself")
            gone = [c for c in cw if c not in ads]
            if gone:
                log.info(f"{where}, {sp}: competitors {gone} not adsorbing in the case: out "
                         "of the sum")
            competes.append(tuple(ads.index(c) for c in cw if c in ads))
        par = blocks
        T_ref = []
        for sp in ads:
            T = blocks[sp].get("T_ref_K", iso.get("T_ref_K"))
            if T is None:
                raise KeyError(f"{where}, {sp}: missing T_ref_K (per species or of the fit)")
            T_ref.append(float(T))
    else:
        check_keys(iso, LEGACY_FIT_KEYS, where)
        if iso.get("mixing") != "extended":
            raise ValueError(f"{where}: mixing {iso.get('mixing')!r}; the `parameters:` form "
                             "is the extended Sips (mixing: extended); for other rules use "
                             "`species:`")
        par = iso["parameters"]
        for sp in ads:
            check_keys(par.get(sp, {}), SIPS_KEYS, f"{where}, {sp}")
        independent = tuple(iso.get("independent_species") or ())
        everyone = tuple(range(len(ads)))
        competes = [(i,) if sp in independent else everyone for i, sp in enumerate(ads)]
        if "T_ref_K" not in iso:
            raise KeyError(f"{where}: missing T_ref_K")
        T_ref = [float(iso["T_ref_K"])] * len(ads)
    unused_species(par, ads, where)

    modifiers, q_sat, expo, f_max = [], [], [], []
    for i, sp in enumerate(ads):
        for m in (par[sp].get("modifiers") or []) if "species" in iso else []:
            check_keys(m, MODIFIER_KEYS, f"{where}, {sp}, modifier")
            missing = sorted({"by", "q_sat_mol_kg", "f_max", "exponents"} - set(m))
            if missing:
                raise KeyError(f"{where}, {sp}, modifier: missing {missing}")
            if m["by"] not in ads:
                raise ValueError(f"{where}, {sp}: modifier by {m['by']!r}, which does not "
                                 f"adsorb in the case {list(ads)}")
            for target, e in m["exponents"].items():
                if target not in SIPS_KEYS.values():
                    raise ValueError(f"{where}, {sp}: modifier of {target!r} (use one of "
                                     f"{list(SIPS_KEYS.values())})")
                modifiers.append((i, target, ads.index(m["by"])))
                q_sat.append(float(m["q_sat_mol_kg"]))
                expo.append(float(e))
                f_max.append(float(m["f_max"]))

    def values(key):
        """Array of one Sips parameter, per adsorbing species."""
        return per_species(par, key, ads, where=f"{where}: ")

    return IsothermParams(
        b0=values("b0_1_bar"), qm0=values("qm0_mol_kg"), X0=values("X0"), Q=values("Q_J_mol"),
        n0=values("n0"), k=values("k"),
        T0=T_ref[0] if len(set(T_ref)) == 1 else jnp.array(T_ref),
        adsorbing=ads, gas_index=tuple(species.gas_index(sp) for sp in ads),
        competes=tuple(competes),
        mod_q_sat=jnp.array(q_sat) if modifiers else None,
        mod_exp=jnp.array(expo) if modifiers else None,
        modifiers=tuple(modifiers), mod_f_max=tuple(f_max),
    )


def enthalpy_params(heat, species: Species) -> Optional[EnthalpyParams]:
    """
    Parameters of the loading-dependent heat of adsorption.

    ```text
    dH = -dH0 + R*(a1*q + b1*q**2)
    ```

    Args:
        heat (dict | None): `heat_of_adsorption` block of the material.
        species (Species): Species of the case.

    Returns:
        EnthalpyParams | None: Parameters in the order of `species.adsorbing`. None without
            a block or for `model: zero_coverage`, where the Virial `delh` applies.

    Raises:
        ValueError: The model is not `loading_quadratic`, or a key is unknown.
        KeyError: A required parameter is missing.
    """
    if not heat or heat.get("model") == "zero_coverage":
        return None
    if heat.get("model") != "loading_quadratic":
        raise ValueError(f"heat of adsorption {heat.get('model')!r} is not implemented")
    par, ads = heat["parameters"], species.adsorbing
    for sp in ads:
        check_keys(par.get(sp, {}), {"minus_dH0_J_mol", "a1_K_kg_mol", "b1_K_kg2_mol2"},
                   f"heat_of_adsorption, {sp}")
    unused_species(par, ads, "heat_of_adsorption")
    return EnthalpyParams(
        delh=per_species(par, "minus_dH0_J_mol", ads, where="heat_of_adsorption: "),
        a1=per_species(par, "a1_K_kg_mol", ads, where="heat_of_adsorption: "),
        b1=per_species(par, "b1_K_kg2_mol2", ads, where="heat_of_adsorption: "),
    )


def choose_fit(isotherms: dict, isotherm: str = None):
    """
    Isotherm fit chosen among those of a material.

    Args:
        isotherms (dict): `isotherms` block of the material, one fit per name.
        isotherm (str | None): Name of the fit. None takes the only fit of the material.

    Returns:
        tuple: `(name, fit)`; `(None, {})` when the material has no fit.

    Raises:
        ValueError: `isotherm` is None and the material has more than one fit.
        KeyError: The requested fit is not in the material.
    """
    if not isotherms:
        return None, {}
    if isotherm is None:
        if len(isotherms) > 1:
            raise ValueError(f"the material has {len(isotherms)} isotherm fits; "
                             f"choose one with isotherm=: {list(isotherms)}")
        isotherm = next(iter(isotherms))
    if isotherm not in isotherms:
        raise KeyError(f"isotherm fit {isotherm!r} is not in the material; "
                       f"available: {list(isotherms)}")
    return isotherm, isotherms[isotherm]


def load_material(source, kinetics_set: str = None, isotherm: str = None,
                  species: Species = DRY_CO2_N2) -> Material:
    """
    Material for the adsorbing species of a case.

    A parameter missing for an adsorbing species is an error.

    Args:
        source (dict | str): Block of an input file, path of a YAML file, or name of a
            material in `materials/`.
        kinetics_set (str | None): Set of `kinetics.alternatives` whose species replace
            those of `kinetics.parameters`. None keeps `kinetics.parameters`.
        isotherm (str | None): Fit of `isotherms`. None takes the only fit of the material.
        species (Species): Species of the case.

    Returns:
        Material: The material, in the package units.

    Raises:
        ValueError: An isotherm, mixing rule or kinetic model is not supported.
        KeyError: A requested fit or kinetics set is not in the material, or a parameter
            is missing.
        FileNotFoundError: The material file does not exist.
    """
    if isinstance(source, dict):
        d, path = source, "<input file>"
    else:
        path = material_path(source)
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)

    part = dict(d.get("particle", {}))
    kin = d.get("kinetics") or {}
    fit, iso = choose_fit(d.get("isotherms") or {}, isotherm)
    ads = species.adsorbing

    virial = sips = None
    model = iso.get("model") if "species" not in iso else "sips"
    if model == "virial":
        if iso.get("mixing", "mean") != "mean":
            raise ValueError(f"mixing rule {iso.get('mixing')!r} is not implemented "
                             "(the package uses A_ij=(A_i+A_j)/2, B_ijk=(B_i+B_j+B_k)/3)")
        virial = virial_params(iso, species)
    elif model == "sips":
        sips = sips_params(iso, species, fit)
    elif model is not None:
        raise ValueError(f"isotherm {model!r} ({fit}) is not supported by the loader")

    kinetics = None
    if kin.get("model") == "arrhenius":
        params = {sp: dict(v) for sp, v in kin["parameters"].items()}
        if kinetics_set is not None:
            alternatives = kin.get("alternatives") or {}
            if kinetics_set not in alternatives:
                raise KeyError(f"kinetics set {kinetics_set!r} is not in the material; "
                               f"available: {list(alternatives)}")
            for sp, v in alternatives[kinetics_set]["parameters"].items():
                params[sp].update(v)
        kinetics = KineticParams(
            Dc0_rc2=per_species(params, "Dc0_rc2_1_s", ads, where="kinetics: "),
            Ea=per_species(params, "Ea_J_mol", ads, where="kinetics: "),
            r_pore=None if part.get("pore_radius_m") is None else float(part["pore_radius_m"]),
        )
    elif kin.get("model") == "empirical":
        for sp in ads:
            check_keys(kin["parameters"].get(sp, {}), {"K0_1_s", "dK_dT_1_sK"}, f"kinetics, {sp}")
        unused_species(kin["parameters"], ads, "kinetics")
        kinetics = EmpiricalKineticParams(
            K0=per_species(kin["parameters"], "K0_1_s", ads, where="kinetics: "),
            dK_dT=per_species(kin["parameters"], "dK_dT_1_sK", ads, where="kinetics: "),
        )
    elif kin.get("model") is not None:
        raise ValueError(f"kinetics {kin.get('model')!r} is not supported by the loader")

    def fit_range(block, key):
        """Range of a fit as a tuple of floats, or None."""
        r = block.get(key)
        return tuple(float(x) for x in r) if r else None

    return Material(name=d.get("name", os.path.basename(path)), path=path,
                    particle=part, species=species, isotherm_fit=fit, virial=virial, sips=sips,
                    enthalpy=enthalpy_params(d.get("heat_of_adsorption"), species),
                    kinetics=kinetics,
                    isotherm_range_C=fit_range(iso, "fit_range_C"),
                    isotherm_range_kPa=fit_range(iso, "fit_range_kPa"),
                    kinetics_range_C=fit_range(kin, "fit_range_C"),
                    checks=d.get("checks", {}) or {})


def optional(p: dict, key: str):
    """
    Optional numeric key of a block.

    Args:
        p (dict): Block.
        key (str): Key.

    Returns:
        float | None: Value of the key, or None when absent or null.
    """
    return None if p.get(key) is None else float(p[key])


def particle_from_material(mat: Material, ead: float, xi_pack: float = 0.0) -> ParticleParams:
    """
    Particle parameters from the material and the bed.

    Optional keys absent from the material (`eps_particle`, `tortuosity`,
    `thermal_conductivity_W_mK`, `sphericity`) are None, and the closures that need them
    fail. A particle with `shape: sphere` has sphericity 1.

    Args:
        mat (Material): Material.
        ead (float): Bed void fraction [-].
        xi_pack (float): Packing fraction of the bed [-].

    Returns:
        ParticleParams: Particle parameters.

    Raises:
        ValueError: The particle block lacks `dp_m`, `rho_particle_kg_m3` or `cp_J_kgK`.
    """
    p = mat.particle
    missing = [k for k in ("dp_m", "rho_particle_kg_m3", "cp_J_kgK") if k not in p]
    if missing:
        raise ValueError(f"material {mat.name!r}: particle block misses {missing}")
    sphericity = p.get("sphericity", 1.0 if p.get("shape") == "sphere" else None)
    return ParticleParams(
        dp=float(p["dp_m"]),
        ead=float(ead),
        rhos=float(p["rho_particle_kg_m3"]),
        cps=float(p["cp_J_kgK"]),
        tortuosity=optional(p, "tortuosity"),
        sphericity=None if sphericity is None else float(sphericity),
        eps_p=optional(p, "eps_particle"),
        ks=optional(p, "thermal_conductivity_W_mK"),
        xi_pack=float(xi_pack),
    )
