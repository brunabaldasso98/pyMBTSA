"""
Parameter pytrees of the zones.
"""
from dataclasses import dataclass
from typing import Optional, Union

import jax
import jax.numpy as jnp


@dataclass
class GasTables:
    """Lennard-Jones parameters of the gas species, in the order of Species.gas. Traced
    arrays, not constants: XLA folds constants into the diffusivity differently and the
    binary would change its last bit."""
    eps_k: jnp.ndarray
    sigma: jnp.ndarray

GasTables = jax.tree_util.register_dataclass(
    GasTables,
    data_fields=["eps_k", "sigma"],
    meta_fields=[],
)


def gas_tables(species) -> "GasTables":
    """
    GasTables of the gas species of a case.

    Args:
        species (models.species.Species): The species of the case.

    Returns:
        GasTables: ε/k and σ in the order of `species.gas`.
    """
    return GasTables(eps_k=jnp.array([g.eps_k for g in species.data]),
                     sigma=jnp.array([g.sigma for g in species.data]))


@dataclass
class ParticleParams:
    """Sorbent particle, bed void fraction and structured packing of a zone."""
    dp:         float
    ead:        float
    rhos:       float
    cps:        float
    tortuosity: float
    sphericity: float
    eps_p:      Optional[float]
    ks:         Optional[float]
    xi_pack:    float = 0.0

    rho_pack:    float = 0.0
    cp_pack:     float = 0.0
    lambda_pack: float = 0.0
    pack_advected_fraction: float = 1.0

ParticleParams = jax.tree_util.register_dataclass(
    ParticleParams,
    data_fields=["dp", "ead", "rhos", "cps", "tortuosity", "sphericity",
                 "eps_p", "ks", "xi_pack", "rho_pack", "cp_pack", "lambda_pack",
                 "pack_advected_fraction"],
    meta_fields=[],
)


@dataclass
class GeometryParams:
    """Axial mesh of a zone and the gas-solid and side-wall areas."""
    dz:  float
    Asg: float
    Awg: float
    Dw:  float
    ew:  float
    kw:  float
    z:    jnp.ndarray
    dz_w: jnp.ndarray
    aspect_ratio: float

GeometryParams = jax.tree_util.register_dataclass(
    GeometryParams,
    data_fields=["dz", "Asg", "Awg", "Dw", "ew", "kw", "z", "dz_w", "aspect_ratio"],
    meta_fields=[],
)


@dataclass
class OperatingInputs:
    """Operating inputs of the adsorption zone."""
    Tg_in:        float
    Ts_in:        float
    T_lat:             float
    pressure_Pa:       float
    y_in:              jnp.ndarray
    q_in:              jnp.ndarray
    vs_ads:            float
    u_feed: float
    Qg:                float

OperatingInputs = jax.tree_util.register_dataclass(
    OperatingInputs,
    data_fields=[
        "Tg_in", "Ts_in", "T_lat", "pressure_Pa",
        "y_in", "q_in", "vs_ads", "u_feed", "Qg",
    ],
    meta_fields=[],
)


@dataclass
class IsothermParams:
    """
    Sips family of the adsorbing species of the case (correlations.adsorption). Values
    are arrays in the order of `adsorbing` (traced); the structure is static:

        gas_index  index in y_gas of each adsorbing species
        competes   per species, the adsorbing indices in its denominator 1 + Σ u_j^n_j,
                   in this order ((i,) for the pure Sips)
        modifiers  ((species, parameter, by), ...): the parameter of the species is
                   multiplied by (1 − q_by/mod_q_sat)^mod_exp, q_by the loading of the
                   solid (state); mod_q_sat, mod_exp and mod_f_max in this order
    """
    b0:  jnp.ndarray
    qm0: jnp.ndarray
    X0:  jnp.ndarray
    Q:   jnp.ndarray
    n0:  jnp.ndarray
    k:   jnp.ndarray
    T0:  Union[float, jnp.ndarray]
    adsorbing: tuple
    gas_index: tuple
    competes:  tuple
    mod_q_sat: Optional[jnp.ndarray] = None
    mod_exp:   Optional[jnp.ndarray] = None
    modifiers: tuple = ()
    mod_f_max: tuple = ()

IsothermParams = jax.tree_util.register_dataclass(
    IsothermParams,
    data_fields=["b0", "qm0", "X0", "Q", "n0", "k", "T0", "mod_q_sat", "mod_exp"],
    meta_fields=["adsorbing", "gas_index", "competes", "modifiers", "mod_f_max"],
)


@dataclass
class VirialParams:
    """Virial isotherm coefficients, one value per adsorbing species."""
    KH_inf: jnp.ndarray
    delh:   jnp.ndarray
    A0:     jnp.ndarray
    A1:     jnp.ndarray
    B0:     jnp.ndarray
    B1:     jnp.ndarray
    C0:     jnp.ndarray
    C1:     jnp.ndarray

VirialParams = jax.tree_util.register_dataclass(
    VirialParams,
    data_fields=["KH_inf", "delh", "A0", "A1", "B0", "B1", "C0", "C1"],
    meta_fields=[],
)


@dataclass
class KineticParams:
    """Arrhenius micropore LDF parameters, and the macropore radius of the lumped LDF."""
    Dc0_rc2: jnp.ndarray
    Ea:      jnp.ndarray
    r_pore:  Optional[float] = None

KineticParams = jax.tree_util.register_dataclass(
    KineticParams,
    data_fields=["Dc0_rc2", "Ea", "r_pore"],
    meta_fields=[],
)


@dataclass
class EmpiricalKineticParams:
    """Empirical LDF coefficient k = K0 + dK_dT·T [1/s], T in K, per adsorbing species."""
    K0:    jnp.ndarray
    dK_dT: jnp.ndarray

EmpiricalKineticParams = jax.tree_util.register_dataclass(
    EmpiricalKineticParams,
    data_fields=["K0", "dK_dT"],
    meta_fields=[],
)


@dataclass
class EnthalpyParams:
    """Coverage-dependent heat of adsorption, per adsorbing species
    (correlations.adsorption.heat_of_adsorption)."""
    delh: jnp.ndarray
    a1:   jnp.ndarray
    b1:   jnp.ndarray

EnthalpyParams = jax.tree_util.register_dataclass(
    EnthalpyParams,
    data_fields=["delh", "a1", "b1"],
    meta_fields=[],
)


@dataclass
class DesorptionInputs:
    """Operating inputs of the zones with an exchanger (preheating, desorption,
    precooling, cooling with purge)."""
    Ts_in:   float
    Tg_in:   float
    q_in:    jnp.ndarray
    y_co2_fluid:  float
    Tf_in:   float
    vs_des:       float
    Qg:           float
    pressure_Pa:  float
    y_ref:   Optional[jnp.ndarray] = None
    Cg_in:   Optional[jnp.ndarray] = None
    pressure_profile: object = None

    F_purge_mol_m2_s: float = 0.0

    y_purge: Optional[jnp.ndarray] = None

    F_top_mol_m2_s: float = 0.0
    y_top: Optional[jnp.ndarray] = None
    Tg_top: Optional[float] = None

DesorptionInputs = jax.tree_util.register_dataclass(
    DesorptionInputs,
    data_fields=[
        "Ts_in", "Tg_in", "q_in", "y_co2_fluid",
        "Tf_in", "vs_des", "Qg", "pressure_Pa", "y_ref", "Cg_in",
        "pressure_profile", "F_purge_mol_m2_s", "y_purge", "F_top_mol_m2_s",
        "y_top", "Tg_top",
    ],
    meta_fields=[],
)


@dataclass
class HeatExchangerParams:
    """Exchanger (plates, coil or tubes) of a zone with gas: wall, fluid and the volume
    bases of the exchange areas (equipment.plate_exchanger, equipment.tube_exchanger)."""
    rho_t:         float
    cp_t:          float
    Lz:            float
    Lx:            float
    plate_spacing:   float
    alf_t_int:     float
    alf_t_ext:     float
    alpha_bed:     float
    alpha_fluid:    float
    d_h_t:         float
    uf:            float
    G_fluid:      float
    L_straight: float
    h_wp:          float
    steel_fraction:    float
    V_zone:      float
    K_fluid_eff: Optional[float] = None
    hft_multiplier: float = 1.0
    a_h: Optional[float] = None
    D_h_baffle:  Optional[float] = None
    D_eq_baffle: Optional[float] = None

    A_fluid_baffle: Optional[float] = None
    Lx_baffle: Optional[float] = None
    T_ref_fluid_K: Optional[float] = None
    tf_mode: str = "baffle"
    h_wp_mode: str = "fixed"
    wall_mode: str = "baseline"

    wall_path: str = "gas_and_solid"
    H_WF: Optional[float] = None
    rho_f_oil: Optional[float] = None
    phi_oil:   Optional[float] = None
    uf_oil_z:  float = 0.0
    h_ext_mode: str   = "correlation"
    h_ext_fixed: Optional[float] = None
    hft_mode: str = "fixed"
    liquid: Optional[dict] = None


HeatExchangerParams = jax.tree_util.register_dataclass(
    HeatExchangerParams,
    data_fields=[
        "rho_t", "cp_t", "Lz", "Lx", "plate_spacing",
        "alf_t_int", "alf_t_ext", "alpha_bed", "alpha_fluid",
        "d_h_t", "uf", "G_fluid", "L_straight", "h_wp", "steel_fraction",
        "V_zone", "K_fluid_eff", "hft_multiplier", "a_h",
        "D_h_baffle", "D_eq_baffle", "A_fluid_baffle", "Lx_baffle", "T_ref_fluid_K",
        "H_WF", "rho_f_oil", "phi_oil", "uf_oil_z", "h_ext_fixed", "liquid",
    ],
    meta_fields=["tf_mode", "h_wp_mode", "wall_mode", "wall_path",
                 "h_ext_mode", "hft_mode"],
)


@dataclass
class AdsorptionParams:
    """Parameters of the adsorption zone and its closure choices (static fields)."""
    inputs:    OperatingInputs
    particle:  ParticleParams
    geometry:  GeometryParams
    isotherms: IsothermParams
    enthalpy:  EnthalpyParams
    tables:    GasTables
    isotherm_mode: str = "sips"
    virial:    Optional[VirialParams] = None
    virial_tab: Optional[dict] = None
    U_mode: str = "correlation"
    U_fixed: Optional[float] = None
    kldf_mode: str = "empirical"
    kinetics: Optional[Union[KineticParams, EmpiricalKineticParams]] = None
    nu_mode:     str = "gunn"
    lambda_mode: str = "taylor_aris"
    dz_mode:     str = "taylor_aris"
    re_mode: str = "relative"

    disp_mode: str = "mole_fraction"

    dax_factor: Optional[float] = None

AdsorptionParams = jax.tree_util.register_dataclass(
    AdsorptionParams,
    data_fields=["inputs", "particle", "geometry", "isotherms", "enthalpy",
                 "tables", "virial", "virial_tab", "U_fixed", "kinetics"],
    meta_fields=["isotherm_mode", "U_mode", "kldf_mode",
                 "nu_mode", "lambda_mode", "dz_mode", "disp_mode",
                 "re_mode", "dax_factor"],
)


@dataclass
class DesorptionParams:
    """Parameters of a zone with gas and an exchanger (preheating, desorption,
    precooling, cooling with purge) and its closure choices (static fields)."""
    inputs:    DesorptionInputs
    particle:  ParticleParams
    geometry:  GeometryParams
    isotherms: IsothermParams
    enthalpy:  EnthalpyParams
    hx:        HeatExchangerParams
    tables:    GasTables
    isotherm_mode: str = "sips"
    virial:    Optional[VirialParams] = None
    virial_tab: Optional[dict] = None
    kldf_mode: str = "empirical"
    kinetics: Optional[Union[KineticParams, EmpiricalKineticParams]] = None
    nu_mode:     str = "gunn"
    lambda_mode: str = "taylor_aris"
    dz_mode:     str = "taylor_aris"
    disp_mode:   str = "mole_fraction"
    re_mode:     str = "relative"

DesorptionParams = jax.tree_util.register_dataclass(
    DesorptionParams,
    data_fields=["inputs", "particle", "geometry", "isotherms", "enthalpy",
                 "hx", "tables", "virial", "virial_tab", "kinetics"],
    meta_fields=["isotherm_mode", "kldf_mode",
                 "nu_mode", "lambda_mode", "dz_mode", "disp_mode", "re_mode"],
)


@dataclass
class CoolingInputs:
    """Operating inputs of the thermal-only cooling."""
    Ts_in:  float
    Tf_in:  float
    vs_res:      float

CoolingInputs = jax.tree_util.register_dataclass(
    CoolingInputs,
    data_fields=["Ts_in", "Tf_in", "vs_res"],
    meta_fields=[],
)


@dataclass
class CoolingHXParams:
    """Oil-coil plate exchanger of the thermal-only cooling
    (equipment.plate_exchanger.coil_plate_oil_params)."""
    rho_t:         float
    cp_t:          float
    alf_t_int:     float
    alf_t_ext:     float
    uf_oil:        float
    H_SW:          float
    alpha_sw_solid: float
    phi_oil:       float
    uf_oil_z:      float
    steel_fraction:    float
    d_coil_tube:   float
    Lx_coil:       float
    L_straight: float
    kw_steel:        float
    wall_mode:     str = "baseline"
    liquid: Optional[dict] = None

CoolingHXParams = jax.tree_util.register_dataclass(
    CoolingHXParams,
    data_fields=[
        "rho_t", "cp_t", "alf_t_int", "alf_t_ext",
        "uf_oil", "H_SW",
        "alpha_sw_solid", "phi_oil", "uf_oil_z", "steel_fraction",
        "d_coil_tube", "Lx_coil", "L_straight", "kw_steel", "liquid",
    ],
    meta_fields=["wall_mode"],
)


@dataclass
class CoolingParams:
    """Parameters of the thermal-only cooling (no gas phase, state [Ts, T_hx, Tf])."""
    inputs:   CoolingInputs
    particle: ParticleParams
    geometry: GeometryParams
    hx:       CoolingHXParams

CoolingParams = jax.tree_util.register_dataclass(
    CoolingParams,
    data_fields=["inputs", "particle", "geometry", "hx"],
    meta_fields=[],
)
