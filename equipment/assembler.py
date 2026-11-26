"""
Parameter assembly per zone.
"""
import dataclasses

from pyMBTSA.models.params import (AdsorptionParams, CoolingHXParams, CoolingInputs, CoolingParams,
                                   DesorptionInputs, DesorptionParams, EnthalpyParams, GasTables,
                                   GeometryParams, HeatExchangerParams, IsothermParams,
                                   OperatingInputs, ParticleParams, VirialParams)
from pyMBTSA.numerics.mesh import build_mesh
from pyMBTSA.utils.geometry import (aspect_ratio, hydraulic_diameter, specific_surface_area,
                                    wall_surface_area)


ISOTHERM_MODES = ("sips", "virial", "virial_tab")


def check_particle(particle: ParticleParams):
    """Raises ValueError if the particle is missing or its void fraction, packing
    fraction, diameter, density or heat capacity is out of range."""
    if particle is None:
        raise ValueError("particle is required (e.g. properties.sorbent.particle_from_material)")
    if not 0.0 < particle.ead < 1.0:
        raise ValueError(f"bed void fraction ead = {particle.ead} is not in (0, 1)")
    if particle.ead + particle.xi_pack >= 1.0:
        raise ValueError(f"ead + xi_pack = {particle.ead + particle.xi_pack} leaves no solid")
    if particle.dp <= 0 or particle.rhos <= 0 or particle.cps <= 0:
        raise ValueError("particle dp, rhos and cps must be positive")


def check_mesh(N: int, L: float):
    """Raises ValueError with fewer than 3 nodes or a non-positive height."""
    if N < 3:
        raise ValueError(f"N = {N}: the zone needs at least 3 nodes")
    if L <= 0:
        raise ValueError(f"zone height L = {L} must be positive")


def check_equilibrium(isotherm_mode, isotherms, enthalpy, virial, virial_tab):
    """Raises ValueError for an unknown isotherm mode or one whose parameters are missing."""
    if isotherm_mode not in ISOTHERM_MODES:
        raise ValueError(f"isotherm_mode {isotherm_mode!r}; use one of {ISOTHERM_MODES}")
    if isotherm_mode == "sips" and (isotherms is None or enthalpy is None):
        raise ValueError("isotherm_mode='sips' needs isotherms and enthalpy "
                         "(e.g. material.sips and material.enthalpy)")
    if isotherm_mode == "virial" and virial is None:
        raise ValueError("isotherm_mode='virial' needs virial (e.g. material.virial)")
    if isotherm_mode == "virial_tab" and (virial is None or virial_tab is None):
        raise ValueError("isotherm_mode='virial_tab' needs virial and virial_tab "
                         "(see correlations.virial_table.build_virial_table)")


def zone_geometry(N, L, particle, side_wall, mesh_type, beta, side="z0") -> GeometryParams:
    """
    Mesh over the zone height and the gas-solid and side-wall areas.

    Args:
        N (int): Number of nodes.
        L (float): Zone height [m].
        particle (ParticleParams): The particle and bed of the zone.
        side_wall (dict): {width_m, depth_m, thickness_m, conductivity_W_mK}; None: no
            side wall (zero areas).
        mesh_type (str): "nonuniform" or "uniform".
        beta (float): Stretching factor of the non-uniform mesh.
        side (str): Refined end of the non-uniform mesh ("z0", "zL" or "bi").

    Returns:
        GeometryParams: The geometry of the zone.
    """
    check_mesh(N, L)
    z, dz, dz_w = build_mesh(L, N, mesh_type, side=side, beta=beta)
    Asg = specific_surface_area(particle.ead, particle.dp, particle.xi_pack)
    if side_wall is None:
        return GeometryParams(dz=dz, Asg=Asg, Awg=0.0, Dw=0.0, ew=0.0, kw=0.0, z=z, dz_w=dz_w,
                              aspect_ratio=0.0)
    w, d = side_wall["width_m"], side_wall["depth_m"]
    return GeometryParams(dz=dz, Asg=Asg, Awg=wall_surface_area(w, d), Dw=hydraulic_diameter(w, d),
                          ew=side_wall["thickness_m"], kw=side_wall["conductivity_W_mK"],
                          z=z, dz_w=dz_w,
                          aspect_ratio=aspect_ratio(w, d))


def build_adsorption_params(inputs: OperatingInputs, N: int, L: float, tables: GasTables, *,
                            particle: ParticleParams, kinetics,
                            isotherms: IsothermParams = None, enthalpy: EnthalpyParams = None,
                            isotherm_mode: str = "sips", virial: VirialParams = None,
                            virial_tab: dict = None, side_wall: dict = None,
                            mesh_type: str = "nonuniform", beta: float = 1.5,
                            side: str = "z0") -> AdsorptionParams:
    """
    AdsorptionParams over a bed of height L, mesh refined at z = 0 by default.

    Args:
        inputs (OperatingInputs): Operating inputs.
        N (int): Number of nodes.
        L (float): Bed height [m].
        tables (GasTables): Lennard-Jones parameters of the gas species.
        particle (ParticleParams): The particle and bed of the zone.
        kinetics (KineticParams | EmpiricalKineticParams): LDF parameters.
        isotherms (IsothermParams): Sips parameters (isotherm_mode="sips").
        enthalpy (EnthalpyParams): Heat of adsorption (isotherm_mode="sips").
        isotherm_mode (str): "sips", "virial" or "virial_tab".
        virial (VirialParams): Virial parameters ("virial", "virial_tab").
        virial_tab (dict): Precomputed Virial table ("virial_tab").
        side_wall (dict): {width_m, depth_m, thickness_m, conductivity_W_mK}; None: no
            side wall.
        mesh_type (str): "nonuniform" or "uniform".
        beta (float): Stretching factor of the non-uniform mesh.
        side (str): Refined end of the non-uniform mesh ("z0", "zL" or "bi").

    Returns:
        AdsorptionParams: The zone parameters, with the closure fields at their defaults.

    Raises:
        ValueError: A missing or invalid particle, isotherm or mesh.
    """
    check_particle(particle)
    check_equilibrium(isotherm_mode, isotherms, enthalpy, virial, virial_tab)
    return AdsorptionParams(
        inputs=inputs, particle=particle,
        geometry=zone_geometry(N, L, particle, side_wall, mesh_type, beta, side=side),
        isotherms=isotherms, enthalpy=enthalpy, tables=tables, kinetics=kinetics,
        isotherm_mode=isotherm_mode, virial=virial, virial_tab=virial_tab)


def build_exchanger_zone_params(inputs: DesorptionInputs, N: int, tables: GasTables, *,
                                particle: ParticleParams, hx: HeatExchangerParams, kinetics,
                                isotherms: IsothermParams = None, enthalpy: EnthalpyParams = None,
                                isotherm_mode: str = "sips", virial: VirialParams = None,
                                virial_tab: dict = None, side_wall: dict = None,
                                mesh_type: str = "nonuniform", beta: float = 1.5,
                                side: str = "bi") -> DesorptionParams:
    """
    DesorptionParams of a zone with gas and an exchanger (preheating, desorption,
    precooling, cooling with purge), over the exchanger height hx.Lz.

    Args:
        inputs (DesorptionInputs): Operating inputs.
        N (int): Number of nodes.
        tables (GasTables): Lennard-Jones parameters of the gas species.
        hx (HeatExchangerParams): The exchanger (equipment.plate_exchanger or
            equipment.tube_exchanger).
        particle (ParticleParams): The particle and bed of the zone.
        kinetics (KineticParams | EmpiricalKineticParams): LDF parameters.
        isotherms (IsothermParams): Sips parameters (isotherm_mode="sips").
        enthalpy (EnthalpyParams): Heat of adsorption (isotherm_mode="sips").
        isotherm_mode (str): "sips", "virial" or "virial_tab".
        virial (VirialParams): Virial parameters ("virial", "virial_tab").
        virial_tab (dict): Precomputed Virial table ("virial_tab").
        side_wall (dict): {width_m, depth_m, thickness_m, conductivity_W_mK}; None: no
            side wall.
        mesh_type (str): "nonuniform" or "uniform".
        beta (float): Stretching factor of the non-uniform mesh.
        side (str): Refined end of the non-uniform mesh ("z0", "zL" or "bi").

    Returns:
        DesorptionParams: The zone parameters, with the closure fields at their defaults.

    Raises:
        ValueError: A missing exchanger, or a missing or invalid particle, isotherm or mesh.
    """
    if hx is None:
        raise ValueError("hx is required (e.g. equipment.plate_exchanger or tube_exchanger)")
    check_particle(particle)
    check_equilibrium(isotherm_mode, isotherms, enthalpy, virial, virial_tab)
    return DesorptionParams(
        inputs=inputs, particle=particle,
        geometry=zone_geometry(N, hx.Lz, particle, side_wall, mesh_type, beta, side=side),
        isotherms=isotherms, enthalpy=enthalpy, hx=hx, tables=tables, kinetics=kinetics,
        isotherm_mode=isotherm_mode, virial=virial, virial_tab=virial_tab)


def build_desorption_params(inputs: DesorptionInputs, N: int, tables: GasTables, **kw):
    """DesorptionParams of the desorption; mesh refined at both ends by default
    (keywords of build_exchanger_zone_params)."""
    return build_exchanger_zone_params(inputs, N, tables, **kw)


def build_preheating_params(inputs: DesorptionInputs, N: int, tables: GasTables, **kw):
    """DesorptionParams of the preheating; uniform mesh by default, a non-uniform one
    refined at z = 0 (keywords of build_exchanger_zone_params)."""
    kw.setdefault("mesh_type", "uniform")
    kw.setdefault("side", "z0")
    return build_exchanger_zone_params(inputs, N, tables, **kw)


def build_cooling_params(inputs: CoolingInputs, N: int, L: float, *,
                         particle: ParticleParams, hx: CoolingHXParams,
                         side_wall: dict = None, mesh_type: str = "uniform", beta: float = 1.5,
                         side: str = "z0", H_SW_override: float = None) -> CoolingParams:
    """
    CoolingParams of the thermal-only cooling.

    Args:
        inputs (CoolingInputs): Operating inputs.
        N (int): Number of nodes.
        L (float): Zone height [m].
        particle (ParticleParams): The particle and bed of the zone.
        hx (CoolingHXParams): The oil-coil exchanger.
        side_wall (dict): Side-wall block; None: no side wall.
        mesh_type (str): "uniform" or "nonuniform".
        beta (float): Stretching factor of the non-uniform mesh.
        side (str): Refined end of the non-uniform mesh.
        H_SW_override (float): Replaces hx.H_SW [W/(m²·K)].

    Returns:
        CoolingParams: The zone parameters.

    Raises:
        ValueError: A missing exchanger or an invalid particle or mesh.
    """
    if hx is None:
        raise ValueError("hx is required (e.g. equipment.plate_exchanger.coil_plate_oil_params)")
    check_particle(particle)
    if H_SW_override is not None:
        hx = dataclasses.replace(hx, H_SW=H_SW_override)
    return CoolingParams(inputs=inputs, particle=particle,
                         geometry=zone_geometry(N, L, particle, side_wall, mesh_type, beta,
                                                side=side),
                         hx=hx)
