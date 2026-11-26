"""
Plate exchangers built from the `exchanger` block of an equipment zone.
"""
import math

from pyMBTSA.models.params import CoolingHXParams, HeatExchangerParams, ParticleParams
from pyMBTSA.utils.constants import M_CO2, M_N2, S_PER_H, R
from pyMBTSA.utils.flow import gas_velocity


def gas_density(y_co2, T_K, pressure_Pa):
    """Ideal-gas density [kg/m³] of a CO2/N2 mixture with CO2 mole fraction `y_co2`, at
    T_K [K] and pressure_Pa [Pa]."""
    M_mix = y_co2 * float(M_CO2) + (1.0 - y_co2) * float(M_N2)
    return pressure_Pa * M_mix / (R * T_K)


def check_type(x: dict, expected: str):
    """Raises ValueError if the exchanger block is not of type `expected`."""
    if x.get("type") != expected:
        raise ValueError(f"exchanger type {x.get('type')!r}; this builder needs {expected!r}")


def baffle_plate_params(z: dict, Qg: float, y_co2_fluid: float,
                        pressure_Pa: float = 1e5) -> HeatExchangerParams:
    """
    Hollow plates heated by gas through baffled ducts. The steel is the plate shell
    (2 faces) plus the baffles.

    Args:
        z (dict): The zone block of the equipment, with a "baffle_plates" exchanger.
        Qg (float): Heating-gas flow at the reference temperature of the exchanger block
            [m³/h].
        y_co2_fluid (float): CO2 mole fraction of the heating gas [-].
        pressure_Pa (float): Heating-gas pressure [Pa].

    Returns:
        HeatExchangerParams: The exchanger (tf_mode="baffle").
    """
    x = z["exchanger"]
    check_type(x, "baffle_plates")
    n_plates, n_coils = x["n_plates"], x["n_plates"] - 1
    L, H, sheet, d = x["plate_width_m"], x["plate_height_m"], x["sheet_thickness_m"], x["coil_inner_diameter_m"]
    lx, V_zone, ducts = x["coil_length_m"], x["zone_volume_m3"], x["duct_heights_m"]

    A_plates = n_plates * 2.0 * L * H
    A_tubes = n_coils * math.pi * d * lx
    mean_duct_height = (ducts[0] + ducts[1] + ducts[2] + ducts[3]) / 4.0
    V_shell = n_plates * L * H * (2.0 * sheet)
    V_baffles = n_plates * x["n_baffles"] * L * mean_duct_height * sheet
    A_fluid = n_coils * math.pi * (d / 2) ** 2
    uf = gas_velocity(Qg, A_fluid)

    return HeatExchangerParams(
        rho_t=x["wall_density_kg_m3"],
        cp_t=x["wall_cp_J_kgK"],
        Lz=z["height_m"],
        Lx=lx,
        plate_spacing=x["plate_gap_m"],
        alf_t_int=A_tubes / V_zone,
        alf_t_ext=A_plates / V_zone,
        alpha_bed=A_plates / (z["free_area_m2"] * z["height_m"]),
        alpha_fluid=A_tubes / (A_fluid * lx),
        d_h_t=d,
        uf=uf,
        G_fluid=gas_density(y_co2_fluid, x["flow_reference_T_K"], pressure_Pa) * uf,
        L_straight=L,
        h_wp=x["h_wall_bed_W_m2K"],
        steel_fraction=(V_shell + V_baffles) / V_zone,
        V_zone=V_zone,
        D_h_baffle=x["baffle_hydraulic_diameter_m"],
        D_eq_baffle=x["baffle_equivalent_diameter_m"],
        A_fluid_baffle=n_plates * mean_duct_height * x["plate_thickness_m"],
        Lx_baffle=4 * L,
        T_ref_fluid_K=x["flow_reference_T_K"],
    )


def coil_plate_params(z: dict, fluid_flow_m3h: float, y_co2_fluid: float,
                      pressure_Pa: float = 1e5) -> HeatExchangerParams:
    """
    Plates with a circular coil heated by gas. The effective Lx makes the projected
    fluid velocity u·Lz/Lx equal u·H_plate/Lx_coil.

    Args:
        z (dict): The zone block of the equipment, with a "coil_plates" exchanger.
        fluid_flow_m3h (float): Heating-gas flow [m³/h].
        y_co2_fluid (float): CO2 mole fraction of the heating gas [-].
        pressure_Pa (float): Heating-gas pressure [Pa].

    Returns:
        HeatExchangerParams: The exchanger (tf_mode="coil").
    """
    x = z["exchanger"]
    check_type(x, "coil_plates")
    n_plates, n_coils = x["n_plates"], x["n_plates"] - 1
    d, lx, V_zone = x["coil_inner_diameter_m"], x["coil_length_m"], x["zone_volume_m3"]

    A_tubes = n_coils * math.pi * d * lx
    A_fluid = n_coils * math.pi * (d / 2.0) ** 2
    V_fluid = A_fluid * lx
    V_steel = n_plates * (2.0 * x["sheet_thickness_m"]) * x["plate_width_m"] * x["plate_height_m"]
    uf = (fluid_flow_m3h / S_PER_H) / A_fluid
    return HeatExchangerParams(
        rho_t=x["wall_density_kg_m3"], cp_t=x["wall_cp_J_kgK"],
        Lz=z["height_m"],
        Lx=lx * (z["height_m"] / x["plate_height_m"]),
        plate_spacing=x["plate_gap_m"],
        alf_t_int=A_tubes / V_zone,
        alf_t_ext=x["plate_area_m2"] / V_zone,
        alpha_bed=x["plate_area_m2"] / (z["free_area_m2"] * z["height_m"]),
        alpha_fluid=A_tubes / V_fluid,
        d_h_t=d,
        uf=uf,
        G_fluid=gas_density(y_co2_fluid, x["flow_reference_T_K"], pressure_Pa) * uf,
        L_straight=x["plate_width_m"],
        h_wp=x["h_wall_bed_W_m2K"],
        steel_fraction=V_steel / V_zone,
        V_zone=V_zone,
        tf_mode="coil",
        D_eq_baffle=d,
    )


def coil_plate_oil_params(z: dict, particle: ParticleParams, vs: float,
                          oil_flow_m3h: float, liquid=None) -> CoolingHXParams:
    """
    Plates with a circular oil coil (thermal-only cooling). The projected oil velocity
    uses the zone height, so the residence time in the domain equals the one in the
    coil. H_SW is the Schlünder penetration coefficient, 2/√π·√(k·ρ_bulk·cp·|vs|/dp),
    with the particle of the zone.

    Args:
        z (dict): The zone block of the equipment, with a "coil_plates_oil" exchanger.
        particle (ParticleParams): The particle of the zone.
        vs (float): Solid velocity [m/s].
        oil_flow_m3h (float): Oil flow [m³/h].
        liquid (dict): The coolant, from the fluids block of the input.

    Returns:
        CoolingHXParams: The exchanger.
    """
    x = z["exchanger"]
    check_type(x, "coil_plates_oil")
    n_plates, n_coils = x["n_plates"], x["n_plates"] - 1
    d, lx, V_zone = x["coil_inner_diameter_m"], x["coil_length_m"], x["zone_volume_m3"]

    V_steel = n_plates * (2.0 * x["sheet_thickness_m"]) * x["plate_width_m"] * x["plate_height_m"]
    steel_fraction = V_steel / V_zone
    V_oil = n_coils * math.pi * (d / 2.0) ** 2 * lx
    A_tubes = n_coils * math.pi * d * lx
    A_oil = n_coils * math.pi * (d / 2.0) ** 2
    uf_oil = (oil_flow_m3h / S_PER_H) / A_oil

    rho_bulk = (1.0 - particle.ead - particle.xi_pack) * particle.rhos
    H_SW = (2.0 / math.sqrt(math.pi)) * math.sqrt(
        x["penetration_k_W_mK"] * rho_bulk * particle.cps * abs(vs) / particle.dp)

    return CoolingHXParams(
        rho_t=x["wall_density_kg_m3"] * steel_fraction,
        cp_t=x["wall_cp_J_kgK"],
        alf_t_int=A_tubes / V_zone,
        alf_t_ext=x["plate_area_m2"] / V_zone,
        uf_oil=uf_oil,
        H_SW=H_SW,
        alpha_sw_solid=x["plate_area_m2"] / (z["free_area_m2"] * z["height_m"]),
        phi_oil=V_oil / V_zone,
        uf_oil_z=uf_oil * (z["height_m"] / lx),
        steel_fraction=steel_fraction,
        d_coil_tube=d,
        Lx_coil=lx,
        L_straight=x["plate_width_m"],
        kw_steel=x["wall_conductivity_W_mK"],
        liquid=liquid,
    )


def coil_plate_oil_purge_params(z: dict, particle: ParticleParams, vs: float,
                                oil_flow_m3h: float, H_SW: float = None,
                                liquid=None) -> HeatExchangerParams:
    """
    The oil-coil plates of coil_plate_oil_params for the cooling with a gas purge: the
    same wall, oil and solid–wall coefficient (H_SW, or the given value), plus the gas
    exchanging with the plates across the gap `plate_gap_m`.

    Args:
        z (dict): The zone block of the equipment, with a "coil_plates_oil" exchanger.
        particle (ParticleParams): The particle of the zone.
        vs (float): Solid velocity [m/s].
        oil_flow_m3h (float): Oil flow [m³/h].
        H_SW (float): Wall-to-bed coefficient [W/(m²·K)]; None: the Schlünder value.
        liquid (dict): The coolant, from the fluids block of the input.

    Returns:
        HeatExchangerParams: The exchanger (tf_mode="oil_coil").

    Raises:
        ValueError: The exchanger block has no `plate_gap_m`.
    """
    x = z["exchanger"]
    if "plate_gap_m" not in x:
        raise ValueError("cooling with purge: the exchanger block needs plate_gap_m "
                         "(gas gap between the plates)")
    c = coil_plate_oil_params(z, particle, vs, oil_flow_m3h, liquid)
    return HeatExchangerParams(
        rho_t=x["wall_density_kg_m3"],
        cp_t=c.cp_t,
        Lz=z["height_m"],
        Lx=c.Lx_coil,
        plate_spacing=x["plate_gap_m"],
        alf_t_int=c.alf_t_int,
        alf_t_ext=c.alf_t_ext,
        alpha_bed=c.alpha_sw_solid,
        alpha_fluid=c.alf_t_int / c.phi_oil,
        d_h_t=c.d_coil_tube,
        uf=c.uf_oil,
        G_fluid=0.0,
        L_straight=c.L_straight,
        h_wp=c.H_SW if H_SW is None else H_SW,
        steel_fraction=c.steel_fraction,
        V_zone=x["zone_volume_m3"],
        tf_mode="oil_coil",
        phi_oil=c.phi_oil,
        uf_oil_z=c.uf_oil_z,
        liquid=liquid,
    )
