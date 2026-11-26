"""
Tube exchanger of Mondino et al. (2022): tubes with square outer section and circular bore.
"""
import math

from pyMBTSA.correlations.heat_transfer import sorbent_tube_heat_transfer_mondino
from pyMBTSA.models.params import HeatExchangerParams
from pyMBTSA.properties.fluids import liquid_properties


def tube_geometry(outer_side, inner_diameter, alpha_gt):
    """
    Unit cell per meter of tube: areas, volumes and fractions of the zone volume
    (bed + wall + fluid).

    Args:
        outer_side (float): Side of the square outer section [m].
        inner_diameter (float): Bore diameter [m].
        alpha_gt (float): Outer tube area per bed volume [m²/m³].

    Returns:
        dict: A_ext, A_int [m²/m]; V_bed, V_wall, V_fluid, V_zone [m³/m]; fr_bed,
            fr_wall, fr_fluid [-].
    """
    A_ext = 4.0 * outer_side
    A_int = math.pi * inner_diameter
    V_fluid = math.pi * inner_diameter**2 / 4.0
    V_wall = outer_side**2 - V_fluid
    V_bed = A_ext / alpha_gt
    V_zone = V_bed + V_wall + V_fluid
    return dict(A_ext=A_ext, A_int=A_int, V_bed=V_bed, V_wall=V_wall,
                V_fluid=V_fluid, V_zone=V_zone,
                fr_bed=V_bed / V_zone, fr_wall=V_wall / V_zone,
                fr_fluid=V_fluid / V_zone)


def tube_exchanger_params(*, outer_side, inner_diameter, alpha_gt, wall_density, wall_cp,
                          height, sorbent_area, fluid_flow, liquid, fluid_T_in_K,
                          h_fluid, h_gt, hft_mode="fixed", lx_per_lz=1.0, tube_length=None):
    """
    Tube exchanger parameters and its unit cell.

    The fluid velocity projected on z is u_f,z = ṁ/(ρ_f·A_fluid), with
    A_fluid = (V_fluid/V_bed)·sorbent_area and ρ_f of `liquid` at the inlet temperature;
    in the balances the velocity is ṁ/(ρ_f(T)·A_fluid) node by node.

    Args:
        outer_side (float): Side of the square outer section [m].
        inner_diameter (float): Bore diameter [m].
        alpha_gt (float): Outer tube area per bed volume [m²/m³].
        wall_density (float): Tube wall density [kg/m³].
        wall_cp (float): Tube wall specific heat [J/(kg·K)].
        height (float): Zone height [m].
        sorbent_area (float): Free sorbent cross-section [m²].
        fluid_flow (float): Fluid mass flow ṁ [kg/s].
        liquid (dict): The fluid table.
        fluid_T_in_K (float): Fluid inlet temperature [K].
        h_fluid (float): Fluid film coefficient [W/(m²·K)], used with hft_mode="fixed".
        h_gt (float): Gas-tube coefficient [W/(m²·K)] (Mondino et al., 2022, Eq. 11).
        hft_mode (str): "fixed" (`h_fluid`) or "correlation" (mass flux inside the tube
            and `tube_length` for the Graetz number).
        lx_per_lz (float): Fluid path length per zone height [-].
        tube_length (float): Graetz length [m]; None: the zone height.

    Returns:
        tuple: (HeatExchangerParams, unit cell of tube_geometry).

    Raises:
        ValueError: hft_mode="fixed" without a positive `h_fluid`.
    """
    if hft_mode == "fixed" and (h_fluid is None or h_fluid <= 0):
        raise ValueError("h_fluid (film fluid ↔ exchanger wall) is required: Mondino does "
                         "not publish it at industrial scale, so it is an assumption to declare.")
    g = tube_geometry(outer_side, inner_diameter, alpha_gt)
    alf_t_ext = g["A_ext"] / g["V_zone"]
    alf_t_int = g["A_int"] / g["V_zone"]
    fluid_density = float(liquid_properties(liquid, fluid_T_in_K)[1])
    u_fz = fluid_flow / (fluid_density * (g["V_fluid"] / g["V_bed"]) * sorbent_area)
    hx = HeatExchangerParams(
        rho_t=wall_density, cp_t=wall_cp,
        Lz=height, Lx=height * lx_per_lz,
        plate_spacing=outer_side,
        alf_t_int=alf_t_int, alf_t_ext=alf_t_ext,
        alpha_bed=alpha_gt,
        alpha_fluid=g["A_int"] / g["V_fluid"],
        d_h_t=inner_diameter, uf=u_fz, G_fluid=fluid_density * u_fz,
        L_straight=tube_length if tube_length else height,
        h_wp=0.0,
        steel_fraction=g["fr_wall"],
        V_zone=sorbent_area * height / g["fr_bed"],
        tf_mode="coil",
        wall_mode="liquid_tubes",
        wall_path="gas_only",
        H_WF=h_fluid or None, hft_mode=hft_mode,
        rho_f_oil=fluid_density,
        phi_oil=g["fr_fluid"],
        uf_oil_z=u_fz,
        liquid=liquid,
        h_ext_mode="fixed", h_ext_fixed=h_gt,
    )
    return hx, g


def tube_exchanger_from_input(eq: dict, zone: str, fluid: dict, liquid, Tf_in_K: float,
                              model: dict, particle, vs):
    """
    Tube exchanger of one zone of a complete input file: the tube of
    `equipment.<zone>.exchanger.tube`, the flow of `<zone>.fluid` and its liquid table,
    h_gt of Eq. 11 (`model.h_sorbent_tube`) with the bulk density (1 − ε − ξ)·ρ_p of the
    zone and |vs|, and the water film of `model.water_film`.

    Args:
        eq (dict): The equipment.
        zone (str): The zone name.
        fluid (dict): The `<zone>.fluid` block of the input.
        liquid (dict): The fluid table.
        Tf_in_K (float): Fluid inlet temperature [K].
        model (dict): The `model` block of the input.
        particle (ParticleParams): The particle of the zone.
        vs (float): Solid velocity [m/s].

    Returns:
        tuple: (HeatExchangerParams, unit cell of tube_geometry).
    """
    z = eq[zone]
    x = z["exchanger"]
    tub = eq[x["tube"]]
    hs, film = model["h_sorbent_tube"], model["water_film"]
    rho_b = particle.rhos * (1.0 - particle.ead - particle.xi_pack)
    h_gt = float(sorbent_tube_heat_transfer_mondino(abs(vs), rho_b, particle.cps, float(tub["outer_side_m"]),
                                         k_g=float(hs["k_g_W_mK"]), a=float(hs["a"]),
                                         b=float(hs["b"])))
    return tube_exchanger_params(
        outer_side=float(tub["outer_side_m"]), inner_diameter=float(tub["inner_diameter_m"]),
        alpha_gt=float(tub["alpha_gt_m2_m3"]),
        wall_density=float(tub["wall_density_kg_m3"]), wall_cp=float(tub["wall_cp_J_kgK"]),
        height=float(z["height_m"]), sorbent_area=math.pi * float(z["diameter_m"])**2 / 4.0,
        fluid_flow=float(fluid["flow_kg_s"]), liquid=liquid, fluid_T_in_K=Tf_in_K,
        h_fluid=film.get("h_W_m2K"), h_gt=h_gt, hft_mode=film["mode"],
        lx_per_lz=float(x["path_length_over_height"]), tube_length=tub.get("graetz_length_m"))
