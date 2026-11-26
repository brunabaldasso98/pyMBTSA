"""
Heat-exchanger coefficients of the zones with plates or tubes. Each table below maps a
mode of `HeatExchangerParams` to its function and is filled by the `@mode` decorator.
"""
import jax.numpy as jnp
from jax import vmap

from pyMBTSA.correlations.heat_transfer import (fluid_baffle_heat_transfer,
                                                gas_plate_heat_transfer, kim_packet_fraction,
                                                kim_wall_to_gas_heat_transfer,
                                                kim_wall_to_solid_heat_transfer,
                                                liquid_tube_heat_transfer, oil_tube_heat_transfer)
from pyMBTSA.properties.fluids import coolant_properties, liquid_properties
from pyMBTSA.properties.mixture import gas_properties
from pyMBTSA.utils.constants import (F_NO_WALL, F_WHOLE_WALL, HYDRAULIC_FACTOR, PLATE_GAP_TO_D,
                                     S_PER_H)
from pyMBTSA.utils.modes import mode, pick


FLUID_GEOMETRY = {}
H_WP           = {}
BED_SIDE       = {}
H_EXT          = {}
WALL_PATH      = {}
GAS_FILM       = {}
LIQUID_FILM    = {}
FLUID_SIDE     = {}
FLUID_BY_WALL  = {}


@mode(FLUID_GEOMETRY, "coil", "oil_coil", "measured")
def _geometry_given(hx, inp, tables):
    """Channel as given in `HeatExchangerParams`."""
    return dict(G_fluid=hx.G_fluid, alf_fluid=hx.alpha_fluid, alf_t_int=hx.alf_t_int, Lx=hx.Lx)


def _need(hx, fields, what):
    """Raises ValueError if a field the chosen mode reads is None in `HeatExchangerParams`."""
    missing = [f for f in fields if getattr(hx, f) is None]
    if missing:
        raise ValueError(f"{what} needs {missing} in the exchanger parameters.")


@mode(FLUID_GEOMETRY, "baffle")
def _geometry_baffle(hx, inp, tables):
    """Baffled plate: mass flux of the heating gas at `T_ref_fluid_K`, hydraulic area and length of the baffle."""
    _need(hx, ("T_ref_fluid_K", "D_h_baffle", "A_fluid_baffle", "Lx_baffle"), 'tf_mode="baffle"')
    rho_ref, _, _, _, _, _ = gas_properties(hx.T_ref_fluid_K, inp["P_Pa"], inp["y_co2_fluid"], tables)
    alf_fluid = HYDRAULIC_FACTOR / hx.D_h_baffle
    return dict(G_fluid=rho_ref * (inp["Qg"] / S_PER_H) / hx.A_fluid_baffle,
                alf_fluid=alf_fluid,
                alf_t_int=alf_fluid * hx.A_fluid_baffle * hx.Lx_baffle / hx.V_zone,
                Lx=hx.Lx_baffle)


@mode(H_WP, "fixed")
def _h_wp_fixed(hx, bed):
    """One `h_wp` for the whole bed."""
    return hx.h_wp


@mode(H_WP, "kim2016")
def _h_wp_kim2016(hx, bed):
    """Wall-solid coefficient by packet renewal, Kim et al. (2016) after Baskakov et al. (1973), node by node."""
    _need(hx, ("a_h",), "the Kim 2016 wall closure (desorption.a_h of the input)")
    return vmap(lambda vg_i, r_i, m_i, k_i: kim_wall_to_solid_heat_transfer(
        vg_i, r_i, m_i, k_i, bed["rhos"], bed["cps"], bed["ks"], bed["dp"], bed["eps_bed"],
        bed["sphericity"], PLATE_GAP_TO_D * hx.plate_spacing, hx.a_h))(
        bed["u_superficial"], bed["rhog"], bed["mug"], bed["kg"])


@mode(BED_SIDE, "baseline", "imposed", "liquid_tubes")
def _bed_plate(hx, bed):
    """Baseline: gas-plate correlation, `h_wp` by `h_wp_mode`, the whole wall to gas and solid."""
    h_ext = vmap(lambda vg, r_i, m_i, k_i, c_i: gas_plate_heat_transfer(
        vg, r_i, m_i, k_i, c_i, hx.plate_spacing))(
        bed["v"], bed["rhog"], bed["mug"], bed["kg"], bed["cp_mass"])
    h_wp = pick(H_WP, hx.h_wp_mode, "h_wp_mode")(hx, bed)
    return h_ext, h_wp, F_WHOLE_WALL, F_WHOLE_WALL


@mode(BED_SIDE, "qualification")
def _bed_kim2016(hx, bed):
    """Packet-renewal closure of Kim et al. (2016): wall-gas, wall-solid and the packet fraction `f_b`."""
    _need(hx, ("a_h",), "the Kim 2016 wall closure (desorption.a_h of the input)")
    h_ext = vmap(lambda r_i, m_i, k_i, c_i: kim_wall_to_gas_heat_transfer(
        r_i, m_i, k_i, c_i, bed["rhos"], bed["dp"]))(
        bed["rhog"], bed["mug"], bed["kg"], bed["cp_mass"])
    f_b = vmap(lambda vg_i, r_i, m_i: kim_packet_fraction(
        vg_i, r_i, m_i, bed["rhos"], bed["dp"], bed["eps_bed"], bed["sphericity"], hx.a_h))(
        bed["u_superficial"], bed["rhog"], bed["mug"])
    return h_ext, _h_wp_kim2016(hx, bed), f_b, 1.0 - f_b


@mode(H_EXT, "correlation")
def _h_ext_correlation(hx, h_ext):
    """`h_ext` of the bed-side correlation."""
    return h_ext


@mode(H_EXT, "fixed")
def _h_ext_fixed(hx, h_ext):
    """One `h_ext_fixed` for every node."""
    _need(hx, ("h_ext_fixed",), 'h_ext_mode="fixed"')
    return jnp.full_like(h_ext, hx.h_ext_fixed)


@mode(WALL_PATH, "gas_and_solid")
def _path_gas_and_solid(f_sol):
    """The wall heats gas and solid."""
    return f_sol


@mode(WALL_PATH, "gas_only")
def _path_gas_only(f_sol):
    """The wall heats only the gas."""
    return F_NO_WALL


@mode(GAS_FILM, "coil")
def _film_coil(hx, inp, tables, geo, Tf, T_wall, P, rho_f, mu_f, k_f, cp_f):
    """Gas inside a coil: tube correlation."""
    return oil_tube_heat_transfer(rho_f, cp_f, mu_f, k_f, hx.uf, hx.d_h_t, hx.L_straight)


@mode(GAS_FILM, "baffle", "measured")
def _film_baffle(hx, inp, tables, geo, Tf, T_wall, P, rho_f, mu_f, k_f, cp_f):
    """Gas in the baffled plate channel: baffle correlation, node by node."""
    _need(hx, ("D_eq_baffle",), "the baffle film")
    return vmap(lambda T_i, Tw_i, P_i: fluid_baffle_heat_transfer(
        T_i, Tw_i, P_i, inp["y_co2_fluid"], geo["G_fluid"], hx.D_eq_baffle, tables))(Tf, T_wall, P)


@mode(LIQUID_FILM, "fixed")
def _liquid_film_fixed(hx, mu_f, k_f, cp_f, G_fluid, N):
    """One `H_WF` for every node."""
    _need(hx, ("H_WF",), 'hft_mode="fixed"')
    return jnp.full(N, hx.H_WF)


@mode(LIQUID_FILM, "correlation")
def _liquid_film_correlation(hx, mu_f, k_f, cp_f, G_fluid, N):
    """Liquid-tube correlation (thermal entry, transition, Gnielinski), node by node."""
    return liquid_tube_heat_transfer(mu_f, k_f, cp_f, G_fluid, hx.d_h_t, hx.L_straight)


@mode(FLUID_SIDE, "oil_coil")
def _fluid_oil_coil(hx, inp, tables, geo, Tf, T_wall, P, N):
    """Cooling with purge: coolant oil in the coil."""
    mu_f, rho_f, k_f, cp_f = coolant_properties(hx, Tf)
    hft = hx.hft_multiplier * oil_tube_heat_transfer(
        rho_f, cp_f, mu_f, k_f, hx.uf, hx.d_h_t, hx.L_straight)
    return dict(hft=hft, rho_f=rho_f, cp_f=cp_f, G_fluid=rho_f * hx.uf_oil_z * (hx.Lx / hx.Lz))


@mode(FLUID_BY_WALL, "liquid_tubes")
def _fluid_liquid(hx, inp, tables, geo, Tf, T_wall, P, N):
    """Liquid (the `liquid` table of `hx`) in the tubes, film by `hft_mode`."""
    mu_f, rho_f, k_f, cp_f = liquid_properties(hx.liquid, Tf)
    G_fluid = hx.rho_f_oil * hx.uf_oil_z * (geo["Lx"] / hx.Lz)
    hft = pick(LIQUID_FILM, hx.hft_mode, "hft_mode")(hx, mu_f, k_f, cp_f, G_fluid, N)
    return dict(hft=hft, rho_f=rho_f, cp_f=cp_f, G_fluid=G_fluid,
                alf_fluid=geo["alf_t_int"] / hx.phi_oil)


@mode(FLUID_SIDE, "baffle", "coil", "measured")
def _fluid_by_wall(hx, inp, tables, geo, Tf, T_wall, P, N):
    """Gas or liquid in the exchanger, by `wall_mode`."""
    return pick(FLUID_BY_WALL, hx.wall_mode, "wall_mode")(hx, inp, tables, geo, Tf, T_wall, P, N)


@mode(FLUID_BY_WALL, "baseline", "qualification", "imposed")
def _fluid_gas(hx, inp, tables, geo, Tf, T_wall, P, N):
    """Heating gas in the channel, film by `tf_mode`."""
    rho_f, mu_f, k_f, _, cp_f, _ = vmap(
        lambda T_i, P_i: gas_properties(T_i, P_i, inp["y_co2_fluid"], tables))(Tf, P)
    film = pick(GAS_FILM, hx.tf_mode, "tf_mode")
    hft = hx.hft_multiplier * film(hx, inp, tables, geo, Tf, T_wall, P, rho_f, mu_f, k_f, cp_f)
    return dict(hft=hft, rho_f=rho_f, cp_f=cp_f)


def exchanger_terms(params, inp, N, Tf, T_wall, P, v, rhog, mug, kg, cp_mass):
    """
    Exchange coefficients of the exchanger wall and the fluid properties.

    The particle and the bed come from `params.particle`.

    Args:
        params (object): Zone parameters, with `hx`, `tables` and `particle`.
        inp (dict): Zone inputs read by the modes: `P_Pa`, `y_co2_fluid`, `Qg` and `Tf_in`.
        N (int): Number of nodes.
        Tf (jax.Array): Fluid temperature at each node [K].
        T_wall (jax.Array): Wall temperature at each node [K].
        P (jax.Array): Pressure at each node [Pa].
        v (jax.Array): Interstitial gas velocity at each node [m/s].
        rhog (jax.Array): Gas density at each node [kg/m³].
        mug (jax.Array): Gas viscosity at each node [Pa·s].
        kg (jax.Array): Gas thermal conductivity at each node [W/(m·K)].
        cp_mass (jax.Array): Gas heat capacity at each node [J/(kg·K)].

    Returns:
        dict: `h_ext` (wall-gas) and `h_wp` (wall-solid) [W/(m²·K)], packet fractions
            `f_sol` and `f_gas` [-], fluid film `hft` [W/(m²·K)], fluid properties
            `rho_f` and `cp_f`, mass flux `G_fluid` [kg/(m²·s)], the area densities
            `alf_fluid`, `alf_t_int`, `alf_t_ext` and `alpha_bed`, the lengths `Lx` and
            `Lz` [m] and the inlet fluid temperature `Tf_in` [K].
    """
    hx = params.hx
    tables = params.tables
    pt = params.particle
    bed = dict(v=v, u_superficial=pt.ead * jnp.abs(v), rhog=rhog, mug=mug, kg=kg, cp_mass=cp_mass,
               rhos=pt.rhos, cps=pt.cps, dp=pt.dp, eps_bed=pt.ead,
               ks=pt.ks, sphericity=pt.sphericity)

    geo = pick(FLUID_GEOMETRY, hx.tf_mode, "tf_mode")(hx, inp, tables)

    h_ext, h_wp, f_sol, f_gas = pick(BED_SIDE, hx.wall_mode, "wall_mode")(hx, bed)
    h_ext = pick(H_EXT, hx.h_ext_mode, "h_ext_mode")(hx, h_ext)
    f_sol = pick(WALL_PATH, hx.wall_path, "wall_path")(f_sol)

    fluid_side = pick(FLUID_SIDE, hx.tf_mode, "tf_mode")
    fluid = {**geo, **fluid_side(hx, inp, tables, geo, Tf, T_wall, P, N)}

    return dict(h_ext=h_ext, h_wp=h_wp, f_sol=f_sol, f_gas=f_gas, hft=fluid["hft"],
                rho_f=fluid["rho_f"], cp_f=fluid["cp_f"], G_fluid=fluid["G_fluid"],
                alf_fluid=fluid["alf_fluid"], alf_t_int=fluid["alf_t_int"],
                alf_t_ext=hx.alf_t_ext, alpha_bed=hx.alpha_bed,
                Lx=fluid["Lx"], Lz=hx.Lz, Tf_in=inp["Tf_in"])
