"""
Cooling zone.
"""
import jax.numpy as jnp
from jax import lax

from pyMBTSA.correlations.heat_transfer import oil_tube_heat_transfer
from pyMBTSA.models.desorption import initialize_conditions as initialize_conditions_purge
from pyMBTSA.models.species import DRY_CO2_N2
from pyMBTSA.models.zone_model import (DANCKWERTS, GasBoundary, ZoneSpec,
                                       exchanger_wall_energy_balance, fluid_energy_balance,
                                       solid_energy_balance, vf_mesh)
from pyMBTSA.numerics.finite_differences import (cumulative_trapezoid, grad_central,
                                                 upwind_backward, upwind_forward, zero_end_flux,
                                                 zero_gradient_d2C_dz2)
from pyMBTSA.numerics.finite_volumes import (cell_faces, divergence, face_fluxes, face_values,
                                             inlet_flux, limited_slopes, no_dispersion_at_ends,
                                             outlet_flux)
from pyMBTSA.properties.fluids import coolant_properties
from pyMBTSA.utils.constants import D_FLOOR


def purge_check(spec):
    """Raises if PURGE_INLET cannot be used with `spec` (GasBoundary.check)."""
    if spec.side_wall:
        raise ValueError("PURGE_INLET only exists in zones with DesorptionParams.")
    if spec.scheme == "vf":
        raise NotImplementedError("scheme='vf' is not available with PURGE_INLET; "
                                  "use the Danckwerts inlet.")


def purge_velocity(inp, source, source_bed, Ct, Tg, P, z, dz_w, ead):
    """v = (F_purge + ∫₀^z source dz')/C_T and u = ε·v [m/s] (GasBoundary.velocity)."""
    v = (inp["F_purge"] + cumulative_trapezoid(source, z)) / Ct
    u = ead * v
    return v, u


def purge_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                       dz, dz0, dzL, z, ead, molefrac):
    """DF gas gradients with the Robin inlet conditions above at z = 0, or held inlet
    values with `spec.inlet_dirichlet`, and zero gradient at z = L
    (GasBoundary.df_gradients)."""
    dC = upwind_backward(Cg, dz)
    dT = upwind_backward(Tg, dz)
    hL = z[-1] - z[-2]
    dC2 = grad_central(zero_end_flux(dC, "z=L"), z)
    cond = grad_central(zero_end_flux(lam * dT, "z=L"), z)
    C_in = inp["y_in"] * Ct[0]
    dC = dC.at[-1].set((Cg[-1] - Cg[-2]) / dzL)
    dC2 = dC2.at[-1].set(zero_gradient_d2C_dz2(Cg, hL, "z=L"))
    if spec.inlet_dirichlet:
        dC = dC.at[0].set((Cg[1] - Cg[0]) / dz0)
        dT = dT.at[0].set((Tg[1] - Tg[0]) / dz0)
    else:
        dC = dC.at[0].set((v[0] / jnp.maximum(Dax[0], D_FLOOR)) * (Cg[0] - C_in))
        dT = dT.at[0].set((v[0] * cp_molar[0] * Ct[0] / jnp.maximum(lam[0], D_FLOOR))
                          * (Tg[0] - inp["Tg_in"]))
    dT = dT.at[-1].set((Tg[-1] - Tg[-2]) / dzL)
    cond = cond.at[-1].set(zero_gradient_d2C_dz2(Tg, hL, "z=L", lam[-1]))
    dCt_dz = upwind_backward(Ct, dz)
    dCt_dz = dCt_dz.at[0].set((Ct[1] - Ct[0]) / dz0)
    dCt_dz = dCt_dz.at[-1].set((Ct[-1] - Ct[-2]) / dzL)
    if molefrac:
        disp = grad_central(zero_end_flux(Ct * Dax * upwind_backward(yc, dz), "z=L"), z)
        disp = disp.at[-1].set(zero_gradient_d2C_dz2(yc, hL, "z=L", Ct[-1] * Dax[-1]))
    else:
        disp = Dax * dC2
    return dict(dC_dz=dC, dTg_dz=dT, dCt_dz=dCt_dz, disp=disp, cond=cond)


PURGE_INLET = GasBoundary("purge_inlet", "inlet_bottom",
                          check=purge_check,
                          velocity=purge_velocity,
                          df_gradients=purge_df_gradients)


def thermal_only_rhs(y, params, return_aux=False, spec=None):
    """
    dy/dt of the cooling without gas, [Ts, T_hx, Tf]: the same solid, wall and fluid
    balances as the other zones, with q_gs = q_hx_gas = q_ads = 0. The wall exchanges
    with the solid (H_SW) and the fluid (H_WF, or the oil-tube correlation).

    Two schemes (spec.scheme):
        "df"  first-order upwind on the nodes; the inlet node of each phase is held at its
              inlet value (solid at z = L, oil at z = 0). Not conservative between the
              phases at the ends: at its held node a phase does not take the heat the wall
              exchanges with it there, O(Δz)
        "vf"  conservative finite volumes on the cells of vf_mesh (half cells at the ends):
              solid, wall and oil share the same cells and each phase enters through the
              face flux at its inlet end, so the heat the wall exchanges in a cell is the
              heat the two phases receive there. MUSCL reconstruction with spec.limiter

    Args:
        y (jnp.ndarray): The state [Ts, T_hx, Tf], (3N,) [K].
        params (CoolingParams): The zone parameters.
        return_aux (bool): Also return aux = {"balance": the terms of the zone energy
            balance} (read by analysis.balance; never used in dy/dt).
        spec (ZoneSpec): The zone (its scheme and limiter); None: "df".

    Returns:
        jnp.ndarray: dy/dt [K/s], (3N,), or (dy/dt, aux) with `return_aux`.
    """
    N = y.shape[0] // 3
    hx = params.hx
    vf = spec is not None and spec.scheme == "vf"

    Ts = lax.dynamic_slice(y, (0 * N,), (N,))
    T_hx = lax.dynamic_slice(y, (1 * N,), (N,))
    Tf = lax.dynamic_slice(y, (2 * N,), (N,))
    if not vf:
        Ts = Ts.at[-1].set(params.inputs.Ts_in)
        Tf = Tf.at[0].set(params.inputs.Tf_in)

    uf_z = hx.uf_oil_z
    mu_f, rho_f, k_f, cp_f = coolant_properties(hx, Tf)
    H_WF = oil_tube_heat_transfer(rho_f, cp_f, mu_f, k_f, hx.uf_oil, hx.d_coil_tube,
                                  hx.L_straight)

    if vf:
        solid_advection, cond_pack, oil_advection = thermal_only_vf_transport(
            params, spec.limiter, Ts, Tf)
    else:
        dz = params.geometry.dz
        solid_advection = -params.inputs.vs_res * upwind_forward(Ts, dz)
        cond_pack = params.particle.xi_pack * params.particle.lambda_pack * grad_central(
            grad_central(Ts, params.geometry.z), params.geometry.z)
        oil_advection = -uf_z * upwind_backward(Tf, dz)

    zero = jnp.zeros(N)
    q_hx_solid = hx.H_SW * hx.alpha_sw_solid * (T_hx - Ts)
    dTs_dt, solid_capacity = solid_energy_balance(
        params.particle, solid_advection, zero, q_hx_solid, zero, cond_pack, return_terms=True)
    dThx_dt = exchanger_wall_energy_balance(hx.rho_t * hx.cp_t, zero,
                                            hx.H_SW * hx.alf_t_ext * (Ts - T_hx),
                                            hx.alf_t_int * H_WF * (Tf - T_hx))
    dTf_dt = fluid_energy_balance(oil_advection, hx.alf_t_int / hx.phi_oil,
                                  H_WF, Tf, T_hx, rho_f, cp_f)

    if not vf:
        dTs_dt = dTs_dt.at[-1].set(0.0)
    if hx.wall_mode == "imposed":
        dThx_dt = jnp.zeros_like(dThx_dt)
        dTf_dt = jnp.zeros_like(dTf_dt)
    if not vf:
        dTf_dt = dTf_dt.at[0].set(0.0)
    dy_dt = jnp.concatenate([dTs_dt, dThx_dt, dTf_dt])

    if return_aux:
        aux = dict(balance=thermal_only_balance_terms(params, vf, Ts, solid_capacity,
                                                       q_hx_solid, cond_pack, oil_advection,
                                                       rho_f * cp_f))
        return dy_dt, aux
    return dy_dt


def thermal_only_vf_transport(params, limiter, Ts, Tf):
    """
    Transport terms of the thermal-only zone in conservative finite volumes. Fluxes per
    area, positive upward: the solid v_s·Ts (v_s < 0, it enters at z = L with Ts_in), the
    conduction in the packing −ξ·λ_pack·∂Ts/∂z (insulated ends) and the oil u_f,z·Tf (it
    enters at z = 0 with Tf_in).

    Args:
        params (CoolingParams): The zone parameters.
        limiter (str): The slope limiter of the reconstruction (spec.limiter).
        Ts (jnp.ndarray): Solid temperature in the cells [K], (N,).
        Tf (jnp.ndarray): Oil temperature in the cells [K], (N,).

    Returns:
        tuple: (−∂(v_s·Ts)/∂z [K/s], ξ·λ_pack·∂²Ts/∂z² [W/m³], −∂(u_f,z·Tf)/∂z [K/s]),
            (N,) each.
    """
    N = Ts.shape[0]
    zc, zf, vol, lim = vf_mesh(params.geometry.z, params.geometry.dz_w, limiter)
    dzc = zc[1:] - zc[:-1]
    vs = params.inputs.vs_res
    uf_z = params.hx.uf_oil_z

    Ts_face = face_values(Ts, limited_slopes(Ts, zc, lim), zc, zf, vs * jnp.ones(N - 1))
    F_Ts = face_fluxes(outlet_flux(vs, Ts[0]), vs * Ts_face,
                       inlet_flux(vs, params.inputs.Ts_in))

    G_cond = no_dispersion_at_ends(
        -params.particle.xi_pack * params.particle.lambda_pack * (Ts[1:] - Ts[:-1]) / dzc)

    Tf_face = face_values(Tf, limited_slopes(Tf, zc, lim), zc, zf, uf_z * jnp.ones(N - 1))
    F_Tf = face_fluxes(inlet_flux(uf_z, params.inputs.Tf_in), uf_z * Tf_face,
                       outlet_flux(uf_z, Tf[-1]))

    return -divergence(F_Ts, vol), -divergence(G_cond, vol), -divergence(F_Tf, vol)


def thermal_only_balance_terms(params, vf, Ts, solid_capacity, q_hx_solid, cond_pack,
                               oil_advection, oil_capacity):
    """
    The terms of the energy balance of the thermal-only zone, so that analysis.balance only
    sums them. Two control volumes:

        solid:  Σ w·C_acc·∂Ts/∂t = C_adv·(solid end fluxes) + Σ w·(q_hx_solid + cond_pack)
        zone (solid + wall + oil): the exchanges cancel, what is left is the solid end
                fluxes and the oil transport against the accumulation of the three

    The cells w are the ones of the scheme: with "vf" the cells of vf_mesh, the same for
    the three phases; with "df" the cell of each node is the interval towards its upwind
    neighbor ([z_i, z_i+1] for the solid, [z_i−1, z_i] for the oil, none at the held inlet
    node). With df the zone balance then closes only to O(Δz): at each end one phase counts
    the exchange of its node and the other does not.

    Args:
        params (CoolingParams): The zone parameters.
        vf (bool): True with the scheme "vf".
        Ts (jnp.ndarray): Solid temperature [K], (N,).
        solid_capacity (dict): The heat capacities of solid_energy_balance (accumulation,
            advected) [J/(m³·K)].
        q_hx_solid (jnp.ndarray): Exchanger wall → solid [W/m³ of bed], (N,).
        cond_pack (jnp.ndarray): Conduction in the packing [W/m³ of bed], (N,).
        oil_advection (jnp.ndarray): The transport term of the oil equation [K/s], (N,).
        oil_capacity (jnp.ndarray): ρf·cpf of the oil [J/(m³·K)], (N,).

    Returns:
        dict: The terms; fluxes per bed area, positive upward; per-cell terms per volume
            of bed, of zone (wall) or of oil, with the factors that bring them to the
            bed volume.
    """
    N = Ts.shape[0]
    hx = params.hx
    vs = params.inputs.vs_res
    z = params.geometry.z

    if vf:
        cell_width = vf_mesh(z, params.geometry.dz_w, "upwind1")[2]
        solid_width = oil_width = wall_width = cell_width
    else:
        intervals = z[1:] - z[:-1]
        solid_width = jnp.concatenate([intervals, jnp.zeros(1)])
        oil_width = jnp.concatenate([jnp.zeros(1), intervals])
        faces = cell_faces(z)
        wall_width = faces[1:] - faces[:-1]

    solid_T_end = (outlet_flux(vs, Ts[0]), inlet_flux(vs, params.inputs.Ts_in))

    zone_per_bed = hx.alpha_sw_solid / hx.alf_t_ext

    ones = jnp.ones(N)
    return dict(
        cell_width=solid_width,
        solid_T_end=solid_T_end,
        solid_accumulation_capacity=solid_capacity["accumulation"] * ones,
        solid_advected_capacity=solid_capacity["advected"] * ones,
        q_hx_solid=q_hx_solid,
        cond_pack=cond_pack,
        wall_width=wall_width,
        wall_capacity_per_bed=zone_per_bed * hx.rho_t * hx.cp_t * ones,
        oil_width=oil_width,
        oil_capacity_per_bed=zone_per_bed * hx.phi_oil * oil_capacity,
        oil_advection=oil_advection)


THERMAL_ONLY = GasBoundary("thermal_only", "none", rhs=thermal_only_rhs)


COOLING_PURGE = ZoneSpec("cooling_purge", gas_bc=DANCKWERTS, exchanger=True, species=DRY_CO2_N2)

COOLING_THERMAL = ZoneSpec("cooling_thermal", gas_bc=THERMAL_ONLY, exchanger=True,
                           species=DRY_CO2_N2)


def initialize_conditions(params, number_points: int, Tt_prev: jnp.ndarray = None) -> jnp.ndarray:
    """
    Initial state of the cooling without gas: solid at Ts_in, fluid at Tf_in, and the
    exchanger wall at `Tt_prev` or Tf_in.

    Args:
        params (CoolingParams): The zone parameters.
        number_points (int): Number of nodes N.
        Tt_prev (jnp.ndarray): Wall profile [K], (N,), for example the final one of the
            previous cycle; None: uniform at Tf_in.

    Returns:
        jnp.ndarray: The state [Ts, T_hx, Tf], (3N,) [K].
    """
    Ts_in = params.inputs.Ts_in
    Tf_in = params.inputs.Tf_in

    Ts_0 = jnp.ones(number_points) * Ts_in
    Tt_0 = Tt_prev if Tt_prev is not None else jnp.ones(number_points) * Tf_in
    Tf_0 = jnp.ones(number_points) * Tf_in

    return jnp.concatenate([Ts_0, Tt_0, Tf_0])
