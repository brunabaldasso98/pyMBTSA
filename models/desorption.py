"""
Desorption zone.
"""
import logging

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from pyMBTSA.correlations.adsorption import equilibrium_loadings
from pyMBTSA.models.species import DRY_CO2_N2
from pyMBTSA.models.zone_model import (GasBoundary, ZoneSpec, check_species, gas_fractions,
                                       initial_state, vf_closed_end_velocity)
from pyMBTSA.numerics.finite_differences import (cumulative_trapezoid_from_end, grad_central,
                                                 upwind_by_velocity, zero_end_flux,
                                                 zero_gradient_d2C_dz2)
from pyMBTSA.numerics.finite_volumes import closed_end_flux, inlet_flux, outlet_flux
from pyMBTSA.utils.constants import Y_EQ_MAX, Y_EQ_MIN, R


log = logging.getLogger(__name__)


def closed_top_velocity(inp, source, source_bed, Ct, Tg, P, z, dz_w, ead):
    v = -cumulative_trapezoid_from_end(source, z) / Ct
    u = ead * v
    return v, u


def closed_top_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                            dz, dz0, dzL, z, ead, molefrac):
    dC = upwind_by_velocity(Cg, v, dz, "down", spec.gas_upwind)
    dT = upwind_by_velocity(Tg, v, dz, "down", spec.gas_upwind)
    h0, hL = z[1] - z[0], z[-1] - z[-2]
    dC2 = grad_central(zero_end_flux(dC, "z=0"), z)
    cond = grad_central(zero_end_flux(lam * dT, "z=0"), z)
    dC = dC.at[0].set((Cg[1] - Cg[0]) / dz0)
    dC2 = dC2.at[0].set(zero_gradient_d2C_dz2(Cg, h0, "z=0"))
    dC = dC.at[-1].set(0.0)
    dC2 = dC2.at[-1].set(zero_gradient_d2C_dz2(Cg, hL, "z=L"))
    cond = cond.at[0].set(zero_gradient_d2C_dz2(Tg, h0, "z=0", lam[0]))
    dT = dT.at[-1].set(0.0)
    cond = cond.at[-1].set(zero_gradient_d2C_dz2(Tg, hL, "z=L", lam[-1]))
    dCt_dz = upwind_by_velocity(Ct, v, dz, "down", spec.gas_upwind).at[-1].set(0.0)
    if molefrac:
        F = Ct * Dax * upwind_by_velocity(yc, v, dz, "down", spec.gas_upwind)
        disp = grad_central(zero_end_flux(F, "z=0"), z)
        disp = disp.at[0].set(zero_gradient_d2C_dz2(yc, h0, "z=0", Ct[0] * Dax[0]))
        disp = disp.at[-1].set(zero_gradient_d2C_dz2(yc, hL, "z=L", Ct[-1] * Dax[-1]))
    else:
        disp = Dax * dC2
    return dict(dC_dz=dC, dTg_dz=dT, dCt_dz=dCt_dz, disp=disp, cond=cond)


def closed_top_vf_velocity(spec, inp, Tg, Ct, source, zc, zf, vol, dzc, ead, cp_molar, rcp, lim):
    G = jnp.concatenate([-jnp.cumsum((source * vol)[::-1])[::-1], jnp.zeros(1)])
    u_f, sign = vf_closed_end_velocity(spec, G, -1.0, Ct, zc, zf, lim, ead)
    return u_f, sign, None


def closed_top_vf_end_fluxes(inp, u_f, Cg, h, rcp, heat_in):
    z0 = (outlet_flux(u_f[0], Cg[0]), outlet_flux(u_f[0], h[0]),
          outlet_flux(u_f[0], rcp[0]))
    zL = (closed_end_flux(),) * 3
    return z0, zL


CLOSED_TOP = GasBoundary("closed_top", "closed_top",
                         velocity=closed_top_velocity,
                         df_gradients=closed_top_df_gradients,
                         vf_velocity=closed_top_vf_velocity,
                         vf_end_fluxes=closed_top_vf_end_fluxes)


def need_top_gas(inp):
    if inp["Tg_top"] is None:
        raise ValueError("TOP_WITH_SOLID needs Tg_top, the temperature of the gas entering at the top.")


def top_with_solid_velocity(inp, source, source_bed, Ct, Tg, P, z, dz_w, ead):
    v = (-inp["F_top"] / ead - cumulative_trapezoid_from_end(source, z)) / Ct
    u = ead * v
    return v, u


def top_with_solid_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                                dz, dz0, dzL, z, ead, molefrac):
    need_top_gas(inp)
    g = closed_top_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                                dz, dz0, dzL, z, ead, molefrac)
    C_top = inp["P_Pa"] / (R * inp["Tg_top"])
    g["dC_dz"] = g["dC_dz"].at[-1].set((inp["y_top"] * C_top - Cg[-1]) / dzL)
    g["dTg_dz"] = g["dTg_dz"].at[-1].set((inp["Tg_top"] - Tg[-1]) / dzL)
    g["dCt_dz"] = g["dCt_dz"].at[-1].set((C_top - Ct[-1]) / dzL)
    return g


def top_with_solid_vf_velocity(spec, inp, Tg, Ct, source, zc, zf, vol, dzc, ead, cp_molar,
                               rcp, lim):
    need_top_gas(inp)
    N_top = -inp["F_top"]
    G = N_top / ead + jnp.concatenate([-jnp.cumsum((source * vol)[::-1])[::-1], jnp.zeros(1)])
    u_f, sign = vf_closed_end_velocity(spec, G, -1.0, Ct, zc, zf, lim, ead)
    return u_f, sign, (N_top, N_top * cp_molar[-1])


def top_with_solid_vf_end_fluxes(inp, u_f, Cg, h, rcp, heat_in):
    N_top, M_top = heat_in
    z0 = (outlet_flux(u_f[0], Cg[0]), outlet_flux(u_f[0], h[0]),
          outlet_flux(u_f[0], rcp[0]))
    zL = (inlet_flux(N_top, inp["y_top"]), inlet_flux(M_top, inp["Tg_top"]), M_top)
    return z0, zL


TOP_WITH_SOLID = GasBoundary("top_with_solid", "top_with_solid",
                             velocity=top_with_solid_velocity,
                             df_gradients=top_with_solid_df_gradients,
                             vf_velocity=top_with_solid_vf_velocity,
                             vf_end_fluxes=top_with_solid_vf_end_fluxes)


DESORPTION = ZoneSpec("desorption", gas_bc=CLOSED_TOP, exchanger=True, species=DRY_CO2_N2)


def initialize_conditions(params, number_points: int, Tw_prev: jnp.ndarray = None,
                          spec: ZoneSpec = DESORPTION) -> jnp.ndarray:
    """
    Initial state of a zone with gas and exchanger (layout of spec.species).

    Gas: the concentrations handed over by the previous zone (`inputs.Cg_in`) or, when it
    is None, the gas in equilibrium with the incoming solid loading at Ts_in (one explicit
    gas species only). Solid at its inlet loadings and Ts_in. Exchanger wall: `Tw_prev`
    (the final profile of the previous cycle) or, on a cold start, Ts_in. Fluid: uniform at
    its inlet temperature.
    """
    check_species(params, spec)
    sp = spec.species
    Ts0 = params.inputs.Ts_in
    Tg0 = params.inputs.Tg_in
    Tf0 = params.inputs.Tf_in
    P0 = params.inputs.pressure_Pa
    q_in = params.inputs.q_in
    Cg_in = params.inputs.Cg_in

    if Cg_in is not None:
        Cg_0 = [Cg_in[i] for i in range(len(sp.explicit))]
    else:
        if len(sp.explicit) != 1:
            raise ValueError("initial condition: the gas in equilibrium with the solid exists "
                             "with one explicit gas species only; give inputs.Cg_in.")
        log.info("initial condition: no gas handed over by the previous zone; "
                 "gas in equilibrium with the incoming solid")
        k = sp.ads_index(sp.explicit[0])

        def residual(y):
            qe = equilibrium_loadings(Ts0, P0, gas_fractions(sp, [y]), params, q=q_in)[k]
            return float(qe) - float(q_in[k])

        y_eq = brentq(residual, Y_EQ_MIN, Y_EQ_MAX)
        log.debug(f"y eq: {y_eq:.4f}  (q={float(q_in[k]):.4f} mol/kg @ {Ts0:.1f} K)")

        C_total = P0 / (R * Tg0)
        Cg_0 = [C_total * y_eq]

    if Tw_prev is not None:
        Tw_0 = Tw_prev
    else:
        Tw_0 = jnp.ones(number_points) * Ts0

    Tf_0 = jnp.ones(number_points) * Tf0

    return initial_state(spec, number_points, Cg_0, q_in, Tg0, Ts0, Tf_0, Tw_0)
