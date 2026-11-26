"""
Preheating zone.
"""
import jax.numpy as jnp

from pyMBTSA.models.desorption import initialize_conditions
from pyMBTSA.models.species import DRY_CO2_N2
from pyMBTSA.models.zone_model import GasBoundary, ZoneSpec, vf_closed_end_velocity
from pyMBTSA.numerics.finite_differences import (cumulative_trapezoid, grad_central,
                                                 upwind_by_velocity, zero_end_flux,
                                                 zero_gradient_d2C_dz2)
from pyMBTSA.numerics.finite_volumes import closed_end_flux, outlet_flux


def closed_bottom_velocity(inp, source, source_bed, Ct, Tg, P, z, dz_w, ead):
    """v = (∫₀^z source dz')/C_T and u = ε·v [m/s] (GasBoundary.velocity)."""
    v = cumulative_trapezoid(source, z) / Ct
    u = ead * v
    return v, u


def closed_bottom_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                               dz, dz0, dzL, z, ead, molefrac):
    """DF gas gradients, upwind by the local velocity; zero gradient at z = 0 and z = L
    (GasBoundary.df_gradients)."""
    dC = upwind_by_velocity(Cg, v, dz, "up", spec.gas_upwind)
    dT = upwind_by_velocity(Tg, v, dz, "up", spec.gas_upwind)
    h0, hL = z[1] - z[0], z[-1] - z[-2]
    dC2 = grad_central(zero_end_flux(dC, "z=L"), z)
    cond = grad_central(zero_end_flux(lam * dT, "z=L"), z)
    dC = dC.at[-1].set((Cg[-1] - Cg[-2]) / dzL)
    dC2 = dC2.at[-1].set(zero_gradient_d2C_dz2(Cg, hL, "z=L"))
    dC = dC.at[0].set(0.0)
    dC2 = dC2.at[0].set(zero_gradient_d2C_dz2(Cg, h0, "z=0"))
    cond = cond.at[-1].set(zero_gradient_d2C_dz2(Tg, hL, "z=L", lam[-1]))
    dT = dT.at[0].set(0.0)
    cond = cond.at[0].set(zero_gradient_d2C_dz2(Tg, h0, "z=0", lam[0]))
    dCt_dz = upwind_by_velocity(Ct, v, dz, "up", spec.gas_upwind).at[0].set(0.0)
    if molefrac:
        F = Ct * Dax * upwind_by_velocity(yc, v, dz, "up", spec.gas_upwind)
        disp = grad_central(zero_end_flux(F, "z=L"), z)
        disp = disp.at[0].set(zero_gradient_d2C_dz2(yc, h0, "z=0", Ct[0] * Dax[0]))
        disp = disp.at[-1].set(zero_gradient_d2C_dz2(yc, hL, "z=L", Ct[-1] * Dax[-1]))
    else:
        disp = Dax * dC2
    return dict(dC_dz=dC, dTg_dz=dT, dCt_dz=dCt_dz, disp=disp, cond=cond)


def closed_bottom_vf_velocity(spec, inp, Tg, Ct, source, zc, zf, vol, dzc, ead, cp_molar, rcp, lim):
    """VF face velocities with G = 0 at z = 0 (GasBoundary.vf_velocity)."""
    G = jnp.concatenate([jnp.zeros(1), jnp.cumsum(source * vol)])
    u_f, sign = vf_closed_end_velocity(spec, G, 1.0, Ct, zc, zf, lim, ead)
    return u_f, sign, None


def closed_bottom_vf_end_fluxes(inp, u_f, Cg, h, rcp, heat_in):
    """Zero flux at z = 0, outlet flux at z = L (GasBoundary.vf_end_fluxes)."""
    z0 = (closed_end_flux(),) * 3
    zL = (outlet_flux(u_f[-1], Cg[-1]), outlet_flux(u_f[-1], h[-1]),
          outlet_flux(u_f[-1], rcp[-1]))
    return z0, zL


CLOSED_BOTTOM = GasBoundary("closed_bottom", "closed_bottom",
                            velocity=closed_bottom_velocity,
                            df_gradients=closed_bottom_df_gradients,
                            vf_velocity=closed_bottom_vf_velocity,
                            vf_end_fluxes=closed_bottom_vf_end_fluxes)


def bottom_with_solid_velocity(inp, source, source_bed, Ct, Tg, P, z, dz_w, ead):
    """v = (v_s·C_T(0) + ∫₀^z source dz')/C_T and u = ε·v [m/s] (GasBoundary.velocity)."""
    v = (inp["vs"] * Ct[0] + cumulative_trapezoid(source, z)) / Ct
    u = ead * v
    return v, u


def bottom_with_solid_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                                   dz, dz0, dzL, z, ead, molefrac):
    """The CLOSED_BOTTOM gradients with a one-sided difference at the open node z = 0
    (GasBoundary.df_gradients)."""
    g = closed_bottom_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                                   dz, dz0, dzL, z, ead, molefrac)
    g["dC_dz"] = g["dC_dz"].at[0].set((Cg[1] - Cg[0]) / dz0)
    g["dTg_dz"] = g["dTg_dz"].at[0].set((Tg[1] - Tg[0]) / dz0)
    g["dCt_dz"] = g["dCt_dz"].at[0].set((Ct[1] - Ct[0]) / dz0)
    return g


def bottom_with_solid_vf_velocity(spec, inp, Tg, Ct, source, zc, zf, vol, dzc, ead, cp_molar,
                                  rcp, lim):
    """VF face velocities with G = v_s·C_T(0) at z = 0 (GasBoundary.vf_velocity)."""
    G = inp["vs"] * Ct[0] + jnp.concatenate([jnp.zeros(1), jnp.cumsum(source * vol)])
    u_f, sign = vf_closed_end_velocity(spec, G, 1.0, Ct, zc, zf, lim, ead)
    return u_f, sign, None


def bottom_with_solid_vf_end_fluxes(inp, u_f, Cg, h, rcp, heat_in):
    """Outlet fluxes at both ends (GasBoundary.vf_end_fluxes)."""
    z0 = (outlet_flux(u_f[0], Cg[0]), outlet_flux(u_f[0], h[0]),
          outlet_flux(u_f[0], rcp[0]))
    zL = (outlet_flux(u_f[-1], Cg[-1]), outlet_flux(u_f[-1], h[-1]),
          outlet_flux(u_f[-1], rcp[-1]))
    return z0, zL


BOTTOM_WITH_SOLID = GasBoundary("bottom_with_solid", "bottom_with_solid",
                                velocity=bottom_with_solid_velocity,
                                df_gradients=bottom_with_solid_df_gradients,
                                vf_velocity=bottom_with_solid_vf_velocity,
                                vf_end_fluxes=bottom_with_solid_vf_end_fluxes)


PREHEATING = ZoneSpec("preheating", gas_bc=CLOSED_BOTTOM, exchanger=True, species=DRY_CO2_N2)
