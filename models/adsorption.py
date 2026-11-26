"""
Adsorption zone.
"""
import logging

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from pyMBTSA.correlations.adsorption import equilibrium_loadings
from pyMBTSA.models.params import AdsorptionParams
from pyMBTSA.models.species import DRY_CO2_N2
from pyMBTSA.models.zone_model import (DANCKWERTS, GasBoundary, ZoneSpec, check_species,
                                       gas_fractions, initial_state, vf_inlet_end_fluxes,
                                       vf_inlet_face_state)
from pyMBTSA.numerics.finite_differences import cumulative_trapezoid, grad_central, upwind_backward
from pyMBTSA.transfer.heat import side_wall_U
from pyMBTSA.utils.constants import Y_EQ_MAX, Y_EQ_SCAN_MIN, Y_EQ_SCAN_POINTS, R


log = logging.getLogger(__name__)

def feed_check(spec):
    """Raises if FEED_INLET cannot be used with `spec` (GasBoundary.check)."""
    if not spec.side_wall:
        raise ValueError("FEED_INLET only exists in the adsorption zone (AdsorptionParams).")
    if spec.scheme == "vf" and (spec.inlet_dirichlet or spec.exchanger):
        raise NotImplementedError("scheme='vf' with FEED_INLET: no inlet_dirichlet, no exchanger.")


def feed_velocity(inp, source, source_bed, Ct, Tg, P, z, dz_w, ead):
    """Superficial velocity u = u_feed·(Tg/Tg_in)·(P_Pa/P) + (∫₀^z source_bed dz')/C_T and
    v = u/ε [m/s] (GasBoundary.velocity)."""
    u_T = inp["u_feed"] * (Tg / inp["Tg_in"]) * (inp["P_Pa"] / P)
    u = u_T + cumulative_trapezoid(source_bed, z) / Ct
    v = u / ead
    return v, u


def feed_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                      dz, dz0, dzL, z, ead, molefrac):
    """DF gas gradients with Robin inlet conditions at z = 0 on the feed state and zero
    flux at z = L (GasBoundary.df_gradients)."""
    Ct_in = inp["P_Pa"] / (R * inp["Tg_in"])
    C_in = inp["P_Pa"] * inp["y_in"] / (R * inp["Tg_in"])
    dC = upwind_backward(Cg, dz)
    dC = dC.at[0].set((u[0] / (ead * Dax[0])) * (Cg[0] - C_in))
    dC = dC.at[-1].set((Cg[-1] - Cg[-2]) / dzL)
    if molefrac:
        dCt = grad_central(Ct, z)
        dy = dC / Ct - (Cg / Ct**2) * dCt
        dy = dy.at[0].set((u[0] / (ead * Dax[0])) * (yc[0] - inp["y_in"]))
        disp = grad_central(Ct * Dax * dy, z).at[-1].set(0.0)
    else:
        disp = Dax * grad_central(dC, z).at[-1].set(0.0)
    dT = upwind_backward(Tg, dz)
    dT = dT.at[0].set((u[0] * cp_molar[0] * Ct_in / (ead * lam[0])) * (Tg[0] - inp["Tg_in"]))
    dT = dT.at[-1].set(0.0)
    cond = grad_central(lam * dT, z).at[-1].set(0.0)
    dCt_dz = upwind_backward(Ct, dz)
    return dict(dC_dz=dC, dTg_dz=dT, dCt_dz=dCt_dz, disp=disp, cond=cond)


def feed_vf_velocity(spec, inp, Tg, Ct, source, zc, zf, vol, dzc, ead, cp_molar, rcp, lim):
    """VF face velocities from the feed velocity and the cumulative source
    (GasBoundary.vf_velocity)."""
    Tg_f, Ct_f, cum_f = vf_inlet_face_state(inp, Tg, source, zc, zf, vol, dzc, ead)
    u_T_f = inp["u_feed"] * (Tg_f / inp["Tg_in"])
    u_f = u_T_f + cum_f / Ct_f
    u_f = u_f.at[0].set(u_T_f[0])
    heat_in = u_f[0] * rcp[0]
    return u_f, u_f[1:-1], heat_in


FEED_INLET = GasBoundary("feed_inlet", "inlet_bottom",
                         check=feed_check,
                         velocity=feed_velocity,
                         df_gradients=feed_df_gradients,
                         vf_velocity=feed_vf_velocity,
                         vf_end_fluxes=vf_inlet_end_fluxes)


ADSORPTION = ZoneSpec("adsorption", gas_bc=DANCKWERTS, exchanger=False, side_wall=side_wall_U,
                      species=DRY_CO2_N2)


def initialize_conditions(params: AdsorptionParams, number_points: int,
                          ic_mode: str = "feed", spec: ZoneSpec = ADSORPTION) -> jnp.ndarray:
    """
    Uniform initial state of the adsorption zone; the solid at its inlet loadings and Ts_in,
    the gas at Tg_in.

    Args:
        params (AdsorptionParams): The zone parameters.
        number_points (int): Number of nodes N.
        ic_mode (str): "feed", the whole bed at the feed composition; "equilibrium", the
            gas in local equilibrium with the solid loading (y with q*(y, P, Ts_in) = q_in
            of the explicit species). "equilibrium" suits dense beds, where the feed state
            gives a very large initial source and an unphysical gas velocity; it needs one
            explicit gas species.
        spec (ZoneSpec): The zone, for the state layout.

    Returns:
        jnp.ndarray: The state in the layout of `spec.species`.

    Raises:
        ValueError: Unknown `ic_mode`, more than one explicit species with "equilibrium",
            or no mole fraction in the isotherm domain gives q* = q_in.
    """
    check_species(params, spec)
    sp = spec.species
    Tg0 = params.inputs.Tg_in
    Ts0 = params.inputs.Ts_in
    P_Pa = params.inputs.pressure_Pa
    q_in = params.inputs.q_in
    y_0 = [params.inputs.y_in[i] for i in range(len(sp.explicit))]

    if ic_mode == "equilibrium":
        if len(sp.explicit) != 1:
            raise ValueError("ic_mode='equilibrium' exists with one explicit gas species only; "
                             "use 'feed'.")
        k = sp.ads_index(sp.explicit[0])
        q_target = float(q_in[k])

        def residual(y):
            qe = equilibrium_loadings(Ts0, P_Pa, gas_fractions(sp, [y]), params, q=q_in)[k]
            return float(qe) - q_target
        ys = np.logspace(np.log10(Y_EQ_SCAN_MIN), np.log10(Y_EQ_MAX), Y_EQ_SCAN_POINTS)
        rs = np.array([residual(v) for v in ys])
        ok = np.isfinite(rs)
        idx = np.where(ok[:-1] & ok[1:] & (rs[:-1] < 0) & (rs[1:] >= 0))[0]
        if idx.size == 0:
            raise ValueError(
                f"equilibrium initial condition: no y_{sp.explicit[0]} gives q* = {q_target} "
                f"mol/kg at {Ts0:.1f} K inside the isotherm domain (finite residual at "
                f"{int(ok.sum())}/{ys.size} points).")
        y_0 = [brentq(residual, ys[idx[0]], ys[idx[0] + 1], xtol=1e-12)]
        log.debug(f"[IC] equilibrium: y = {y_0[0]:.4e}  "
                  f"(q = {q_target:.4f} mol/kg @ {Ts0:.1f} K)")
    elif ic_mode != "feed":
        raise ValueError(f"unknown ic_mode: {ic_mode!r}. Use 'feed' or 'equilibrium'.")

    Cg_0 = [(P_Pa * y) / (R * Tg0) for y in y_0]
    return initial_state(spec, number_points, Cg_0, q_in, Tg0, Ts0)
