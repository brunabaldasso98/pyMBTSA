"""
Adsorption equilibrium and heat of adsorption.
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax import jit, lax

from pyMBTSA.correlations import virial_table
from pyMBTSA.utils.constants import (PA_PER_BAR, VIRIAL_CONT_LEVELS, VIRIAL_CONT_START,
                                     VIRIAL_LS_STEPS, VIRIAL_MAX_STEP, VIRIAL_NEWTON_ITERS,
                                     VIRIAL_RESID_TOL, R)


@jit
def adsorption_enthalpy(q, comp_idx, R, params):
    """
    Heat of adsorption with a quadratic loading correction [J/mol].

    The value is negative, since adsorption is exothermic.

    ```text
    dH = -delh + (a1*q + b1*q**2) * R
    ```

    Args:
        q (float | jax.Array): Loading [mol/kg].
        comp_idx (int): Index of the species, in the order of the adsorbing species.
        R (float): Gas constant [J/(mol·K)].
        params (EnthalpyParams): Parameters `delh`, `a1` and `b1` of each species.

    Returns:
        float | jax.Array: Heat of adsorption [J/mol].
    """
    return (
        -params.delh[comp_idx]
        + (params.a1[comp_idx] * q + params.b1[comp_idx] * q**2) * R
    )


def regularized_power(u, n, u_min):
    """
    Power `u**n` with a linear tail below `u_min` [-].

    Below `u_min` the power is replaced by its secant through the origin,
    `u_min**(n - 1) * u`. The regularized Sips isotherm uses it to keep `q*(0) = 0` with a
    finite slope at `u = 0`. Above `u_min` the result equals `u**n`.

    Args:
        u (float | jax.Array): Base [-].
        n (float | jax.Array): Exponent [-].
        u_min (float | jax.Array): Start of the linear tail [-].

    Returns:
        float | jax.Array: Regularized power [-].
    """
    above = u >= u_min
    u_safe = jnp.where(above, u, u_min)
    return jnp.where(above, jnp.power(u_safe, n), jnp.power(u_min, n) * (u / u_min))


SIPS_TARGETS = ("b0", "qm0", "X0", "Q", "n0", "k")


def modifier_factors(iso, q):
    """
    Factors of the isotherm modifiers.

    Each modifier multiplies a parameter of one species by `(1 - f)**m`, with
    `f = q_by/q_sat`. The term `1 - f` is floored at 0. The case `f >= 1` is checked after
    the integration by `modifier_fractions`.

    Args:
        iso (IsothermParams): Isotherm parameters, with the modifiers.
        q (jax.Array): Loadings of the solid, in the order of `iso.adsorbing` [mol/kg].

    Returns:
        dict: `{(species index, parameter): factor}` [-].
    """
    out = {}
    for j, (i, par, by) in enumerate(iso.modifiers):
        g = jnp.maximum(1.0 - q[by] / iso.mod_q_sat[j], 0.0) ** iso.mod_exp[j]
        out[(i, par)] = out[(i, par)] * g if (i, par) in out else g
    return out


def modifier_fractions(iso, q):
    """
    Fraction `f = q_by/q_sat` of each modifier [-].

    Args:
        iso (IsothermParams): Isotherm parameters, with the modifiers.
        q (jax.Array): Loadings of the solid, shape `(n_ads, ...)` [mol/kg].

    Returns:
        list: One fraction per modifier, in the order of `iso.modifiers` [-].
    """
    return [q[by] / iso.mod_q_sat[j] for j, (_, _, by) in enumerate(iso.modifiers)]


@partial(jit, static_argnames=('regularize',))
def adsorption_isotherms(T, P_Pa, y_gas, iso, u_min=None, regularize=False, q=None):
    """
    Equilibrium loadings by the Sips isotherms, with temperature-dependent parameters [mol/kg].

    ```text
    b   = b0 * exp(Q/R * (1/T - 1/T0))
    qm  = qm0 * exp(X0 * (1 - T/T0))
    n   = n0 + k * (1 - T0/T)
    u_i = b_i * y_i * P,   P in bar
    q_i = qm_i * u_i**n_i / (1 + sum over j in competes(i) of u_j**n_j)
    ```

    With `competes(i) = (i,)` the isotherm is the pure Sips. When every species of the dry
    binary competes, it is the extended Sips. A modifier multiplies a parameter of a species
    by `(1 - q_by/q_sat)**m`, where `q_by` is the loading of the solid.

    Args:
        T (float | jax.Array): Solid temperature [K].
        P_Pa (float | jax.Array): Total pressure [Pa].
        y_gas (jax.Array): Mole fractions of every gas species, in the order of `Species.gas` [-].
        iso (IsothermParams): Parameters `b0` [1/bar], `Q` [J/mol], `qm0` [mol/kg], `X0`,
            `n0`, `k` and `T0` [K].
        u_min (jax.Array | None): Regularization threshold of each adsorbing species, in
            terms of `u = b*y*P`. Required when `regularize` is True [-].
        regularize (bool): Replaces `u**n` below `u_min` by its secant through the origin,
            which removes the infinite slope of `dq*/dC` at `C = 0`. The "vf" scheme uses it.
        q (jax.Array | None): Loadings of the solid [mol/kg]. Required only with modifiers.

    Returns:
        tuple: Equilibrium loading of each species, in the order of `iso.adsorbing` [mol/kg].

    Raises:
        ValueError: The isotherm has modifiers and `q` is None.
    """
    P_bar = P_Pa / PA_PER_BAR
    if iso.modifiers and q is None:
        raise ValueError("isotherm with modifiers: the loadings q of the solid are needed")
    mod = modifier_factors(iso, q) if iso.modifiers else {}

    def par(name, i):
        v = getattr(iso, name)[i]
        return v * mod[(i, name)] if (i, name) in mod else v

    pot, qm = [], []
    for i, g in enumerate(iso.gas_index):
        T0 = iso.T0 if jnp.ndim(iso.T0) == 0 else iso.T0[i]
        b = par("b0", i) * jnp.exp((par("Q", i) / R) * (1.0 / T - 1.0 / T0))
        qm.append(par("qm0", i) * jnp.exp(par("X0", i) * (1.0 - T / T0)))
        n = par("n0", i) + par("k", i) * (1.0 - T0 / T)
        base = jnp.maximum(b * y_gas[g] * P_bar, 1e-12)
        pot.append(regularized_power(base, n, u_min[i]) if regularize else base ** n)

    qe = []
    for i, comp in enumerate(iso.competes):
        factor = 1.0 + pot[comp[0]]
        for j in comp[1:]:
            factor = factor + pot[j]
        qe.append((qm[i] * pot[i]) / jnp.maximum(factor, 1e-12))
    return tuple(qe)


def heat_of_adsorption(q, comp_idx, params):
    """
    Heat of adsorption of one species, by the isotherm of the zone [J/mol].

    The value is negative, since adsorption is exothermic.

    | `params.isotherm_mode` | Heat of adsorption |
    |---|---|
    | `sips` | `adsorption_enthalpy`, dependent on the loading |
    | `virial`, `virial_tab` | constant `-delh` of the Virial parameters, the zero-coverage value, as in Mondino et al. (2019, 2022) |

    A loading-dependent value consistent with the Virial fit is given by
    `virial_isosteric_heat`.

    Args:
        q (float | jax.Array): Loading [mol/kg].
        comp_idx (int): Index of the species, in the order of the adsorbing species.
        params (AdsorptionParams | DesorptionParams): Parameters of the zone.

    Returns:
        float | jax.Array: Heat of adsorption [J/mol].

    Raises:
        ValueError: The Virial mode has no Virial parameters, or `isotherm_mode` is unknown.
    """
    if params.isotherm_mode in ("virial", "virial_tab"):
        if params.virial is None:
            raise ValueError("the virial modes need params.virial "
                             "(the tabulated mode takes delh from it).")
        return jnp.ones_like(jnp.asarray(q)) * (-params.virial.delh[comp_idx])

    if params.isotherm_mode != "sips":
        raise ValueError(f"unknown isotherm_mode: {params.isotherm_mode!r}")

    return adsorption_enthalpy(q, comp_idx, R, params.enthalpy)


def equilibrium_loadings(Ts, P_Pa, y_gas, params, u_min=None, regularize=False, q=None):
    """
    Equilibrium loadings by the isotherm of the zone [mol/kg].

    | `params.isotherm_mode` | Isotherm |
    |---|---|
    | `sips` | `adsorption_isotherms` |
    | `virial` | `virial_isotherms`, exact Newton solver, slow to compile inside the integrator |
    | `virial_tab` | `virial_table.virial_from_table`, precomputed table |

    The Virial modes are for the CO₂/N₂ binary. `u_min` and `regularize` apply only to Sips.

    Args:
        Ts (float | jax.Array): Solid temperature [K].
        P_Pa (float | jax.Array): Total pressure [Pa].
        y_gas (jax.Array): Mole fractions of every gas species [-].
        params (AdsorptionParams | DesorptionParams): Parameters of the zone.
        u_min (jax.Array | None): Regularization threshold of the Sips isotherm [-].
        regularize (bool): Regularizes the Sips isotherm at low pressure.
        q (jax.Array | None): Loadings of the solid, for the modifiers of the Sips isotherm
            [mol/kg].

    Returns:
        tuple: Equilibrium loading of each adsorbing species [mol/kg].

    Raises:
        ValueError: The chosen mode has no parameters, or `isotherm_mode` is unknown.
    """
    if params.isotherm_mode in ("virial", "virial_tab"):
        if params.isotherm_mode == "virial_tab":
            if params.virial_tab is None:
                raise ValueError(
                    "isotherm_mode='virial_tab' needs params.virial_tab "
                    "(see correlations.virial_table.build_virial_table)."
                )
            return tuple(virial_table.virial_from_table(Ts, P_Pa, y_gas, params.virial_tab))
        if params.virial is None:
            raise ValueError(
                "isotherm_mode='virial' needs params.virial "
                "(see properties.sorbent.load_material)."
            )
        return tuple(virial_isotherms(Ts, P_Pa, y_gas, params.virial))

    if params.isotherm_mode != "sips":
        raise ValueError(f"unknown isotherm_mode: {params.isotherm_mode!r}. "
                         "Use 'sips', 'virial' or 'virial_tab'.")

    return adsorption_isotherms(Ts, P_Pa, y_gas, params.isotherms, u_min, regularize, q)


def virial_coefficients(Ts, vp):
    """
    Virial coefficients and Henry constant at the solid temperature.

    ```text
    A   = A0 + A1/Ts
    B   = B0 + B1/Ts
    C   = C0 + C1/Ts
    K_H = KH_inf * exp(delh / (R*Ts))
    ```

    Args:
        Ts (float | jax.Array): Solid temperature [K].
        vp (VirialParams): Virial parameters.

    Returns:
        tuple: `(A, B, C, K_H)`, each of shape `(2,)`, in kg/mol, kg²/mol², kg³/mol³ and
            mol/(kg·bar).
    """
    A = vp.A0 + vp.A1 / Ts
    B = vp.B0 + vp.B1 / Ts
    C = vp.C0 + vp.C1 / Ts
    K_H = vp.KH_inf * jnp.exp(vp.delh / (R * Ts))
    return A, B, C, K_H


def virial_theta(q, A, B, C):
    """
    Exponent `theta_i` of the multicomponent Virial isotherm [-].

    ```text
    S     = sum of q
    theta = (A*S + sum(A*q))/2 + (B*S**2 + 2*S*sum(B*q))/3 + (C*S**3 + 3*S**2*sum(C*q))/4
    ```

    Args:
        q (jax.Array): Loadings [mol/kg].
        A (jax.Array): First Virial coefficient [kg/mol].
        B (jax.Array): Second Virial coefficient [kg²/mol²].
        C (jax.Array): Third Virial coefficient [kg³/mol³].

    Returns:
        jax.Array: Exponent of each species [-].
    """
    S   = jnp.sum(q)
    S_A = jnp.sum(A * q)
    S_B = jnp.sum(B * q)
    S_C = jnp.sum(C * q)
    return (0.5 * (A * S + S_A)
            + (B * S**2 + 2.0 * S * S_B) / 3.0
            + 0.25 * (C * S**3 + 3.0 * S**2 * S_C))


def virial_pressures(q, Ts, vp):
    """
    Equilibrium partial pressures for given loadings, by the Virial isotherm [bar].

    ```text
    P_i = q_i / K_H,i * exp(theta_i)
    ```

    Args:
        q (jax.Array): Loadings [mol/kg].
        Ts (float | jax.Array): Solid temperature [K].
        vp (VirialParams): Virial parameters.

    Returns:
        jax.Array: Partial pressure of each species [bar].
    """
    A, B, C, K_H = virial_coefficients(Ts, vp)
    q_safe = jnp.maximum(q, 1e-30)
    return (q_safe / K_H) * jnp.exp(virial_theta(q_safe, A, B, C))


def virial_stable(J):
    """
    Stability test of the Virial isotherm on the log-space Jacobian.

    The branch is stable when both diagonal terms of `J = d ln P / d ln q` and its
    determinant are positive.

    Args:
        J (jax.Array): Jacobian `d ln P / d ln q`, shape `(2, 2)` [-].

    Returns:
        jax.Array: True on the stable branch.
    """
    det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    return (J[0, 0] > 0) & (J[1, 1] > 0) & (det > 0)


def virial_residual(u, ln_KP, A, B, C):
    """
    Residual of the Virial isotherm in log space, with `u = ln q` [-].

    ```text
    g_i = u_i + theta_i - ln(K_H,i * P_i)
    ```

    Args:
        u (jax.Array): Logarithm of the loadings, `ln q`.
        ln_KP (jax.Array): `ln(K_H,i * P_i)` of each species.
        A (jax.Array): First Virial coefficient [kg/mol].
        B (jax.Array): Second Virial coefficient [kg²/mol²].
        C (jax.Array): Third Virial coefficient [kg³/mol³].

    Returns:
        jax.Array: Residual of each species [-].
    """
    return u + virial_theta(jnp.exp(u), A, B, C) - ln_KP


def _newton_du(u, ln_KP, A, B, C):
    """Newton step of `virial_residual`, by the explicit 2x2 inverse."""
    g = virial_residual(u, ln_KP, A, B, C)
    J = jax.jacfwd(virial_residual)(u, ln_KP, A, B, C)
    det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    det = jnp.where(jnp.abs(det) < 1e-30, 1e-30, det)
    return jnp.array([(J[1, 1] * g[0] - J[0, 1] * g[1]) / det,
                      (J[0, 0] * g[1] - J[1, 0] * g[0]) / det])


def virial_solve_loadings(P_bar_i, Ts, vp):
    """
    Equilibrium loadings on the physical branch of the Virial isotherm [mol/kg].

    The solver is a damped Newton method in log space, continued in pressure from
    `VIRIAL_CONT_START * P` up to `P`, with the step capped at `VIRIAL_MAX_STEP`. The result
    is NaN where the physical branch has no root.

    The function is differentiable. The iterations run under `stop_gradient`, and one final
    Newton step carries the exact implicit derivative.

    Args:
        P_bar_i (jax.Array): Partial pressure of each species [bar].
        Ts (float | jax.Array): Solid temperature [K].
        vp (VirialParams): Virial parameters.

    Returns:
        jax.Array: Equilibrium loading of each species [mol/kg].
    """
    A, B, C, K_H = virial_coefficients(Ts, vp)
    P_safe = jnp.maximum(P_bar_i, 1e-30)
    ln_KP  = jnp.log(K_H * P_safe)

    ts = 0.5 ** jnp.arange(VIRIAL_LS_STEPS)
    ln_s = jnp.linspace(jnp.log(VIRIAL_CONT_START), 0.0, VIRIAL_CONT_LEVELS)

    def level(u_, ls):
        target = ln_KP + ls

        def newton_step(u):
            du = _newton_du(u, target, A, B, C)
            du = du * jnp.minimum(1.0, VIRIAL_MAX_STEP / (jnp.max(jnp.abs(du)) + 1e-300))
            cand  = u[None, :] - ts[:, None] * du[None, :]
            norms = jax.vmap(
                lambda c: jnp.sum(virial_residual(c, target, A, B, C) ** 2)
            )(cand)
            return cand[jnp.argmin(norms)]

        def cond(carry):
            it, u = carry
            g = virial_residual(u, target, A, B, C)
            return (it < VIRIAL_NEWTON_ITERS) & (jnp.max(jnp.abs(g)) > VIRIAL_RESID_TOL)

        _, u_ = lax.while_loop(cond, lambda c: (c[0] + 1, newton_step(c[1])), (0, u_))
        return u_, None

    u, _ = lax.stop_gradient(lax.scan(level, ln_KP + ln_s[0], ln_s))
    u = u - _newton_du(u, ln_KP, A, B, C)

    resid = virial_residual(u, ln_KP, A, B, C)
    J = jax.jacfwd(virial_residual)(u, ln_KP, A, B, C)
    ok = (jnp.max(jnp.abs(resid)) < VIRIAL_RESID_TOL) & virial_stable(J)
    return jnp.where(ok, jnp.exp(u), jnp.nan)


@jit
def virial_isotherms(Ts, P_Pa, y_gas, vp):
    """
    Equilibrium loadings by the multicomponent Virial isotherm [mol/kg].

    Args:
        Ts (float | jax.Array): Solid temperature [K].
        P_Pa (float | jax.Array): Total pressure [Pa].
        y_gas (jax.Array): Mole fractions `[y_CO2, y_N2]` [-].
        vp (VirialParams): Virial parameters.

    Returns:
        tuple: `(qe_0, qe_1)`, loadings of CO₂ and N₂ [mol/kg].
    """
    P_i = jnp.asarray(y_gas) * (P_Pa / PA_PER_BAR)
    q   = virial_solve_loadings(P_i, Ts, vp)
    return q[0], q[1]


@jit
def virial_dq_dP(Ts, P_Pa, y_gas, vp):
    """
    Local slope `dq*_i/dp_i` of the Virial isotherm [mol/(kg·bar)].

    The slope comes from automatic differentiation of the solver. Only the diagonal of the
    Jacobian is returned.

    Args:
        Ts (float | jax.Array): Solid temperature [K].
        P_Pa (float | jax.Array): Total pressure [Pa].
        y_gas (jax.Array): Mole fractions `[y_CO2, y_N2]` [-].
        vp (VirialParams): Virial parameters.

    Returns:
        jax.Array: Slope of each species, shape `(2,)` [mol/(kg·bar)].
    """
    p_i = jnp.asarray(y_gas) * (P_Pa / PA_PER_BAR)
    J = jax.jacfwd(lambda pp: virial_solve_loadings(pp, Ts, vp))(p_i)
    return jnp.array([J[0, 0], J[1, 1]])


@jit
def virial_isosteric_heat(q, vp):
    """
    Isosteric heat consistent with the Virial fit, dependent on the loading [J/mol].

    The value is negative and follows from Clausius-Clapeyron.

    ```text
    dH_iso,i = R * (d ln P_i / d(1/T))_q
             = -delh_i + R*[(A1_i*S + S_A1)/2 + (B1_i*S**2 + 2*S*S_B1)/3
                            + (C1_i*S**3 + 3*S**2*S_C1)/4]
    ```

    The value tends to `-delh_i` at `q = 0`. The model does not use it; the heat of
    adsorption of the model is `heat_of_adsorption`.

    Args:
        q (jax.Array): Loadings [mol/kg].
        vp (VirialParams): Virial parameters.

    Returns:
        jax.Array: Isosteric heat of each species [J/mol].
    """
    S     = jnp.sum(q)
    S_A1  = jnp.sum(vp.A1 * q)
    S_B1  = jnp.sum(vp.B1 * q)
    S_C1  = jnp.sum(vp.C1 * q)
    correction = (0.5 * (vp.A1 * S + S_A1)
                + (vp.B1 * S**2 + 2.0 * S * S_B1) / 3.0
                + 0.25 * (vp.C1 * S**3 + 3.0 * S**2 * S_C1))
    return -vp.delh + R * correction


def virial_dq_dC(q, Ts, vp, h=1e-4):
    """
    Local slope `dq*/dC` of the Virial isotherm, per species [m³/kg].

    The slope comes from central differences of `virial_pressures`. It is the tangent of the
    isotherm, not the secant `q/C`. The series-resistance LDF
    `transfer/mass.ldf_coefficient_lumped` uses it.

    Args:
        q (jax.Array): Loadings [mol/kg].
        Ts (float | jax.Array): Solid temperature [K].
        vp (VirialParams): Virial parameters.
        h (float): Step of the central differences [mol/kg].

    Returns:
        jax.Array: Slope of each species [m³/kg].
    """
    qs = jnp.maximum(q, 1e-6)
    p_plus  = virial_pressures(qs + h, Ts, vp)
    p_minus = virial_pressures(jnp.maximum(qs - h, 1e-9), Ts, vp)
    dp_dq = (p_plus - p_minus) / (2.0 * h)
    dC_dq = dp_dq * PA_PER_BAR / (R * Ts)
    return 1.0 / jnp.maximum(dC_dq, 1e-30)
