"""
Linear driving force (LDF) mass transfer coefficients [1/s], one per adsorbing species.
"""
import jax.numpy as jnp
from jax import jit

from pyMBTSA.utils.constants import COEF_FLOOR, M_CO2, M_N2, R


@jit
def ldf_coefficient(Tg_i, kinetics):
    """
    Empirical LDF coefficient, linear in the gas temperature [1/s].

    ```text
    k = K0 + dK_dT*Tg
    ```

    Args:
        Tg_i (float | jax.Array): Gas temperature [K].
        kinetics (EmpiricalKineticParams): `K0` [1/s] and `dK_dT` [1/(s·K)] per species.

    Returns:
        jax.Array: LDF coefficient of each species [1/s].
    """
    return kinetics.dK_dT * Tg_i + kinetics.K0


@jit
def ldf_coefficient_arrhenius(Tg_i, kinetics):
    """
    Micropore LDF coefficient, Arrhenius [1/s].

    Mondino et al. (2019), Tab. B8; Mondino (2022), PhD thesis, Eq. 2.22.

    ```text
    k = 15 * (Dc0/rc**2) * exp(-Ea/(R*T))
    ```

    Args:
        Tg_i (float | jax.Array): Gas temperature [K].
        kinetics (KineticParams): `Dc0_rc2` [1/s], without the factor 15, and `Ea` [J/mol]
            per species.

    Returns:
        jax.Array: LDF coefficient of each species [1/s].
    """
    return 15.0 * kinetics.Dc0_rc2 * jnp.exp(-kinetics.Ea / (R * Tg_i))


def ldf_coefficient_lumped(Tg_i, dq_dC_i, Dm_i, rhog_i, mug_i, Sc_i,
                           particle, kinetics, u_sup, r_pore, MW=None):
    """
    LDF coefficient with film, macropore and micropore resistances in series [1/s].

    Mondino et al. (2019), Appendix B and Tab. B8:

    ```text
    1/k = rp**2*(eps_p + rho_p*dq*/dC) / (15*eps_p*Dp)      macropore
        + 1 / (15*(Dc0/rc**2)*exp(-Ea/(R*T)))               micropore
        + rp*(eps_p + rho_p*dq*/dC) / (3*kf)                film

    Dp = (1/tau) * (1/Dm + 1/Dk)**-1                        Yang (1987)
    Dk = (2/3) * r_pore * sqrt(8*R*T/(pi*M))                Ruthven (1984)
    kf = Sh*Dm/dp,   Sh = 2 + 1.1*Re**0.6*Sc**(1/3)
    ```

    The arrays are ordered as the adsorbing species.

    Args:
        Tg_i (float | jax.Array): Gas temperature [K].
        dq_dC_i (jax.Array): Local slope of the isotherm, the tangent and not the secant,
            one per adsorbing species [m³/kg].
        Dm_i (jax.Array): Molecular diffusivity, one per adsorbing species [m²/s].
        rhog_i (float | jax.Array): Gas density [kg/m³].
        mug_i (float | jax.Array): Gas viscosity [Pa·s].
        Sc_i (jax.Array): Schmidt number [-].
        particle (ParticleParams): `dp`, `eps_p`, `tortuosity` and `rhos`.
        kinetics (KineticParams): Micropore parameters.
        u_sup (float | jax.Array): Superficial gas velocity, for the film Reynolds number [m/s].
        r_pore (float): Macropore radius, `pore_radius_m` of the material [m].
        MW (jax.Array): Molar mass of each adsorbing species [kg/mol]. Default: CO₂ and N₂.

    Returns:
        jax.Array: LDF coefficient of each species [1/s].
    """
    MW = jnp.array([M_CO2, M_N2]) if MW is None else jnp.asarray(MW)
    dp = particle.dp
    rp = 0.5 * dp
    eps_p = particle.eps_p
    tau = particle.tortuosity
    rho_p = particle.rhos

    Dk = (2.0 / 3.0) * r_pore * jnp.sqrt(8.0 * R * Tg_i / (jnp.pi * MW))
    Dp = 1.0 / (tau * (1.0 / jnp.maximum(Dk, COEF_FLOOR) + 1.0 / jnp.maximum(Dm_i, COEF_FLOOR)))

    accumulation = eps_p + rho_p * dq_dC_i

    res_macro = rp**2 * accumulation / (15.0 * eps_p * jnp.maximum(Dp, COEF_FLOOR))

    res_micro = 1.0 / jnp.maximum(ldf_coefficient_arrhenius(Tg_i, kinetics), COEF_FLOOR)

    Re = jnp.abs(rhog_i) * jnp.abs(u_sup) * dp / jnp.maximum(mug_i, COEF_FLOOR)
    Sh = 2.0 + 1.1 * Re**0.6 * Sc_i**(1.0 / 3.0)
    kf = Sh * Dm_i / dp
    res_film = rp * accumulation / (3.0 * jnp.maximum(kf, COEF_FLOOR))

    return 1.0 / (res_macro + res_micro + res_film)
