"""
Mass transfer in the gas.
"""
import jax.numpy as jnp
from jax import jit

from pyMBTSA.utils.constants import KT_OVER_EAB, OMEGA_D, PA_PER_ATM


KT_OVER_EAB_TAB = jnp.asarray(KT_OVER_EAB)
OMEGA_TAB = jnp.asarray(OMEGA_D)


@jit
def binary_diffusivity(temperature, pressure_Pa, eab_k, comp_dif, sigma_mean):
    """
    Binary molecular diffusivity, Chapman-Enskog [m²/s].

    The collision integral `Omega_D` is interpolated from the tables `KT_OVER_EAB` and
    `OMEGA_D` of `utils.constants`.

    Args:
        temperature (float | jax.Array): Gas temperature [K].
        pressure_Pa (float | jax.Array): Gas pressure [Pa].
        eab_k (float): Cross Lennard-Jones energy parameter [K].
        comp_dif (float): `1/M1 + 1/M2` [mol/kg].
        sigma_mean (float): Mean collision diameter `(sigma1 + sigma2)/2` [Å].

    Returns:
        float | jax.Array: Diffusivity [m²/s].
    """
    kt_eab = temperature / eab_k

    omega  = jnp.interp(kt_eab, KT_OVER_EAB_TAB, OMEGA_TAB)

    pressure_atm = pressure_Pa / PA_PER_ATM

    diffusivity = (
        0.0018583 * jnp.sqrt(temperature**3 * comp_dif * 1e-3)
    ) / (pressure_atm * sigma_mean**2 * omega * 1e4)

    return diffusivity


@jit
def axial_dispersion(Re, Dm, ead, Sc, v_gas, dp):
    """
    Axial dispersion coefficient, Taylor (1953) and Aris (1956) [m²/s].

    The closure used by default, for a high void fraction and laminar flow, with `dp` as the
    channel length.

    ```text
    DL = Dm + v**2 * dp**2 / (192*Dm)
    ```

    Args:
        Re (float | jax.Array): Reynolds number. Not used by this closure [-].
        Dm (float | jax.Array): Molecular diffusivity [m²/s].
        ead (float | jax.Array): Void fraction. Not used by this closure [-].
        Sc (float | jax.Array): Schmidt number. Not used by this closure [-].
        v_gas (float | jax.Array): Gas velocity [m/s].
        dp (float | jax.Array): Channel length [m].

    Returns:
        float | jax.Array: Axial dispersion coefficient [m²/s].
    """
    DL_molecular  = Dm
    DL_convective = (v_gas**2 * dp**2) / (192.0 * Dm)
    return DL_molecular + DL_convective


@jit
def axial_dispersion_wakao(Re, Dm, ead, Sc):
    """
    Axial dispersion coefficient, Wakao & Funazkri (1978) [m²/s].

    The closure of Mondino et al. (2019), Tab. B8.

    ```text
    D_z = (Dm / eps) * (20 + 0.5*Sc*Re)
    ```

    Args:
        Re (float | jax.Array): Reynolds number [-].
        Dm (float | jax.Array): Molecular diffusivity [m²/s].
        ead (float | jax.Array): Bed void fraction [-].
        Sc (float | jax.Array): Schmidt number [-].

    Returns:
        float | jax.Array: Axial dispersion coefficient [m²/s].
    """
    return (Dm / jnp.maximum(ead, 1e-12)) * (20.0 + 0.5 * Sc * Re)
