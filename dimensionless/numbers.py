"""Dimensionless numbers of the gas and the moving solid."""
import jax.numpy as jnp
from jax import jit

from pyMBTSA.utils.constants import EPS


@jit
def reynolds(rho, v, L, mu):
    """
    Reynolds number, `Re = rho*v*L/mu` [-].

    Args:
        rho (float | jax.Array): Density [kg/m³].
        v (float | jax.Array): Velocity [m/s].
        L (float | jax.Array): Characteristic length [m].
        mu (float | jax.Array): Dynamic viscosity [Pa·s].

    Returns:
        float | jax.Array: Reynolds number [-].
    """
    mu = jnp.maximum(mu, EPS)
    return rho * v * L / mu


@jit
def prandtl(cp, mu, k):
    """
    Prandtl number, `Pr = cp*mu/k` [-].

    Args:
        cp (float | jax.Array): Specific heat [J/(kg·K)].
        mu (float | jax.Array): Dynamic viscosity [Pa·s].
        k (float | jax.Array): Thermal conductivity [W/(m·K)].

    Returns:
        float | jax.Array: Prandtl number [-].
    """
    k = jnp.maximum(k, EPS)
    return cp * mu / k


@jit
def schmidt(mu, rho, D):
    """
    Schmidt number, `Sc = mu/(rho*D)` [-].

    Args:
        mu (float | jax.Array): Dynamic viscosity [Pa·s].
        rho (float | jax.Array): Density [kg/m³].
        D (float | jax.Array): Molecular diffusivity [m²/s].

    Returns:
        float | jax.Array: Schmidt number [-].
    """
    D   = jnp.maximum(D,   EPS)
    rho = jnp.maximum(rho, EPS)
    return mu / (rho * D)


@jit
def peclet(Re, Pr_or_Sc):
    """
    Péclet number of the gas, `Pe = Re*Pr` (heat) or `Re*Sc` (mass) [-].

    Args:
        Re (float | jax.Array): Reynolds number [-].
        Pr_or_Sc (float | jax.Array): Prandtl or Schmidt number [-].

    Returns:
        float | jax.Array: Péclet number [-].
    """
    return Re * Pr_or_Sc


def peclet_solid(rho_b, cp_s, vs, L, k_g):
    """
    Thermal Péclet number of the moving solid, Mondino et al. (2022), Eq. 10 [-].

    ```text
    Pe = rho_b * cp_s * abs(v_s) * L / k_g
    ```

    Unlike `peclet`, density, heat capacity and velocity are those of the solid bed; only
    `k_g` is of the gas.

    Args:
        rho_b (float | jax.Array): Bulk density [kg/m³].
        cp_s (float | jax.Array): Sorbent heat capacity [J/(kg·K)].
        vs (float | jax.Array): Solid velocity [m/s].
        L (float): Characteristic length, the tube side [m].
        k_g (float | jax.Array): Gas thermal conductivity [W/(m·K)].

    Returns:
        float | jax.Array: Péclet number [-].
    """
    return rho_b * cp_s * abs(vs) * L / k_g


@jit
def sherwood_from_jfactor(j, Re, Sc):
    """
    Sherwood number from the Colburn j-factor, `Sh = j*Re*Sc**(1/3)` [-].

    Args:
        j (float | jax.Array): Colburn j-factor for mass transfer [-].
        Re (float | jax.Array): Reynolds number [-].
        Sc (float | jax.Array): Schmidt number [-].

    Returns:
        float | jax.Array: Sherwood number [-].
    """
    return j * Re * (Sc ** (1.0 / 3.0))
