"""
Pressure drop in the bed.
"""

import jax.numpy as jnp


def ergun_gradient(u_s, rho_g, mu_g, eps, dp):
    """
    Pressure gradient by the Ergun equation, with sign [Pa/m].

    ```text
    dP/dz = -[150*mu*(1 - eps)**2/(eps**3*dp**2)*u + 1.75*rho*(1 - eps)/(eps**3*dp)*u*abs(u)]
    ```

    Args:
        u_s (jax.Array): Superficial gas velocity at each node, positive along `+z` [m/s].
        rho_g (jax.Array): Gas density at each node [kg/m³].
        mu_g (jax.Array): Gas viscosity at each node [Pa·s].
        eps (float): Bed void fraction [-].
        dp (float): Particle diameter [m].

    Returns:
        jax.Array: Pressure gradient at each node [Pa/m].
    """
    viscous  = 150.0 * mu_g * (1.0 - eps) ** 2 * u_s / (eps ** 3 * dp ** 2)
    inertial = 1.75 * rho_g * (1.0 - eps) * u_s * jnp.abs(u_s) / (eps ** 3 * dp)
    return -(viscous + inertial)


def energies2017_gradient(u_s, rho_g, rho_p, a_E=0.2):
    """
    Pressure gradient by Mondino et al., Energies 10 (2017) 745, Eq. A8 [Pa/m].

    ```text
    dP/dz = -(rho_p - rho_g) * a_E * u
    ```

    Args:
        u_s (jax.Array): Superficial gas velocity at each node, positive along `+z` [m/s].
        rho_g (jax.Array): Gas density at each node [kg/m³].
        rho_p (float): Particle density [kg/m³].
        a_E (float): Coefficient of the closure [1/s].

    Returns:
        jax.Array: Pressure gradient at each node [Pa/m].
    """
    return -(rho_p - rho_g) * a_E * u_s


def pressure_profile(grad, z, P_bc, bc="bottom"):
    """
    Pressure profile from the pressure gradient [Pa].

    The gradient is integrated by the trapezoidal rule from the end where the pressure is
    known, which is the gas outlet.

    Args:
        grad (jax.Array): Pressure gradient at each node, with sign [Pa/m].
        z (jax.Array): Coordinates of the nodes [m].
        P_bc (float): Pressure at the known end [Pa].
        bc (str): `bottom`, with the pressure known at `z = 0`, or `top`, at `z = L`.

    Returns:
        jax.Array: Pressure at each node [Pa].

    Raises:
        ValueError: `bc` is neither `bottom` nor `top`.
    """
    dz   = jnp.diff(z)
    incr = 0.5 * (grad[:-1] + grad[1:]) * dz
    cumulative = jnp.concatenate([jnp.zeros(1), jnp.cumsum(incr)])
    if bc == "bottom":
        return P_bc + cumulative
    if bc == "top":
        return P_bc + cumulative - cumulative[-1]
    raise ValueError(f"unknown bc: {bc!r}. Use 'bottom' or 'top'.")
