"""
Finite differences (scheme="df") on the mesh nodes.
"""
import jax.numpy as jnp
from jax import jit


END_INDEX = {"z=0": 0, "z=L": -1}


@jit
def upwind_backward(f, dz):
    """First-order upwind for flow along +z: df/dz ≈ (f[i] − f[i−1])/dz; 0 at i = 0."""
    df = jnp.zeros_like(f)
    df = df.at[..., 1:].set((f[..., 1:] - f[..., :-1]) / dz)
    return df


@jit
def upwind_forward(f, dz):
    """First-order upwind for flow along −z: df/dz ≈ (f[i+1] − f[i])/dz; 0 at i = N−1."""
    df = jnp.zeros_like(f)
    df = df.at[..., :-1].set((f[..., 1:] - f[..., :-1]) / dz)
    return df


def upwind_by_velocity(f, v, dz, default, mode="sign"):
    """
    First-order upwind gradient, the upwind side chosen from the velocity v.

    Args:
        f (jnp.ndarray): Values at the nodes, (..., N).
        v (jnp.ndarray): Velocity at the nodes, (N,).
        dz (float | jnp.ndarray): Node spacing, scalar or (N−1,).
        default (str): "up" (flow expected along +z) or "down" (along −z).
        mode (str): "sign", the upwind side follows the local sign of v (v = 0 keeps the
            default side); "fixed", always the default side.

    Returns:
        jnp.ndarray: df/dz, same shape as `f`.

    Raises:
        ValueError: Unknown `mode`.
    """
    backward, forward = upwind_backward(f, dz), upwind_forward(f, dz)
    if mode == "fixed":
        return backward if default == "up" else forward
    if mode != "sign":
        raise ValueError(f"unknown gas_upwind: {mode!r}. Use 'sign' or 'fixed'.")
    if default == "up":
        return jnp.where(v >= 0.0, backward, forward)
    return jnp.where(v <= 0.0, forward, backward)


def cumulative_trapezoid(f, z):
    """∫ f dz from z[0] to each node z[j] by trapezoids, (N,); 0 at node 0."""
    return jnp.concatenate([jnp.zeros(1),
                            jnp.cumsum(0.5 * (f[1:] + f[:-1]) * (z[1:] - z[:-1]))])


def cumulative_trapezoid_from_end(f, z):
    """∫ f dz from each node z[j] to z[-1] by trapezoids, (N,); 0 at the last node."""
    seg = 0.5 * (f[1:] + f[:-1]) * (z[1:] - z[:-1])
    return jnp.concatenate([jnp.cumsum(seg[::-1])[::-1], jnp.zeros(1)])


@jit
def central(f, dz):
    """Second-order central difference on a uniform mesh (jnp.gradient)."""
    return jnp.gradient(f, dz, axis=-1)


@jit
def grad_central(f, z):
    """
    Central difference using the node coordinates z (N,), valid on a non-uniform
    mesh: (f[i+1] − f[i−1])/(z[i+1] − z[i−1]). First-order one-sided at the ends.
    """
    dz_total = z[2:] - z[:-2]
    df = jnp.zeros_like(f)
    df = df.at[..., 1:-1].set((f[..., 2:] - f[..., :-2]) / dz_total)
    df = df.at[..., 0].set((f[..., 1] - f[..., 0]) / (z[1] - z[0]))
    df = df.at[..., -1].set((f[..., -1] - f[..., -2]) / (z[-1] - z[-2]))
    return df


def fixed_value(C, at, C_in):
    """C = C_in at the boundary node (Dirichlet)."""
    return C.at[..., END_INDEX[at]].set(C_in)


def hold_fixed_value(dC_dt, at):
    """∂C/∂t = 0 at a Dirichlet node."""
    return dC_dt.at[..., END_INDEX[at]].set(0.0)


def danckwerts_inlet_gradient(u, C, C_in, D_L):
    """Danckwerts inlet, ∂C/∂z|z=0 = u·(C − C_in)/D_L."""
    return u * (C - C_in) / D_L


def zero_gradient_d2C_dz2(C, dz, at, coef=1.0):
    """coef·∂²C/∂z² at an end with ∂C/∂z = 0 (mirror node: 2·(C₁ − C₀)/Δz²)."""
    if at == "z=0":
        return coef * 2.0 * (C[1] - C[0]) / dz**2
    return coef * 2.0 * (C[-2] - C[-1]) / dz**2


def zero_end_flux(F, at):
    """Dispersive flux array with F = 0 at an end node (∂C/∂z = 0 there)."""
    return F.at[..., END_INDEX[at]].set(0.0)
