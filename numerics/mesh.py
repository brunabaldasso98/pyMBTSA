"""Axial mesh of a zone."""
import jax.numpy as jnp


MESH_SIDES = ("z0", "zL", "bi")


def build_mesh(L: float, N: int, mesh_type: str = "nonuniform",
               side: str = "z0", beta: float = 1.5):
    """
    Axial mesh of a zone.

    Args:
        L (float): Zone length [m].
        N (int): Number of nodes.
        mesh_type (str): "nonuniform" (tanh stretching) or "uniform".
        side (str): Refinement of the non-uniform mesh:
            "z0" at z = 0 only, z(ξ) = L·(1 − tanh(β(1−ξ))/tanh(β));
            "zL" at z = L only, z(ξ) = L·tanh(βξ)/tanh(β);
            "bi" at z = 0 and z = L, z(ξ) = (L/2)·(1 + tanh(β(2ξ−1))/tanh(β)).
        beta (float): Stretching factor β.

    Returns:
        tuple: (z, dz, dz_w). z, (N,) node coordinates [m]; dz, node spacing [m], (N−1,)
            array (non-uniform) or scalar (uniform); dz_w, (N,) trapezoidal integration
            weight per node [m], half a spacing at the ends, also the width of the
            finite-volume cell centered on the node.

    Raises:
        ValueError: Unknown `side` with the non-uniform mesh.
    """
    if mesh_type == "nonuniform":
        if side not in MESH_SIDES:
            raise ValueError(f"mesh side {side!r}; use one of {MESH_SIDES}")
        xi = jnp.linspace(0.0, 1.0, N)
        if side == "bi":
            z = (L / 2.0) * (1.0 + jnp.tanh(beta * (2.0 * xi - 1.0)) / jnp.tanh(beta))
        elif side == "zL":
            z = L * jnp.tanh(beta * xi) / jnp.tanh(beta)
        else:
            z = L * (1.0 - jnp.tanh(beta * (1.0 - xi)) / jnp.tanh(beta))
        dz   = jnp.diff(z)
        dz_w = jnp.concatenate([dz[:1] / 2, (dz[:-1] + dz[1:]) / 2, dz[-1:] / 2])
    else:
        dz_scalar = L / (N - 1)
        z    = jnp.linspace(0.0, L, N)
        dz   = dz_scalar
        dz_w = jnp.full(N, dz_scalar).at[0].set(dz_scalar / 2).at[-1].set(dz_scalar / 2)
    return z, dz, dz_w
