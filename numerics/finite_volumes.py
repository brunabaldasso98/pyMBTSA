"""
Finite volumes (scheme="vf").
"""
import jax.numpy as jnp


def safe_divide(num, den):
    """num/den, 0 where den == 0, with no NaN in the value or the gradient."""
    den_ok = den > 0.0
    den_safe = jnp.where(den_ok, den, 1.0)
    return jnp.where(den_ok, num / den_safe, 0.0)


def slope_upwind1(a, b, eps=0.0):
    """Zero slope: piecewise-constant reconstruction, first-order upwind."""
    return jnp.zeros_like(a)


def slope_van_leer(a, b, eps=0.0):
    """van Leer limiter."""
    num = a * jnp.abs(b) + b * jnp.abs(a)
    den = jnp.abs(a) + jnp.abs(b) + eps
    return safe_divide(num, den)


def slope_minmod(a, b, eps=0.0):
    """minmod limiter."""
    return jnp.where(a * b > 0.0,
                     jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)),
                     0.0)


def slope_superbee(a, b, eps=0.0):
    """superbee limiter."""
    aa, ab = jnp.abs(a), jnp.abs(b)
    s1 = jnp.minimum(2.0 * aa, ab)
    s2 = jnp.minimum(aa, 2.0 * ab)
    return jnp.where(a * b > 0.0, jnp.sign(a) * jnp.maximum(s1, s2), 0.0)


def slope_central(a, b, eps=0.0):
    """Unlimited central slope (Fromm). Not TVD: it oscillates."""
    return 0.5 * (a + b)


LIMITERS = {
    "upwind1":  slope_upwind1,
    "vanleer":  slope_van_leer,
    "minmod":   slope_minmod,
    "superbee": slope_superbee,
    "central":  slope_central,
}


def psi_van_leer(r):
    """Explicit van Leer ψ(r) = (r + |r|)/(1 + |r|), for diagnostics."""
    return (r + jnp.abs(r)) / (1.0 + jnp.abs(r))


def limited_slopes(phi, zc, limiter, eps=0.0):
    """
    Limited slope per cell; the boundary cells get σ = 0 (first order).

    Args:
        phi (jnp.ndarray): Cell values, (..., N).
        zc (jnp.ndarray): Cell centers, (N,).
        limiter (str): Key of LIMITERS.
        eps (float): Added to the van Leer denominator (sensitivity tests only).

    Returns:
        jnp.ndarray: Slope σ per cell, same shape as `phi`.
    """
    dzc = zc[1:] - zc[:-1]
    s = (phi[..., 1:] - phi[..., :-1]) / dzc
    a = s[..., :-1]
    b = s[..., 1:]
    sig_int = LIMITERS[limiter](a, b, eps)
    sig = jnp.zeros_like(phi)
    return sig.at[..., 1:-1].set(sig_int)


def effective_psi(phi, zc, limiter, eps=0.0):
    """Effective ψ = σ/b per cell (0 = first order, 1 = full second order), for diagnostics."""
    dzc = zc[1:] - zc[:-1]
    s = (phi[..., 1:] - phi[..., :-1]) / dzc
    a, b = s[..., :-1], s[..., 1:]
    sig = LIMITERS[limiter](a, b, eps)
    psi = jnp.zeros_like(phi)
    return psi.at[..., 1:-1].set(safe_divide(sig, jnp.abs(b)) * jnp.sign(b))


def face_values(phi, sigma, zc, zf, v_face):
    """
    MUSCL reconstruction at the internal faces. The upwind cell is chosen by the sign of
    the velocity at each face, so countercurrent flow is handled per phase.

    Args:
        phi (jnp.ndarray): Cell values, (..., N).
        sigma (jnp.ndarray): Limited slopes (limited_slopes), same shape as `phi`.
        zc (jnp.ndarray): Cell centers, (N,).
        zf (jnp.ndarray): Face coordinates, (N+1,).
        v_face (jnp.ndarray): Velocity at the internal faces, (N−1,), or a scalar.

    Returns:
        jnp.ndarray: Upwind face values, (..., N−1).
    """
    zfi = zf[1:-1]
    phiL = phi[..., :-1] + sigma[..., :-1] * (zfi - zc[:-1])
    phiR = phi[..., 1:] + sigma[..., 1:] * (zfi - zc[1:])
    return jnp.where(v_face > 0.0, phiL, phiR)


def face_fluxes(J_z0, J_interior, J_zL):
    """Fluxes on all faces, [z=0, internal faces, z=L]."""
    return jnp.concatenate([jnp.atleast_1d(J_z0), J_interior, jnp.atleast_1d(J_zL)], axis=-1)


def inlet_flux(u, C_in):
    """Inlet flux J = u·C_in (Danckwerts, flux form)."""
    return u * C_in


def outlet_flux(u, C):
    """Outlet flux J = u·C of the last cell (∂C/∂z = 0)."""
    return u * C


def closed_end_flux():
    """Impermeable end, J = 0."""
    return jnp.zeros(())


def no_dispersion_at_ends(J_interior):
    """Dispersive flux −D_L·∂C/∂z = 0 at z=0 and z=L."""
    return face_fluxes(jnp.zeros(1), J_interior, jnp.zeros(1))


def cell_faces(z):
    """Faces of the cells centered on the nodes z: both ends and the midpoints [m], (N+1,)."""
    return jnp.concatenate([z[:1], 0.5 * (z[:-1] + z[1:]), z[-1:]])


def faces_with_ends(phi, v_face, zc, zf, limiter):
    """Limited face values on all N+1 faces; the end faces take the end-cell values."""
    f_int = face_values(phi, limited_slopes(phi, zc, limiter), zc, zf, v_face)
    return jnp.concatenate([phi[..., :1], f_int, phi[..., -1:]], axis=-1)


def divergence(F, vol):
    """Cell divergence of the face fluxes, (F[i+1/2] − F[i−1/2])/vol."""
    return (F[..., 1:] - F[..., :-1]) / vol


def harmonic_mean(d):
    """Harmonic mean of neighboring cells at the internal faces; 0 where both are 0."""
    a, b = d[:-1], d[1:]
    sm = a + b
    return jnp.where(sm > 0, 2.0 * a * b / jnp.where(sm > 0, sm, 1.0), 0.0)
