"""Discrete operators on uniform and stretched meshes."""
import jax.numpy as jnp
import numpy as np
import pytest

from pyMBTSA.numerics.finite_differences import (cumulative_trapezoid,
                                                 cumulative_trapezoid_from_end, grad_central,
                                                 upwind_backward)


UNIFORM = jnp.linspace(0.0, 1.0, 21)
STRETCHED = 0.5 * (1 + jnp.tanh(2.0 * (jnp.linspace(0.0, 1.0, 21) - 0.5)) / jnp.tanh(1.0))


@pytest.mark.parametrize("z", [UNIFORM, STRETCHED], ids=["uniform", "tanh"])
def test_derivatives_exact_for_a_line(z):
    f = 3.0 * z + 2.0
    np.testing.assert_allclose(grad_central(f, z), 3.0, rtol=1e-12)


def test_upwind_exact_for_a_line():
    f = 3.0 * UNIFORM + 2.0
    np.testing.assert_allclose(upwind_backward(f, UNIFORM[1] - UNIFORM[0])[1:], 3.0, rtol=1e-12)


@pytest.mark.parametrize("z", [UNIFORM, STRETCHED], ids=["uniform", "tanh"])
def test_trapezoid_exact_for_a_line(z):
    f = 3.0 * z + 2.0
    F = 1.5 * z**2 + 2.0 * z
    np.testing.assert_allclose(cumulative_trapezoid(f, z), F, atol=1e-12)
    np.testing.assert_allclose(cumulative_trapezoid_from_end(f, z), F[-1] - F, atol=1e-12)


def test_second_order_on_a_uniform_mesh():
    errors = []
    for N in (41, 81):
        z = jnp.linspace(0.0, 1.0, N)
        errors.append(float(jnp.max(jnp.abs(grad_central(jnp.sin(z), z)[1:-1] - jnp.cos(z)[1:-1]))))
    assert np.log2(errors[0] / errors[1]) == pytest.approx(2.0, abs=0.1)
