"""Ergun pressure drop, minimum fluidization and the pressure profile."""
import jax.numpy as jnp
import numpy as np
import pytest

from pyMBTSA.correlations.heat_transfer import minimum_fluidization_velocity
from pyMBTSA.correlations.momentum import ergun_gradient, pressure_profile


RHO_G, MU_G, EPS, DP = 1.2, 1.8e-5, 0.4, 7.0e-4


def test_ergun_hand_value():
    u = 0.1
    viscous = 150 * MU_G * (1 - EPS) ** 2 * u / (EPS**3 * DP**2)
    inertial = 1.75 * RHO_G * (1 - EPS) * u**2 / (EPS**3 * DP)
    assert float(ergun_gradient(u, RHO_G, MU_G, EPS, DP)) == pytest.approx(-(viscous + inertial))


def test_ergun_opposes_the_flow():
    u = jnp.array([-0.2, 0.0, 0.2])
    g = ergun_gradient(u, RHO_G, MU_G, EPS, DP)
    assert g[0] > 0 and g[1] == 0 and g[2] < 0
    assert float(g[0]) == pytest.approx(-float(g[2]))


def test_minimum_fluidization_balances_the_bed_weight():
    rho_s, g = 900.0, 9.81
    v_mf = minimum_fluidization_velocity(DP, rho_s, RHO_G, MU_G, 1.0, EPS, g)
    drop = -float(ergun_gradient(v_mf, RHO_G, MU_G, EPS, DP))
    assert drop == pytest.approx((1 - EPS) * (rho_s - RHO_G) * g, rel=1e-9)


@pytest.mark.parametrize("bc, known", [("bottom", 0), ("top", -1)])
def test_pressure_profile_of_a_constant_gradient(bc, known):
    z = jnp.linspace(0.0, 2.0, 11)
    P = pressure_profile(jnp.full(11, -100.0), z, 1.0e5, bc=bc)
    assert float(P[known]) == pytest.approx(1.0e5)
    np.testing.assert_allclose(np.diff(P), -100.0 * np.diff(z), rtol=1e-12)


def test_pressure_profile_unknown_end():
    with pytest.raises(ValueError, match="unknown bc"):
        pressure_profile(jnp.zeros(3), jnp.arange(3.0), 1.0e5, bc="middle")
