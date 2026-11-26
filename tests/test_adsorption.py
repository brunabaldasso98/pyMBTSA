"""
Virial isotherm: the check value of the material, inversion and trends.
"""
import jax.numpy as jnp
import numpy as np
import pytest

from pyMBTSA.correlations.adsorption import (virial_isotherms, virial_pressures,
                                             virial_solve_loadings)
from pyMBTSA.properties.sorbent import load_material


MATERIALS = ["activated_carbon_blucher", "zeolite_13x_mondino2019"]


@pytest.fixture(scope="module", params=MATERIALS)
def virial(request):
    return load_material(request.param).virial


def test_check_value_of_the_activated_carbon():
    mat = load_material("activated_carbon_blucher")
    q = virial_solve_loadings(jnp.array([0.11, 0.0]), 303.15, mat.virial)
    assert float(q[0]) == pytest.approx(mat.checks["q_CO2_pure_11kPa_30C_mol_kg"], rel=0.01)


@pytest.mark.parametrize("Ts", [303.15, 353.15, 423.15])
def test_loadings_invert_the_pressures(virial, Ts):
    P = jnp.array([0.12, 0.85])
    q = virial_solve_loadings(P, Ts, virial)
    assert np.all(np.isfinite(q)) and np.all(q > 0)
    np.testing.assert_allclose(virial_pressures(q, Ts, virial), P, rtol=1e-8)


def test_loading_rises_with_pressure_and_falls_with_temperature(virial):
    y = jnp.array([0.1, 0.9])
    q_P = [float(virial_isotherms(303.15, P, y, virial)[0]) for P in (5e4, 1e5, 1.5e5)]
    q_T = [float(virial_isotherms(T, 1e5, y, virial)[0]) for T in (303.15, 353.15, 403.15)]
    assert q_P[0] < q_P[1] < q_P[2]
    assert q_T[0] > q_T[1] > q_T[2]


def test_co2_is_preferred(virial):
    q_co2, q_n2 = virial_isotherms(303.15, 1e5, jnp.array([0.5, 0.5]), virial)
    assert float(q_co2) > float(q_n2)
