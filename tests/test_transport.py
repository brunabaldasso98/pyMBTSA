"""Gas properties, diffusivity and the heat transfer correlations."""
import math

import pytest

from pyMBTSA.correlations.heat_transfer import (kim_renewal_bracket, nusselt_akiyama, nusselt_gunn,
                                                nusselt_wakao)
from pyMBTSA.correlations.mass_transfer import binary_diffusivity
from pyMBTSA.dimensionless.numbers import prandtl, reynolds, schmidt
from pyMBTSA.models.species import DRY_CO2_N2
from pyMBTSA.properties.gas import pure_viscosity
from pyMBTSA.properties.mixture import (cross_lj_energy, inverse_molar_mass_sum,
                                        mean_molecular_diameter)


CO2 = DRY_CO2_N2.data[DRY_CO2_N2.gas_index("CO2")]
N2 = DRY_CO2_N2.data[DRY_CO2_N2.gas_index("N2")]


@pytest.mark.parametrize("gas, nist", [(N2, 1.787e-5), (CO2, 1.502e-5)])
def test_viscosity_at_300_K(gas, nist):
    assert float(pure_viscosity(300.0, gas)) == pytest.approx(nist, rel=0.01)


def neufeld_omega(T_star):
    """Collision integral Omega_D of Neufeld et al. (1972)."""
    return (1.06036 / T_star**0.15610 + 0.19300 / math.exp(0.47635 * T_star)
            + 1.03587 / math.exp(1.52996 * T_star) + 1.76474 / math.exp(3.89411 * T_star))


def test_chapman_enskog_co2_n2():
    T, P = 298.15, 101325.0
    eab = cross_lj_energy(CO2.eps_k, N2.eps_k)
    sigma = mean_molecular_diameter(CO2.sigma, N2.sigma)
    D = float(binary_diffusivity(T, P, eab, inverse_molar_mass_sum(CO2.M, N2.M), sigma))
    M_sum = 1 / (CO2.M * 1e3) + 1 / (N2.M * 1e3)
    eab, sigma = float(eab), float(sigma)
    D_ref = 0.0018583 * math.sqrt(T**3 * M_sum) / (sigma**2 * neufeld_omega(T / eab)) * 1e-4
    assert D == pytest.approx(D_ref, rel=5e-3)
    assert D == pytest.approx(1.65e-5, rel=0.10)


def test_diffusivity_scales_with_pressure():
    args = (cross_lj_energy(CO2.eps_k, N2.eps_k), inverse_molar_mass_sum(CO2.M, N2.M),
            mean_molecular_diameter(CO2.sigma, N2.sigma))
    D1 = float(binary_diffusivity(350.0, 1.0e5, *args))
    D2 = float(binary_diffusivity(350.0, 2.0e5, *args))
    assert D1 / D2 == pytest.approx(2.0)


def test_dimensionless_numbers():
    assert float(reynolds(1.2, 0.5, 7e-4, 1.8e-5)) == pytest.approx(23.333333)
    assert float(prandtl(1005.0, 1.8e-5, 0.026)) == pytest.approx(0.695769, rel=1e-6)
    assert float(schmidt(1.8e-5, 1.2, 1.6e-5)) == pytest.approx(0.9375)


def test_gunn_1978():
    rho, v, mu, k, cp, dp, eps = 1.2, 0.5, 1.8e-5, 0.026, 1005.0, 7e-4, 0.4
    Re, Pr = rho * v * dp / mu, cp * mu / k
    expected = ((7 - 10 * eps + 5 * eps**2) * (1 + 0.7 * Re**0.2 * Pr**(1 / 3))
                + (1.33 - 2.4 * eps + 1.2 * eps**2) * Re**0.7 * Pr**(1 / 3))
    assert float(nusselt_gunn(rho, v, mu, k, cp, dp, eps)) == pytest.approx(expected)


def test_wakao_and_akiyama():
    Re, Pr = 30.0, 0.7
    assert float(nusselt_wakao(Re, Pr)) == pytest.approx(2 + 1.1 * Re**0.6 * Pr**(1 / 3))
    assert float(nusselt_akiyama(Re, Pr)) == pytest.approx(2 + 0.39 * Re**0.5 * Pr**(1 / 3))
    assert float(nusselt_wakao(0.0, Pr)) == pytest.approx(2.0, abs=1e-6)


@pytest.mark.parametrize("g", [9.81, 5.0])
def test_kim_renewal_bracket_uses_g(g):
    v, rho_g, mu_g, rho_s, dp, e, phi, a_h = 0.3, 1.0, 2.0e-5, 900.0, 7e-4, 0.45, 1.0, 0.5
    X, v_mf = kim_renewal_bracket(v, rho_g, mu_g, rho_s, dp, e, phi, a_h, g)
    f_n = v / float(v_mf)
    assert float(X) == pytest.approx(g * dp / (float(v_mf)**2 * (f_n - a_h)**2))
