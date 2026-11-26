"""
Grid convergence index against the worked example of Celik et al. (2008).
"""
import numpy as np
import pytest

from pyMBTSA.numerics.mesh_convergence import gci_celik


def test_celik_2008_table_1():
    g = gci_celik({60: 5.863, 80: 5.972, 120: 6.063})
    assert g["flag"] == "ok"
    assert g["p"] == pytest.approx(1.53, abs=0.01)
    assert g["phi_ext"] == pytest.approx(6.1685, abs=1e-3)
    assert g["e_a21"] == pytest.approx(1.5, abs=0.05)
    assert g["gci21"] == pytest.approx(2.2, abs=0.05)


def test_second_order_data_give_p_2():
    exact, c = 1.0, 3.0
    g = gci_celik({N: exact + c / N**2 for N in (50, 100, 200)})
    assert g["p"] == pytest.approx(2.0, rel=1e-6)
    assert g["phi_ext"] == pytest.approx(exact, rel=1e-9)
    assert g["ratio"] == pytest.approx(1.0, rel=1e-3)


def test_uses_the_three_finest_meshes():
    g = gci_celik({25: 9.0, 50: 1.012, 100: 1.003, 200: 1.00075})
    assert g["N"] == (200, 100, 50)


def test_special_cases():
    assert gci_celik({50: 1.0, 100: 1.0}) is None
    assert gci_celik({50: 2.0, 100: 2.0, 200: 2.0})["flag"].startswith("converged")
    osc = gci_celik({50: 1.0, 100: 1.2, 200: 1.1})
    assert osc["flag"] == "oscillatory"
    flat = gci_celik({50: 1.0, 100: 1.1, 200: 1.1})
    assert np.isnan(flat["gci21"])
