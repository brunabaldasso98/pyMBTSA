"""Purity and recovery definitions, checked against closed balances."""
import pytest

from pyMBTSA.analysis.metrics import (co2_purity, lean_to_feed_flow_ratio, recovery_exact,
                                      recovery_from_compositions, recovery_linear,
                                      recovery_product_side)


def streams(F0=1.0, y0=0.1, y1=0.01, y2=0.9):
    """Lean and product flows that close the CO₂ and total balances."""
    F2 = F0 * (y0 - y1) / (y2 - y1)
    return F0, y0, F0 - F2, y1, F2, y2


def test_purity():
    assert co2_purity(9.0, 1.0) == pytest.approx(0.9)


def test_flow_ratio_closes_the_balances():
    F0, y0, F1, y1, F2, y2 = streams()
    assert lean_to_feed_flow_ratio(y0, y1, y2) == pytest.approx(F1 / F0)


def test_product_side_recovery():
    F0, y0, F1, y1, F2, y2 = streams()
    rec = F2 * y2 / (F0 * y0)
    assert recovery_product_side(F0, y0, F2, y2) == pytest.approx(rec)
    assert recovery_from_compositions(y0, y1, y2) == pytest.approx(rec)


def test_adsorption_side_recovery():
    y0, y1 = 0.1, 0.01
    F1 = (1 - y0) / (1 - y1)
    assert recovery_exact(y0, y1) == pytest.approx(1 - F1 * y1 / y0)
    assert recovery_linear(y0, y1) == pytest.approx(0.9)
    assert recovery_linear(y0, y1) < recovery_exact(y0, y1)
    assert recovery_exact(1e-4, 1e-5) == pytest.approx(recovery_linear(1e-4, 1e-5), abs=1e-4)


def test_clip():
    assert recovery_exact(0.1, 0.2, clip=True) == 0.0
    assert recovery_linear(0.1, 0.2) < 0
