"""
Input files: the shipped cases are valid and mistakes raise CaseError.
"""
import copy
import os

import pytest

from pyMBTSA import CaseError, Pipeline, read_case


INPUTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inputs")
CASES = ["mondino2022_activated_carbon.yaml", "mondino2022_zeolite_13x.yaml"]


@pytest.fixture(scope="module", params=CASES)
def case(request):
    return read_case(os.path.join(INPUTS, request.param))


def test_shipped_cases_build(case):
    p = Pipeline(case)
    assert p is not None
    assert case["case"]["zones"][0] == "adsorption"


def test_unknown_key(case):
    bad = copy.deepcopy(case)
    bad["numerics"]["n_cycle"] = 3
    with pytest.raises(CaseError, match="unknown keys"):
        Pipeline(bad)


def test_missing_section(case):
    bad = copy.deepcopy(case)
    del bad["case"]
    with pytest.raises(CaseError, match="missing"):
        Pipeline(bad)
