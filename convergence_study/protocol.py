"""
The verification protocol.
"""
import copy
import logging

import yaml

from pyMBTSA.utils.constants import ASYMPTOTIC_TOL, CONV_THRESHOLD


log = logging.getLogger(__name__)

DEFAULT = {
    "project_root": "pyMBTSA",
    "case_folder": None,
    "case_suffix": "",
    "case_overrides": {},
    "criteria": {
        "gci_max_pct": CONV_THRESHOLD,
        "ratio_tol": ASYMPTOTIC_TOL,
        "order_min": 0.5,
        "gci_roundoff_pct": 0.1,
        "plateau_pct": 1.0,
        "y_min": -1.0e-4,
        "q_min_mol_kg": 0.0,
        "balance_max_pct": 1.0,
        "balance_roundoff_max_pct": 1.0e-8,
    },
    "absolute": {
        "near_zero_factor": 10.0,
        "by_prefix": {"q_": 1.0e-3, "y_": 1.0e-3, "gas_": 0.1, "T_": 0.1,
                      "heat_duty": 0.1, "CO2_": 0.1},
    },
    "measurement": {
        "device": "cpu",
        "gpu": "auto",
        "timing_reps": 1,
        "max_run_time_min": None,
    },
    "zone": {
        "integrator": {"solver": ["Tsit5", "Kvaerno5"], "max_steps": 200000},
        "scheme": [{"scheme": "vf", "limiter": "vanleer"}, {"scheme": "df"}],
        "mesh": {
            "N_min": 50,
            "levels": 4,
            "N_max": 800,
            "beta": [1.5, 2.0, 2.5],
        },
        "tolerance": {
            "rtol": [1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8],
            "atol": [1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8],
            "steady_rtol": [1.0e-7, 1.0e-8, 1.0e-9, 1.0e-10],
        },
        "loop_gain": {
            "dT_K": 1.0,
            "gain_max": 0.9,
        },
    },
    "conditions": {},
    "decisions": {
        "keep_tolerance": {"rtol": 1.0e-6, "atol": 1.0e-6},
    },
    "sensitivity": [],
    "sensitivity_max": None,
    "cycle": {
        "coarsening": [1, 2, 4],
        "tear_factor": 0.1,
    },
    "sensitivity_mesh": {
        "cases": 2,
        "coarsening": 2,
        "effect_change_max_pct": 10.0,
        "effect_min_pct": 0.1,
    },
    "reference": {
        "must_converge": True,
    },
}

ZONE_STEPS = ("integrator", "scheme", "loop_gain", "mesh", "tolerance")
STEPS = ZONE_STEPS + ("cycle", "sensitivity", "sensitivity_mesh")


def merge(base: dict, over: dict) -> dict:
    """
    Recursive merge of two dicts; lists and other values of `over` replace those of `base`.

    Args:
        base (dict): Base dict (not changed).
        over (dict): Values put over it.

    Returns:
        dict: A new merged dict.
    """
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def check_numbers(x, where=""):
    """
    Reject numbers read as text: YAML 1.1 reads 1e-6 (without a dot) as a string.

    Args:
        x: Value of a protocol file (dict, list or scalar), checked recursively.
        where (str): Dotted path of `x`, for the message.

    Raises:
        ValueError: A string that parses as a number.
    """
    if isinstance(x, dict):
        for k, v in x.items():
            check_numbers(v, f"{where}{k}.")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            check_numbers(v, f"{where}{i}.")
    elif isinstance(x, str):
        try:
            float(x)
        except ValueError:
            return
        raise ValueError(f"{where[:-1]} = {x!r} was read as text; write 1.0e-6, not 1e-6")


DEVICES = ("cpu", "gpu")


def check_device(protocol, given_keys):
    """
    Check the device of the runs (measurement.device, measurement.gpu,
    measurement.max_run_time_min) and warn when the device is the default.

    Args:
        protocol (dict): Merged protocol.
        given_keys (set): measurement keys given by some YAML file.

    Raises:
        ValueError: An invalid device, GPU index or time limit.
    """
    measurement = protocol["measurement"]
    device = measurement["device"]

    if device not in DEVICES:
        raise ValueError(f"measurement.device = {device!r}: use one of {DEVICES}")

    gpu = measurement.get("gpu", "auto")
    if gpu != "auto" and not isinstance(gpu, int):
        raise ValueError(f"measurement.gpu = {gpu!r}: auto, or the index of the GPU (0, 1, ...)")

    if "device" not in given_keys:
        log.warning(f"convergence_study: measurement.device not given, default {device}")

    limit = measurement.get("max_run_time_min")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float))
                              or limit <= 0):
        raise ValueError(f"measurement.max_run_time_min = {limit!r}: a number of minutes > 0, "
                         "or leave it out (no limit)")


def check_tolerance_levels(protocol):
    """
    Warn when the tolerance step cannot test a production value: each level is compared
    with the tightest of its series, so with no level tighter than the one kept
    (decisions.keep_tolerance) the step accepts it without testing it.

    Args:
        protocol (dict): Merged protocol.
    """
    levels = protocol["zone"]["tolerance"]
    for parameter, kept in protocol["decisions"]["keep_tolerance"].items():
        tested = [float(x) for x in levels.get(parameter, [])]
        if not any(x < float(kept) for x in tested):
            log.warning(f"convergence_study: zone.tolerance.{parameter} {tested} has no level "
                        f"tighter than the production value {float(kept):g} "
                        f"(decisions.keep_tolerance): the step cannot test it")


def check_mesh(protocol, given_keys):
    """
    Check the mesh levels of the protocol and warn about the values taken from DEFAULT.

    Args:
        protocol (dict): Merged protocol.
        given_keys (set): zone.mesh keys given by some YAML file.

    Raises:
        ValueError: zone.mesh.N given, fewer than 3 levels, or N_max below the finest level.
    """
    mesh = protocol["zone"]["mesh"]

    if "N" in mesh:
        raise ValueError("zone.mesh.N (a list) was replaced by zone.mesh.N_min, levels and N_max")

    n_min = int(mesh["N_min"])
    levels = int(mesh["levels"])
    n_max = int(mesh["N_max"])
    n_finest = n_min * 2 ** (levels - 1)

    if levels < 3:
        raise ValueError(f"zone.mesh.levels = {levels}: at least 3 (the GCI needs a triplet)")
    if n_max < n_finest:
        raise ValueError(f"zone.mesh.N_max = {n_max} is below the finest level "
                         f"N_min * 2^(levels-1) = {n_finest}")

    for key in ("N_min", "levels", "N_max"):
        if key not in given_keys:
            log.warning(f"convergence_study: zone.mesh.{key} not given, default {mesh[key]}")


def mesh_levels(protocol) -> list:
    """
    N of the mesh step: N_min, 2 N_min, 4 N_min, ... (`levels` of them).

    Args:
        protocol (dict): The protocol.

    Returns:
        list[int]: e.g. [50, 100, 200, 400].
    """
    mesh = protocol["zone"]["mesh"]
    n_min = int(mesh["N_min"])
    levels = []
    for k in range(int(mesh["levels"])):
        levels.append(n_min * 2 ** k)
    return levels


def load(paths=None) -> dict:
    """
    Load the protocol: DEFAULT with the YAML files over it, in order.

    Lists are replaced, not merged; `conditions` is taken whole from the last file that
    gives it.

    Args:
        paths (str | list[str], optional): YAML files, e.g. a case protocol, then
            inputs/convergence_study/smoke.yaml.

    Returns:
        dict: The merged, checked protocol.

    Raises:
        ValueError: Unknown blocks, numbers written as text, removed keys, or invalid
            mesh, device or sensitivity entries.
    """
    if isinstance(paths, str):
        paths = [paths]
    out = copy.deepcopy(DEFAULT)
    given_mesh = set()
    given_measurement = set()
    for path in paths or []:
        with open(path, encoding="utf-8") as fh:
            over = yaml.safe_load(fh) or {}
        check_numbers(over)
        given_mesh.update(((over.get("zone") or {}).get("mesh") or {}).keys())
        given_measurement.update((over.get("measurement") or {}).keys())
        if "mesh_extend" in (over.get("decisions") or {}):
            raise ValueError(f"{path}: decisions.mesh_extend was replaced by zone.mesh.N_max")
        unknown = set(over) - set(DEFAULT)
        if unknown:
            raise ValueError(f"{path}: unknown blocks {sorted(unknown)}; use {sorted(DEFAULT)}")
        conditions = out["conditions"]
        out = merge(out, over)
        out["conditions"] = copy.deepcopy(over["conditions"]) if "conditions" in over \
            else conditions
    check_mesh(out, given_mesh)
    check_device(out, given_measurement)
    check_tolerance_levels(out)
    if not out["conditions"]:
        log.warning("convergence_study: no conditions given: every zone is verified only "
                    "with the inputs of the reference cycle")
    for p in out["sensitivity"]:
        if not p.get("keys") or ("values" in p) == ("factors" in p):
            raise ValueError(f"sensitivity {p.get('name')}: give keys and values or factors")
    return out
