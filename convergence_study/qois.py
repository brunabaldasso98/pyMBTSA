"""
Quantities reported by a zone run of the convergence study.
"""
import dataclasses
import traceback
from types import SimpleNamespace

import numpy as np

from pyMBTSA.cycle import zones as zc
from pyMBTSA.cycle.pipeline import (feed_stream, input_stream, outlet_node, profiles, stream,
                                    zone_gas, zone_metrics, zone_water)
from pyMBTSA.utils.constants import ZERO_C_K as K, R


def inflow_of(d, b, gas_in):
    """
    Gas stream entering the zone from below, as the cycle balances it.

    Args:
        d (dict): Input of the case.
        b (ZoneBuild): Zone build.
        gas_in (dict | None): Gas inlet of the zone from the cycle; None for a feed given
            in flow_m3_h.

    Returns:
        dict | None: The stream; None when the zone has no gas inlet at the bottom.
    """
    if b.spec.gas != "inlet_bottom":
        return None
    if gas_in is None:
        return feed_stream(d)
    sp = b.spec.species
    if "velocity_m_s" in gas_in:
        T = K + float(gas_in["T_C"])
        n = float(gas_in["velocity_m_s"]) * b.P * b.A / (R * T)
        return stream(n, {x: n * float(gas_in[f"y_{x}"]) for x in sp.explicit}, T)
    return input_stream(gas_in, sp)


def extrema(f):
    """
    Number of interior local extrema of a profile.

    Args:
        f (np.ndarray): The profile.

    Returns:
        int: 0 for a monotonic profile.
    """
    s = np.sign(np.diff(f))
    s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1]))


def physicality(p: dict) -> dict:
    """
    Minima of y and q, and the number of interior extrema of each profile.

    Args:
        p (dict): Profiles of the zone (cycle.pipeline.profiles).

    Returns:
        dict: y_min, y_max (zones with gas), q_CO2_min, q_N2_min and extrema_<profile>.
    """
    out = {}
    if "y_CO2" in p:
        out.update(y_min=float(np.min(p["y_CO2"])), y_max=float(np.max(p["y_CO2"])))
    out.update(q_CO2_min=float(np.min(p["q_CO2"])), q_N2_min=float(np.min(p["q_N2"])))
    for k in ("y_CO2", "q_CO2", "q_N2", "Tg", "Ts", "Tf"):
        if k in p:
            out[f"extrema_{k}"] = extrema(np.asarray(p[k], dtype=float))
    return out


def require_dry_binary(b):
    """
    Require the dry binary CO2/N2, the only species set whose state blocks the study reads
    (N2 by difference).

    Args:
        b (ZoneBuild): Zone build.

    Raises:
        ValueError: Another set of species.
    """
    from pyMBTSA.models.species import DRY_CO2_N2
    if b.spec.species != DRY_CO2_N2:
        raise ValueError(f"convergence_study: {b.zone} has species {b.spec.species.gas}; "
                         "the study reads the dry binary CO2/N2 only")


GAS_ZONE_BLOCKS = ("Cg_CO2", "q_CO2", "q_N2", "Tg", "Ts", "Tf", "Tw")
THERMAL_ZONE_BLOCKS = ("Ts", "Tw", "Tf")

SOLID_OUTLET_NODE = 0
FLUID_OUTLET_NODE = -1

CARRIED_GAS = "bottom_with_solid"


def state_blocks(final_state, N, gas):
    """
    Split the final state of a zone by variable.

    Args:
        final_state (array-like): State at the final time (1D, n_blocks × N).
        N (int): Number of nodes.
        gas (str): Gas of the zone (spec.gas); "none" is the thermal zone.

    Returns:
        dict: {variable: profile}.
    """
    blocks = np.asarray(final_state, dtype=float).reshape(-1, N)
    if gas == "none":
        names = THERMAL_ZONE_BLOCKS
    else:
        names = GAS_ZONE_BLOCKS
    state = {}
    for name, block in zip(names, blocks):
        state[name] = block
    return state


def outlet_states(final_state, N, gas, P_Pa, gas_out_mol_s=None, gas_carried_mol_s=None):
    """
    QoIs of a zone run: the state at the end where each phase leaves the zone.

    Args:
        final_state (array-like): State at the final time (1D).
        N (int): Number of nodes.
        gas (str): Gas of the zone (spec.gas); "none" is the thermal zone (no gas, the
            loadings pass through: temperatures only).
        P_Pa (float | None): Pressure of the zone [Pa], for the total gas concentration.
        gas_out_mol_s (float, optional): Gas flow at the outlet (cycle.pipeline.zone_gas).
        gas_carried_mol_s (float, optional): Void gas leaving at the bottom with the solid
            (zones with gas "bottom_with_solid" only).

    Returns:
        dict: {qoi: value}; temperatures in K, concentrations in mol/m³, loadings in
            mol/kg, flows in mol/s.
    """
    state = state_blocks(final_state, N, gas)
    qois = {}

    if gas != "none":
        node = outlet_node(SimpleNamespace(spec=SimpleNamespace(gas=gas)))
        T_gas = float(state["Tg"][node])
        C_CO2 = float(state["Cg_CO2"][node])
        C_total = float(P_Pa) / (R * T_gas)
        qois["C_CO2_gas_out_mol_m3"] = C_CO2
        qois["C_N2_gas_out_mol_m3"] = C_total - C_CO2
        qois["T_gas_out_K"] = T_gas
        if gas_out_mol_s is not None:
            qois["gas_out_mol_s"] = float(gas_out_mol_s)

    if gas == CARRIED_GAS:
        T_carried = float(state["Tg"][SOLID_OUTLET_NODE])
        C_CO2_carried = float(state["Cg_CO2"][SOLID_OUTLET_NODE])
        qois["C_CO2_gas_carried_mol_m3"] = C_CO2_carried
        qois["C_N2_gas_carried_mol_m3"] = float(P_Pa) / (R * T_carried) - C_CO2_carried
        qois["T_gas_carried_K"] = T_carried
        if gas_carried_mol_s is not None:
            qois["gas_carried_mol_s"] = float(gas_carried_mol_s)

    if "q_CO2" in state:
        qois["q_CO2_solid_out_mol_kg"] = float(state["q_CO2"][SOLID_OUTLET_NODE])
        qois["q_N2_solid_out_mol_kg"] = float(state["q_N2"][SOLID_OUTLET_NODE])
    qois["T_solid_out_K"] = float(state["Ts"][SOLID_OUTLET_NODE])

    if "Tf" in state:
        qois["T_fluid_out_K"] = float(state["Tf"][FLUID_OUTLET_NODE])
    return qois


def zone_report(d, b, sol, inputs: dict) -> dict:
    """
    Report of a zone run.

    Args:
        d (dict): Input of the case.
        b (ZoneBuild): Zone build.
        sol (diffrax.Solution): Solution of the zone.
        inputs (dict): Inputs of the zone from the cycle (keywords of run_zone).

    Returns:
        dict: qois, zone_metrics, physicality and balance (or balance_error with the
            traceback when the balance cannot be built).

    Raises:
        ValueError: The zone does not hold the dry binary CO2/N2.
    """
    require_dry_binary(b)
    z = b.zone
    solid = inputs.get("solid_in") or zc.isolated_solid(d, z)
    p = profiles(b, sol, solid)
    gas = zone_gas(b, p, solid, zc.solid_flow_kg_s(d), inflow_of(d, b, inputs.get("gas_in")))
    f = d[z]["fluid"]
    water = (zone_water(d, z, b, p) if isinstance(f, dict) and "flow_kg_s" in f and "Tf" in p
             else None)
    gas_out = None
    if gas["outlet"] is not None:
        gas_out = gas["outlet"]["flow_mol_s"]
    gas_carried = None
    if gas["carried"] is not None:
        gas_carried = gas["carried"]["flow_mol_s"]
    P_Pa = None if b.P is None else float(b.P)
    rep = dict(qois=outlet_states(sol.ys[-1], b.N, b.spec.gas, P_Pa, gas_out, gas_carried),
               zone_metrics=zone_metrics(d, z, dict(build=b, profiles=p, solid_in=solid, gas=gas,
                                                    water=water)),
               physicality=physicality(p))
    try:
        from pyMBTSA.analysis.balance import build_balance
        balance = build_balance(b, sol)
        rep["balance"] = balance.as_rows()
    except Exception:
        rep["balance_error"] = traceback.format_exc()
    return rep


SHORT_ARRAY_SIZE = 10

TABLE_FIELDS = ("tables", "virial_tab")

MISSING = object()


def parameter_value(value):
    """
    Convert a parameter for parameters.json and ClearML.

    Args:
        value: Field of a parameter dataclass.

    Returns:
        Text, boolean or None as is; a number as float; a short array as a list; a nested
        parameter block as a dict; MISSING for what is left out (long arrays, tables).
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if dataclasses.is_dataclass(value):
        return parameter_block(value)
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return MISSING
    if array.ndim == 0:
        return float(array)
    if array.size <= SHORT_ARRAY_SIZE:
        return array.tolist()
    return MISSING


def parameter_block(obj):
    """
    Every field of a parameter dataclass, nested blocks included (property tables and
    mesh profiles left out).

    Args:
        obj: The dataclass, e.g. b.params or b.params.particle.

    Returns:
        dict: {field: value} (parameter_value).
    """
    block = {}
    for field in dataclasses.fields(obj):
        if field.name in TABLE_FIELDS:
            continue
        value = parameter_value(getattr(obj, field.name))
        if value is MISSING:
            continue
        block[field.name] = value
    return block


def run_numerics(d, zone):
    """
    Numerics a zone ran with: the global values, those of the zone over them, and its N.

    Args:
        d (dict): Input as run.
        zone (str): Zone name.

    Returns:
        dict: The numerics.
    """
    numerics = d["numerics"]
    zone_blocks = set(d["case"]["zones"])
    run = {}
    for key, value in numerics.items():
        if key in zone_blocks or key == "N":
            continue
        run[key] = value
    run.update(zc.zone_numerics(d, zone))
    run["N"] = numerics["N"][zone] if isinstance(numerics["N"], dict) else numerics["N"]
    return run


def zone_parameters(b, inputs, d=None) -> dict:
    """
    Values the zone ran with, in SI: its build, the numerics and every parameter of the
    model (inputs, particle, geometry, isotherm, enthalpy, kinetics, exchanger, closure
    options).

    Args:
        b (ZoneBuild): Zone build.
        inputs (dict): Inputs of the zone from the cycle.
        d (dict, optional): Input as run, for the numerics.

    Returns:
        dict: The parameters, with the node positions as z_m.
    """
    parameters = dict(zone=b.zone, N=int(b.N), L_m=float(b.L), A_m2=float(b.A),
                      P_Pa=None if b.P is None else float(b.P), vs_m_s=float(b.vs),
                      t_res_s=float(b.t_res), t_final_s=float(b.t_final),
                      inputs_from_cycle=inputs, scheme=b.spec.scheme, gas=b.spec.gas)
    if d is not None:
        parameters["numerics"] = run_numerics(d, b.zone)
    parameters.update(parameter_block(b.params))
    parameters["z_m"] = np.asarray(b.params.geometry.z, dtype=float).tolist()
    return parameters
