"""
Report of a step.
"""
import json
import os

import numpy as np
import pandas as pd

from pyMBTSA.convergence_study.plan import run_dir, runs_of
from pyMBTSA.convergence_study.runner import status
from pyMBTSA.cycle import zones as zc
from pyMBTSA.numerics.mesh_convergence import absolute_tol, judge_triplet
from pyMBTSA.utils.constants import ZERO_C_K as K


FINISHED = ("ok", "failed", "not_applicable")


def loaded(study, step, zones=None, version=None):
    """
    Finished runs of a step, with their metrics.

    The runs are planned again (plan.runs_of) and found by their hash: a run made with
    another version of the code (another hash) is not in the report.

    Args:
        study (Study): The study.
        step (str): The step.
        zones (list[str], optional): Zones; every zone of the case when None.
        version (dict, optional): Library version the runs were planned with; the current
            one when None. `auto` passes the one of its start, so that a file changed
            while the study runs does not hide its runs.

    Returns:
        list: [(spec, metrics)].
    """
    rows = []
    for spec in runs_of(study, step, zones, version=version):
        metrics = status(run_dir(study, spec))
        if metrics["status"] in FINISHED:
            rows.append((spec, metrics))
    return rows


def numeric(d):
    """
    Numbers of a dict (no text, no booleans), as float.

    Args:
        d (dict | None): The dict.

    Returns:
        dict: {key: float}.
    """
    numbers = {}
    for key, value in (d or {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numbers[key] = float(value)
    return numbers


def condition(spec):
    """
    Condition of a run.

    Args:
        spec (dict): Spec of the run.

    Returns:
        str: Name of the condition, or "cycle inputs" (the reference inputs).
    """
    return spec["extra"].get("condition", "cycle inputs")


def is_temperature_in_C(qoi):
    """
    Whether a QoI is a temperature in °C (judged in K). T_rise is a temperature
    difference, so it is excluded.

    Args:
        qoi (str): Name of the QoI.

    Returns:
        bool
    """
    return qoi.endswith("_C") and not qoi.startswith("T_rise")


def last_error_line(metrics):
    """
    Last line of the error of a run, truncated to 120 characters.

    Args:
        metrics (dict): Metrics of the run.

    Returns:
        str: The line, or "" without an error.
    """
    error = (metrics.get("error") or "").strip().splitlines()
    if not error:
        return ""
    return error[-1][:120]


def judge(qoi, series: dict, crit, crit_abs) -> list:
    """
    Judge one QoI over a mesh family: one row per triplet of consecutive meshes, the
    finest triplet first.

    Near zero (|value| < near_zero_factor × its absolute tolerance): the change between
    the two finest meshes against the tolerance (no GCI for a value near zero).
    Otherwise: the GCI of Celik et al. (2008), accepted when "converged", or when
    GCI21 < gci_max_pct, |ratio - 1| < ratio_tol and p >= order_min. Below gci_roundoff_pct
    the change between the meshes is at the level of the numerical error of the integrator:
    p and ratio lose their meaning (Celik et al., 2008) and the GCI alone decides.

    Args:
        qoi (str): Name of the QoI.
        series (dict): {N: value}.
        crit (dict): protocol["criteria"].
        crit_abs (dict): protocol["absolute"].

    Returns:
        list[dict]: One row per triplet (numerics.mesh_convergence.judge_triplet).
    """
    Ns = sorted(series)

    values = {}
    for n in Ns:
        values[n] = series[n] + (K if is_temperature_in_C(qoi) else 0.0)

    rows = []
    for k in range(len(Ns) - 1, 1, -1):
        n3, n2, n1 = Ns[k - 2], Ns[k - 1], Ns[k]
        rows.append(judge_triplet(qoi, {n: series[n] for n in (n3, n2, n1)},
                                  {n: values[n] for n in (n3, n2, n1)}, crit, crit_abs))

    return rows


def judge_family(values: dict, crit, crit_abs) -> list:
    """
    Judge every QoI that every mesh of a family reports.

    Args:
        values (dict): {N: {qoi: value}}.
        crit (dict): protocol["criteria"].
        crit_abs (dict): protocol["absolute"].

    Returns:
        list[dict]: Rows of every QoI and triplet; [] with fewer than 3 meshes.
    """
    Ns = sorted(values)
    if len(Ns) < 3:
        return []

    qois_in_every_mesh = set.intersection(*(set(values[n]) for n in Ns))
    rows = []
    for qoi in sorted(qois_in_every_mesh):
        rows += judge(qoi, {n: values[n][qoi] for n in Ns}, crit, crit_abs)
    return rows


def integrator(rows):
    """
    Table of the integrator step.

    Args:
        rows (list): [(spec, metrics)] of the step.

    Returns:
        pandas.DataFrame: One row per run: zone, solver, status, steps, time reached over
            ceiling, solve times and last error line.
    """
    table = []
    for spec, m in rows:
        timing = m.get("timing") or {}
        if "t_end_s" in m:
            t_end_over_ceiling = m["t_end_s"] / m["t_ceiling_s"]
        else:
            t_end_over_ceiling = None
        table.append(dict(zone=spec["zone"], solver=spec["varied"].get("solver"),
                          status=m["status"], steps=m.get("steps"),
                          t_end_over_ceiling=t_end_over_ceiling,
                          solve_s=timing.get("solve_median_s"),
                          first_solve_s=timing.get("first_solve_s"),
                          error=last_error_line(m)))
    return pd.DataFrame(table)


def is_balance_fraction(key):
    """
    Whether a key is a relative residual of analysis.balance: mass of each species and
    total (over the zone exchange) or energy (over the heat duty).

    Args:
        key (str): Key of the balance rows.

    Returns:
        bool
    """
    is_mass = key.startswith("mass_") and key.endswith("_residual_relative")
    is_energy = key == "energy_residual_relative"
    return is_mass or is_energy


CONSERVED_BY_VF = ("mass_CO2_residual_relative", "energy_residual_relative")


def balance_limit_pct(scheme, crit, key="mass_CO2_residual_relative"):
    """
    Limit of one relative balance residual, in %.

    Args:
        scheme (str): "vf" or "df".
        crit (dict): protocol["criteria"].
        key (str): The balance (a key of analysis.balance as rows).

    Returns:
        float: balance_roundoff_max_pct for what vf conserves by construction (above it
            is a bug), balance_max_pct otherwise (a discretization error).
    """
    if scheme == "vf" and key in CONSERVED_BY_VF:
        return crit["balance_roundoff_max_pct"]
    return crit["balance_max_pct"]


def balance_check(balance, metrics, crit, scheme):
    """
    Worst balance residual of a run (mass of each species and total, energy), in %, and
    whether every one closes within its limit (balance_limit_pct).

    Args:
        balance (dict): metrics["balance"] (analysis.balance as rows).
        metrics (dict): Metrics of the run.
        crit (dict): protocol["criteria"].
        scheme (str): Scheme of the run, "vf" or "df".

    Returns:
        tuple: (worst %, closes), or (None, None) when the run failed or the balance was
            not computed (metrics["balance_error"]).
    """
    if metrics["status"] != "ok" or not balance:
        return None, None
    worst_pct = None
    closes = True
    for key, value in balance.items():
        if not is_balance_fraction(key):
            continue
        if value is None or not np.isfinite(value):
            continue
        value_pct = 100.0 * abs(float(value))
        if worst_pct is None or value_pct > worst_pct:
            worst_pct = value_pct
        if value_pct > balance_limit_pct(scheme, crit, key):
            closes = False
    if worst_pct is None:
        return None, None
    return worst_pct, closes


def scheme(rows, crit):
    """
    Table of the scheme step.

    One row per run: physicality (minima of y and q, extrema of each profile), the
    balances, and "physical": completed, with y and q not below their minima (protocol
    criteria). The extrema and the balances are shown, not deciding.

    Args:
        rows (list): [(spec, metrics)] of the step.
        crit (dict): protocol["criteria"].

    Returns:
        pandas.DataFrame: One row per run.
    """
    table = []
    for spec, m in rows:
        phys = m.get("physicality") or {}
        balance = m.get("balance") or {}
        row = dict(zone=spec["zone"], scheme=spec["varied"].get("scheme"),
                   limiter=spec["varied"].get("limiter"), status=m["status"], **phys)

        for key, value in balance.items():
            if is_balance_fraction(key):
                row[key] = value
        row["balance_worst_pct"], row["balance_closes"] = balance_check(balance, m, crit,
                                                                        row["scheme"])

        row["physical"] = bool(m["status"] == "ok"
                               and phys.get("y_min", 0.0) >= crit["y_min"]
                               and phys.get("q_CO2_min", 0.0) >= crit["q_min_mol_kg"]
                               and phys.get("q_N2_min", 0.0) >= crit["q_min_mol_kg"])
        table.append(row)

    return pd.DataFrame(table)


def family_key(variant):
    """
    Mesh family of a variant.

    Args:
        variant (dict): The variant.

    Returns:
        str: "uniform" or "tanh <side> beta=<beta>".
    """
    if variant.get("mesh") == "nonuniform":
        return f"tanh {variant.get('mesh_side')} beta={float(variant.get('beta')):g}"
    return "uniform"


def mesh(rows, crit, crit_abs, study=None):
    """
    GCI table of the mesh step: each QoI of each mesh family (zone, condition, family) on
    each triplet.

    Only completed runs enter; a family with fewer than 3 completed meshes has no rows.
    Each zone is judged by its own criteria (zone_criteria, tightened in a water circuit);
    the GCI limit used is in the column gci_max_pct.

    Args:
        rows (list): [(spec, metrics)] of the step.
        crit (dict): protocol["criteria"].
        crit_abs (dict): protocol["absolute"].
        study (Study, optional): The study, for the loop factors.

    Returns:
        pandas.DataFrame: One row per zone, condition, family, QoI and triplet.
    """
    families = {}
    for spec, m in rows:
        if m["status"] != "ok":
            continue
        key = (spec["zone"], condition(spec), family_key(spec["varied"]))
        families.setdefault(key, {})[int(spec["varied"]["N"])] = numeric(m.get("qois"))

    table = []
    for (zone, cond, family), values in families.items():
        zone_crit, zone_abs = zone_criteria(study, zone, crit, crit_abs)
        for row in judge_family(values, zone_crit, zone_abs):
            table.append(dict(zone=zone, condition=cond, family=family,
                              gci_max_pct=zone_crit["gci_max_pct"], **row))
    return pd.DataFrame(table)


def mesh_runs(rows):
    """
    Status of each run of the mesh step, to show which meshes failed.

    Args:
        rows (list): [(spec, metrics)] of the step.

    Returns:
        pandas.DataFrame: zone, condition, family, N, status, error (last line).
    """
    table = []
    for spec, m in rows:
        table.append(dict(zone=spec["zone"], condition=condition(spec),
                          family=family_key(spec["varied"]), N=int(spec["varied"]["N"]),
                          status=m["status"], error=last_error_line(m)))
    return pd.DataFrame(table)


def tolerance(rows, crit, crit_abs, study=None):
    """
    Table of the tolerance step: each level of each parameter (rtol, atol, steady_rtol)
    against the tightest completed level of the same series.

    For each QoI, the excess = change / what the plateau allows:
        near zero: |change| / its absolute tolerance
        otherwise: relative change (T in K) / plateau_pct
    A level is on the plateau when its worst excess is <= 1.

    Args:
        rows (list): [(spec, metrics)] of the step.
        crit (dict): protocol["criteria"].
        crit_abs (dict): protocol["absolute"].
        study (Study, optional): The study, for the loop factors.

    Returns:
        pandas.DataFrame: One row per zone, condition, parameter and level.
    """
    series = {}
    for spec, m in rows:
        if m["status"] != "ok":
            continue
        (parameter, level), = spec["varied"].items()
        key = (spec["zone"], condition(spec), parameter)
        solve_s = (m.get("timing") or {}).get("solve_median_s")
        series.setdefault(key, {})[float(level)] = (numeric(m.get("qois")), solve_s)

    table = []
    for (zone, cond, parameter), levels in series.items():
        reference = levels[min(levels)][0]
        zone_crit, zone_abs = zone_criteria(study, zone, crit, crit_abs)

        for level in sorted(levels, reverse=True):
            qois, solve_s = levels[level]

            excess = {}
            for qoi, ref_value in reference.items():
                if qoi not in qois:
                    continue
                change = abs(qois[qoi] - ref_value)
                tol = absolute_tol(qoi, zone_abs)
                if tol is not None and abs(ref_value) < zone_abs["near_zero_factor"] * tol:
                    excess[qoi] = change / tol
                else:
                    scale = abs(ref_value) + (K if is_temperature_in_C(qoi) else 0)
                    excess[qoi] = 100 * change / max(scale, 1e-300) / zone_crit["plateau_pct"]

            if excess:
                worst = max(excess, key=excess.get)
            else:
                worst = None
            table.append(dict(zone=zone, condition=cond, parameter=parameter, level=level,
                              worst_qoi=worst, worst_excess=excess.get(worst), solve_s=solve_s,
                              plateau_pct=zone_crit["plateau_pct"],
                              on_plateau=bool(excess.get(worst, 0.0) <= 1.0)))
    return pd.DataFrame(table)


def loop_gain(rows, study):
    """
    Table of the loop_gain step: the gain of each zone of a water circuit,
    dT_water,out / dT_water,in (water inlet moved by -dT and +dT), and the product over
    the two zones of each circuit, i.e. how much of an error in one zone comes back
    through the other.

    Args:
        rows (list): [(spec, metrics)] of the step.
        study (Study): The study.

    Returns:
        pandas.DataFrame: One row per zone and one per circuit (with circuit, zone_a,
            zone_b).
    """
    out = {}
    for spec, m in rows:
        if m["status"] != "ok":
            continue
        dT = spec["extra"].get("water_dT_K", 0.0)
        zone_metrics = m.get("zone_metrics") or m["qois"]
        out.setdefault(spec["zone"], {})[dT] = (zone_metrics.get("T_water_out_C"),
                                                spec["inputs"]["water_T_C"])

    table, gains = [], {}
    for zone, levels in out.items():
        if len(levels) < 3:
            continue
        dTs = sorted(levels)
        low, high = levels[dTs[0]], levels[dTs[-1]]
        gain = (high[0] - low[0]) / (high[1] - low[1])
        gains[zone] = gain
        table.append(dict(zone=zone, gain=gain, T_in_C=levels[0.0][1], T_out_C=levels[0.0][0]))

    for circuit, (a, b) in zc.water_loops(study.d).items():
        if a in gains and b in gains:
            table.append(dict(zone=f"circuit {circuit}: {a} x {b}", gain=gains[a] * gains[b],
                              circuit=circuit, zone_a=a, zone_b=b))
    return pd.DataFrame(table)


def loop_factor(study, zone):
    """
    Factor of the criteria of a zone: (1 - |G|) for a zone in a water circuit of gain G
    (loop_gain.json, written by the loop_gain step), 1 for the others.

    Args:
        study (Study | None): The study; None gives 1.
        zone (str): Zone name.

    Returns:
        float: The factor.
    """
    if study is None:
        return 1.0
    factors = (study.read_json("loop_gain.json") or {}).get("factors", {})
    return float(factors.get(zone, 1.0))


def zone_criteria(study, zone, crit, crit_abs):
    """
    Criteria of a zone: those of the protocol, with the GCI limit, the plateau and the
    absolute tolerances multiplied by the loop factor of the zone. An error of a zone in
    a water circuit comes back amplified 1/(1 - G); with its limits times (1 - |G|), it
    stays within the protocol limit in the cycle.

    Args:
        study (Study | None): The study.
        zone (str): Zone name.
        crit (dict): protocol["criteria"].
        crit_abs (dict): protocol["absolute"].

    Returns:
        tuple: (criteria, absolute) of the zone.
    """
    factor = loop_factor(study, zone)
    if factor == 1.0:
        return crit, crit_abs

    zone_crit = dict(crit)
    zone_crit["gci_max_pct"] = crit["gci_max_pct"] * factor
    zone_crit["plateau_pct"] = crit["plateau_pct"] * factor

    by_prefix = {}
    for prefix, tol in crit_abs["by_prefix"].items():
        by_prefix[prefix] = float(tol) * factor
    zone_abs = dict(crit_abs, by_prefix=by_prefix)
    return zone_crit, zone_abs


def cycle_qois(m):
    """
    QoIs of a cycle run.

    Args:
        m (dict): Metrics of the run.

    Returns:
        dict: The cycle QoIs, and those of each zone as "<zone>/<qoi>".
    """
    qois = numeric(m.get("qois"))
    for zone, zone_qois in (m.get("zone_qois") or {}).items():
        for key, value in zone_qois.items():
            qois[f"{zone}/{key}"] = value
    return qois


def cycle(rows, crit, crit_abs):
    """
    Tables of the cycle step: the cycle QoIs over the coarsening levels (judged as a mesh
    family, each level keyed by its smallest zone N), and the iteration error, i.e. the
    change with the tear tolerances tightened.

    Args:
        rows (list): [(spec, metrics)] of the step.
        crit (dict): protocol["criteria"].
        crit_abs (dict): protocol["absolute"].

    Returns:
        tuple: (GCI table, iteration table or None).
    """
    levels, tightened = {}, None
    for spec, m in rows:
        if m["status"] != "ok":
            continue
        if "tear_factor" in spec["varied"]:
            tightened = cycle_qois(m)
            continue
        levels[min(spec["varied"]["N"].values())] = cycle_qois(m)

    table = pd.DataFrame([dict(family="all zones", **row)
                          for row in judge_family(levels, crit, crit_abs)])

    iteration = None
    if tightened and levels:
        finest = levels[max(levels)]
        iteration = pd.DataFrame([dict(qoi=q, value=finest[q], tightened=tightened[q],
                                       change_abs=tightened[q] - finest[q])
                                  for q in finest if q in tightened])
    return table, iteration


def sensitivity(rows, study):
    """
    Table of the sensitivity step: for each parameter and cycle QoI, the values at the two
    ends of its range, u_k = |S(high) - S(low)| / 2, and
    u_input = sqrt(sum over the parameters of u_k^2).

    Args:
        rows (list): [(spec, metrics)] of the step.
        study (Study): The study; unused.

    Returns:
        pandas.DataFrame: parameter, qoi, low, high, base, u_k, u_input.
    """
    base, ends = None, {}
    for spec, m in rows:
        if m["status"] != "ok":
            continue
        qois = {k: v for k, v in cycle_qois(m).items() if "/" not in k}
        if spec["extra"]["parameter"] == "base":
            base = qois
        else:
            ends.setdefault(spec["extra"]["parameter"], {})[spec["extra"]["level"]] = qois

    table = []
    for parameter, levels in ends.items():
        if len(levels) < 2:
            continue
        low, high = levels[min(levels)], levels[max(levels)]
        for qoi in sorted(set(low) & set(high)):
            table.append(dict(parameter=parameter, qoi=qoi, low=low[qoi], high=high[qoi],
                              base=base.get(qoi) if base else None,
                              u_k=abs(high[qoi] - low[qoi]) / 2))

    table = pd.DataFrame(table)
    if len(table):
        u_input = table.groupby("qoi")["u_k"].apply(lambda x: float(np.sqrt((x ** 2).sum())))
        table["u_input"] = table["qoi"].map(u_input)
    return table


def cycle_values_by_case(rows):
    """
    Cycle QoIs (not "zone/qoi") of each case of a sensitivity step.

    Args:
        rows (list): [(spec, metrics)].

    Returns:
        dict: {(parameter, level): {qoi: value}}; the base is ("base", None).
    """
    values = {}
    for spec, m in rows:
        if m["status"] != "ok":
            continue
        case = (spec["extra"]["parameter"], spec["extra"].get("level"))
        qois = {}
        for key, value in cycle_qois(m).items():
            if "/" not in key:
                qois[key] = value
        values[case] = qois
    return values


def effect_pct(value, base):
    """
    Effect of a case on a QoI.

    Args:
        value (float): Value in the case.
        base (float): Value in the base.

    Returns:
        float | None: (value - base) in % of |base|; None for a base of 0.
    """
    if base == 0:
        return None
    return 100.0 * (value - base) / abs(base)


def sensitivity_mesh(rows, study, version=None):
    """
    Table of the sensitivity_mesh step: the effect of each checked case on each cycle
    QoI, on the adopted mesh (sensitivity step) and on the coarse one (this step), and
    how much it changes between them.

    Args:
        rows (list): [(spec, metrics)] of the sensitivity_mesh step (coarse mesh).
        study (Study): The study; the sensitivity runs on the adopted mesh are loaded
            from it.
        version (dict, optional): Library version of the runs (see loaded).

    Returns:
        pandas.DataFrame: parameter, level, qoi, effect_fine_pct, effect_coarse_pct,
            effect_change_pct (relative to the fine effect), judged (the fine effect is
            at least effect_min_pct), holds.
    """
    settings = study.protocol["sensitivity_mesh"]
    coarse = cycle_values_by_case(rows)
    fine = cycle_values_by_case(loaded(study, "sensitivity", version=version))
    base_key = ("base", None)

    table = []
    if base_key not in coarse or base_key not in fine:
        return pd.DataFrame(table)

    for case, coarse_values in coarse.items():
        if case == base_key or case not in fine:
            continue
        fine_values = fine[case]
        for qoi in sorted(set(coarse_values) & set(fine_values)):
            if qoi not in fine[base_key] or qoi not in coarse[base_key]:
                continue
            effect_fine = effect_pct(fine_values[qoi], fine[base_key][qoi])
            effect_coarse = effect_pct(coarse_values[qoi], coarse[base_key][qoi])
            if effect_fine is None or effect_coarse is None:
                continue

            judged = abs(effect_fine) >= float(settings["effect_min_pct"])
            change = None
            holds = True
            if judged:
                change = 100.0 * abs(effect_coarse - effect_fine) / abs(effect_fine)
                holds = change <= float(settings["effect_change_max_pct"])

            table.append(dict(parameter=case[0], level=case[1], qoi=qoi,
                              effect_fine_pct=effect_fine, effect_coarse_pct=effect_coarse,
                              effect_change_pct=change, judged=judged, holds=holds))
    return pd.DataFrame(table)


def step_report(study, step, zones=None, version=None):
    """
    Report of a step from the runs on disk.

    Args:
        study (Study): The study.
        step (str): The step.
        zones (list[str], optional): Zones; every zone of the case when None.
        version (dict, optional): Library version of the runs (see loaded).

    Returns:
        tuple: (table, extra); extra is the iteration error table of the cycle step, the
            status of each run of the mesh step, else None.

    Raises:
        ValueError: Unknown step.
    """
    crit, crit_abs = study.protocol["criteria"], study.protocol["absolute"]
    rows = loaded(study, step, zones, version)

    if not rows:
        return pd.DataFrame(), None
    if step == "integrator":
        return integrator(rows), None
    if step == "scheme":
        return scheme(rows, crit), None
    if step == "mesh":
        return mesh(rows, crit, crit_abs, study), mesh_runs(rows)
    if step == "tolerance":
        return tolerance(rows, crit, crit_abs, study), None
    if step == "loop_gain":
        return loop_gain(rows, study), None
    if step == "cycle":
        return cycle(rows, crit, crit_abs)
    if step == "sensitivity":
        return sensitivity(rows, study), None
    if step == "sensitivity_mesh":
        return sensitivity_mesh(rows, study, version), None
    raise ValueError(step)


def save(study, step, table, extra=None, decision=None):
    """
    Save the report of a step in reports/: <step>.csv, the extra table
    (<step>_runs.csv for the mesh, <step>_iteration.csv for the cycle) and
    <step>_decision.json.

    Args:
        study (Study): The study.
        step (str): The step.
        table (pandas.DataFrame): Table of the step.
        extra (pandas.DataFrame, optional): Second table of the step.
        decision (dict, optional): Decisions of the step.

    Returns:
        str: The reports folder.
    """
    folder = study.file("reports")
    os.makedirs(folder, exist_ok=True)

    table.to_csv(os.path.join(folder, f"{step}.csv"), index=False)

    if isinstance(extra, pd.DataFrame):
        if step == "mesh":
            extra_name = "runs"
        else:
            extra_name = "iteration"
        extra.to_csv(os.path.join(folder, f"{step}_{extra_name}.csv"), index=False)

    if decision is not None:
        with open(os.path.join(folder, f"{step}_decision.json"), "w") as fh:
            json.dump(decision, fh, indent=2, default=str)

    return folder
