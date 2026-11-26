"""
Decision rules of the procedure, fixed before anything runs.
"""
import re

from pyMBTSA.convergence_study.report import balance_limit_pct
from pyMBTSA.cycle import zones as zc


def integrator(table, protocol):
    """
    Per zone: the first solver of the protocol list (zone.integrator.solver) that
    completes the integration.

    Args:
        table (pandas.DataFrame): Integrator table (report.integrator).
        protocol (dict): The protocol.

    Returns:
        dict: {zone: decision}.
    """
    order = protocol["zone"]["integrator"]["solver"]
    out = {}

    for zone, g in table.groupby("zone", sort=False):

        completed = []
        for solver in order:
            if ((g.solver == solver) & (g.status == "ok")).any():
                completed.append(solver)

        cap = protocol["zone"]["integrator"].get("max_steps")
        within = f" within {int(cap)} steps" if cap else ""

        if not completed:
            out[zone] = {"stop": f"no solver completes the integration{within}"}
            continue

        chosen = completed[0]
        why = f"{chosen} completes"

        before = order[:order.index(chosen)]
        if before:
            why += f"; {', '.join(before)} does not{within}"

        out[zone] = {"adopt": {"solver": chosen}, "why": why}
    return out


def scheme(table, protocol):
    """
    Per zone: the first scheme of the protocol list (zone.scheme, the order is the
    preference) that gives physical profiles. Schemes the zone does not accept (not
    applicable, e.g. df where the gas moves with the solid) are skipped.

    Args:
        table (pandas.DataFrame): Scheme table (report.scheme).
        protocol (dict): The protocol.

    Returns:
        dict: {zone: decision}.
    """
    preference = protocol["zone"]["scheme"]
    out = {}

    for zone, g in table.groupby("zone", sort=False):

        not_applicable = g[g.status == "not_applicable"].scheme.tolist()
        note = ""
        if not_applicable:
            note = f" ({', '.join(not_applicable)} not applicable to this zone)"

        chosen = None
        not_physical = []
        for entry in preference:
            rows = g[g.scheme == entry["scheme"]]
            if entry.get("limiter"):
                rows = rows[rows.limiter == entry["limiter"]]

            if rows.physical.any():
                chosen = entry
                break
            if len(rows) and entry["scheme"] not in not_applicable:
                not_physical.append(entry["scheme"])

        if chosen is None:
            out[zone] = {"stop": "no scheme gives physical profiles" + note}
            continue

        why = f"{chosen['scheme']} physical"
        if not_physical:
            why = f"{', '.join(not_physical)} not physical, " + why
        out[zone] = {"adopt": dict(chosen), "why": why + note + balance_text(g, chosen, protocol)}
    return out


def balance_text(g, chosen, protocol) -> str:
    """
    Balance of the adopted scheme, for the decision text (a check, not deciding).

    The limits are those of report.balance_limit_pct: in vf, CO2 and energy must close to
    round-off.

    Args:
        g (pandas.DataFrame): Rows of the scheme table for one zone.
        chosen (dict): Adopted scheme entry of the protocol.
        protocol (dict): The protocol.

    Returns:
        str: e.g. "; balances close (worst 5.3e-07 %)", "; balances do NOT close (worst
            3.8 %; limit 1 %)", "; balances not checked (...)", or "" without balance
            columns.
    """
    if "balance_closes" not in g:
        return ""
    rows = g[g.scheme == chosen["scheme"]]
    if chosen.get("limiter"):
        rows = rows[rows.limiter == chosen["limiter"]]
    rows = rows[rows.physical]
    if not len(rows) or rows.balance_closes.isna().all():
        return "; balances not checked (the checker does not support this zone)"
    worst = float(rows.balance_worst_pct.max())
    crit = protocol["criteria"]
    if bool(rows.balance_closes.all()):
        return f"; balances close (worst {worst:.2g} %)"
    if chosen["scheme"] == "vf":
        return (f"; balances do NOT close (worst {worst:.2g} %): vf conserves CO2 and energy "
                f"by construction (limit {balance_limit_pct('vf', crit):g} %), this is a bug")
    return f"; balances do NOT close (worst {worst:.2g} %; limit {balance_limit_pct('df', crit):g} %)"


FAMILY = re.compile(r"tanh (\w+) beta=([\d.]+)")


def family_numerics(fam: str, N: int) -> dict:
    """
    Numerics of a mesh family at N, to adopt.

    Args:
        fam (str): "uniform" or "tanh <side> beta=<beta>" (report.family_key).
        N (int): Number of nodes.

    Returns:
        dict: e.g. {"N": 40, "mesh": "uniform"} or
            {"N": 40, "mesh": "nonuniform", "beta": 2.0, "mesh_side": "bi"}.
    """
    if fam == "uniform":
        return {"N": int(N), "mesh": "uniform"}
    side, beta = FAMILY.match(fam).groups()
    return {"N": int(N), "mesh": "nonuniform", "beta": float(beta), "mesh_side": side}


def broken_runs_text(runs, zone) -> str:
    """
    Runs of a zone that did not complete, as text, e.g. "N = 40 uniform failed".

    Args:
        runs (pandas.DataFrame | None): Status of each run of the mesh step
            (report.mesh_runs).
        zone (str): Zone name.

    Returns:
        str: The text; "" when every run completed.
    """
    if runs is None or not len(runs):
        return ""
    broken = runs[(runs.zone == zone) & (runs.status != "ok")]
    parts = []
    for _, r in broken.sort_values(["family", "N"]).iterrows():
        parts.append(f"N = {r.N} {r.family} {r.status}")
    if not parts:
        return ""
    return "; runs that did not complete: " + ", ".join(parts)


def mesh(table, protocol, runs=None):
    """
    Per zone: adopt the smallest mesh that passes, ask for a finer level, or stop.

    Args:
        table (pandas.DataFrame): GCI table of the step (report.mesh), one row per QoI
            and triplet.
        protocol (dict): The protocol (zone.mesh.N_max: the finest N allowed).
        runs (pandas.DataFrame, optional): Status of each run (report.mesh_runs), to say
            which meshes failed.

    Returns:
        dict: {zone: decision}.
    """
    n_max_allowed = int(protocol["zone"]["mesh"]["N_max"])

    zones = []
    if runs is not None and len(runs):
        zones = list(dict.fromkeys(runs.zone))
    if len(table):
        for z in table.zone:
            if z not in zones:
                zones.append(z)

    out = {}
    for z in zones:
        broken = broken_runs_text(runs, z)
        g = table[table.zone == z] if len(table) else table

        if not len(g):
            zone_runs = runs[runs.zone == z] if runs is not None and len(runs) else runs
            n_tried = int(zone_runs.N.max()) if zone_runs is not None and len(zone_runs) else 0
            finest_ok = zone_runs is not None and len(zone_runs) and \
                (zone_runs[zone_runs.N == n_tried].status == "ok").any()

            if finest_ok and 2 * n_tried <= n_max_allowed:
                out[z] = {"extend": [2 * n_tried],
                          "why": f"fewer than 3 completed meshes up to N = {n_tried}; "
                                 f"adding N = {2 * n_tried}" + broken}
            else:
                out[z] = {"stop": "no family has 3 completed meshes to judge" + broken}
            continue

        conds = set(g.condition)
        passing = []
        for (fam, n), h in g.groupby(["family", "N_fine"]):
            in_every_condition = set(h.condition) == conds
            every_qoi_passes = all(hh.accepted.all() for _, hh in h.groupby("condition"))
            if in_every_condition and every_qoi_passes:
                passing.append((int(n), fam != "uniform", fam, h))

        if passing:
            n, _, fam, h = min(passing, key=lambda x: (x[0], x[1], x[2]))
            worst = h[h.judged == "GCI"].sort_values("gci_pct").tail(1)
            largest = ""
            if len(worst):
                largest = f"; largest GCI {worst.gci_pct.iloc[0]:.2g} % ({worst.qoi.iloc[0]})"
            out[z] = {"adopt": family_numerics(fam, n),
                      "why": f"{fam}, N = {n}: every QoI passes in {sorted(conds)}{largest}"
                             + broken}
            continue

        failing = g[~g.accepted.astype(bool)]
        n_finest = int(g.N_fine.max())
        failing_qois = failing[failing.N_fine == failing.N_fine.max()].qoi.unique().tolist()[:4]

        if 2 * n_finest <= n_max_allowed:
            out[z] = {"extend": [2 * n_finest],
                      "why": f"no family passes up to N = {n_finest} (e.g. {failing_qois}); "
                             f"adding N = {2 * n_finest}" + broken}
        else:
            out[z] = {"stop": f"no family passes up to N = {n_finest}, and N = {2 * n_finest} "
                              f"is above N_max = {n_max_allowed} (e.g. {failing_qois})" + broken}
    return out


def tolerance(table, protocol, d):
    """
    Per zone and parameter (rtol, atol, steady_rtol): keep the production value
    (decisions.keep_tolerance, else the input) while it is on the plateau in every
    condition; off it, the loosest of the tighter levels that are on it; none: stop.
    The tolerance is never loosened. The steady-state stop is one value for every zone:
    the tightest any zone asks.

    Args:
        table (pandas.DataFrame): Tolerance table (report.tolerance).
        protocol (dict): The protocol.
        d (dict): Input of the case (its steady_rtol, when the zones stop at steady
            state).

    Returns:
        dict: {zone: decision}.
    """
    keep = dict(protocol["decisions"]["keep_tolerance"])
    if zc.steady_stop(d):
        keep.setdefault("steady_rtol", float(d["numerics"]["steady_rtol"]))

    out = {}
    steady = {}

    for zone, g in table.groupby("zone", sort=False):
        adopt, why = {}, []
        stopped = False

        for parameter, h in g.groupby("parameter"):

            on_plateau = set()
            for level, hh in h.groupby("level"):
                if hh.on_plateau.all() and set(hh.condition) == set(h.condition):
                    on_plateau.add(level)

            current = float(keep.get(parameter, min(h.level)))

            if current in on_plateau:
                choice = current
                why.append(f"{parameter} {current:g} on the plateau")
            else:
                tighter = sorted(x for x in on_plateau if x < current)
                if not tighter:
                    out[zone] = {"stop": f"{parameter}: no level on the plateau below {current:g}"}
                    stopped = True
                    break
                choice = tighter[-1]
                why.append(f"{parameter} {current:g} off the plateau: {choice:g}")

            if parameter == "steady_rtol":
                steady[zone] = choice
            else:
                adopt[parameter] = choice

        if not stopped:
            out[zone] = {"adopt": adopt, "why": "; ".join(why)}

    if steady:
        tightest = min(steady.values())
        for zone in out:
            if "adopt" in out[zone]:
                out[zone]["adopt"]["steady_rtol"] = tightest
    return out


def cycle(table, iteration=None, N=None, N_max=None):
    """
    Decision of the cycle step.

    Every QoI passes on the finest triplet of coarsening levels: adopt {} (nothing new,
    it confirms). A QoI that does not pass still passes when both of its changes across
    that triplet are smaller than its iteration error: the mesh then moves it less than
    the tear tolerances do, so no order can be observed (and none is needed).

    When some QoI does not pass and doubling the N of every zone stays within N_max:
    refine (the zones alone pass, but the cycle feeds the error of one zone into the
    next; the finer level is checked on the next triplet, the coarser runs being reused).
    Otherwise: stop, with the QoIs that do not pass.

    Args:
        table (pandas.DataFrame): Cycle table (report.cycle).
        iteration (pandas.DataFrame, optional): Iteration error table of the cycle step
            (qoi, change_abs).
        N (dict, optional): {zone: N} adopted (the finest level of the table); None
            disables refining.
        N_max (int, optional): Largest N allowed (zone.mesh.N_max).

    Returns:
        dict: {"cycle": decision}.
    """
    if table is None or not len(table):
        return {"cycle": {"stop": "no cycle levels to judge"}}

    finest = table[table.N_fine == table.N_fine.max()]
    failing = finest[~finest.accepted.astype(bool)].qoi.tolist()

    below_iteration = qois_below_iteration_error(table, failing, iteration)
    failing = [qoi for qoi in failing if qoi not in below_iteration]
    if failing:
        triplet = finest.triplet.iloc[0]
        if N and N_max and max(N.values()) * 2 <= N_max:
            refined = {zone: 2 * n for zone, n in N.items()}
            return {"cycle": {"refine": refined,
                              "why": f"the cycle does not pass on {failing[:6]} on the "
                                     f"triplet {triplet}: N doubled in every zone"}}
        return {"cycle": {"stop": f"the cycle does not pass on {failing[:6]}"}}

    if below_iteration:
        why = ("every other cycle QoI passes on the finest triplet; "
               + "; ".join(below_iteration.values()))
    else:
        why = "every cycle QoI passes on the finest triplet"
    return {"cycle": {"adopt": {}, "why": why}}


def qois_below_iteration_error(table, qois, iteration):
    """
    QoIs whose two changes across the finest triplet are both smaller than their
    iteration error.

    Args:
        table (pandas.DataFrame): Cycle table (report.cycle), with change_abs and
            change_coarse_abs per triplet.
        qois (list[str]): QoIs to check (those that do not pass).
        iteration (pandas.DataFrame | None): Iteration error table (qoi, change_abs).

    Returns:
        dict: {qoi: text with both changes and the iteration error}.
    """
    if iteration is None or not len(iteration) or not qois:
        return {}

    iteration_error = dict(zip(iteration.qoi, iteration.change_abs.abs()))
    finest = table[table.N_fine == table.N_fine.max()]
    below = {}
    for qoi in qois:
        row = finest[finest.qoi == qoi]
        if qoi not in iteration_error or not len(row):
            continue
        change_fine = abs(float(row.change_abs.iloc[0]))
        change_coarse = abs(float(row.change_coarse_abs.iloc[0]))
        error = iteration_error[qoi]
        if max(change_fine, change_coarse) < error:
            below[qoi] = (f"{qoi} below the iteration error (mesh changes "
                          f"{change_coarse:.2g} and {change_fine:.2g} on "
                          f"{row.triplet.iloc[0]}, tear tightened {error:.2g})")
    return below


def sensitivity_mesh(table, protocol):
    """
    Whether the adopted mesh holds for the moved inputs of the sensitivity step: the
    effect of each checked case changes by less than effect_change_max_pct when the mesh
    is coarsened. A check reported in the text: nothing is adopted and nothing stops.

    Args:
        table (pandas.DataFrame): sensitivity_mesh table (report.sensitivity_mesh).
        protocol (dict): The protocol.

    Returns:
        dict: {"sensitivity": {"why": text}}.
    """
    limit = protocol["sensitivity_mesh"]["effect_change_max_pct"]
    if table is None or not len(table):
        return {"sensitivity": {"why": "no sensitivity case to compare"}}

    judged = table[table.judged.astype(bool)]
    if not len(judged):
        return {"sensitivity": {"why": "no checked case moves a cycle QoI by more than "
                                       f"{protocol['sensitivity_mesh']['effect_min_pct']} %"}}

    worst = judged.loc[judged.effect_change_pct.astype(float).idxmax()]
    worst_text = (f"{worst.parameter} {worst.level}, {worst.qoi}: "
                  f"{worst.effect_change_pct:.2g} %")
    failing = judged[~judged.holds.astype(bool)]
    if len(failing):
        return {"sensitivity": {"why": f"the effect changes with the mesh beyond {limit} % "
                                       f"in {len(failing)} case(s) (worst {worst_text}): "
                                       "the sensitivity needs a finer mesh"}}
    return {"sensitivity": {"why": f"the effect changes with the mesh by less than {limit} % "
                                   f"(worst {worst_text}): the adopted mesh holds for the "
                                   "moved inputs"}}


def loop_gain(table, protocol):
    """
    Per water circuit: the gain G of the loop. With |G| below loop_gain.gain_max, the
    criteria of its two zones are multiplied by (1 - |G|) in the mesh and tolerance steps
    (an error of one comes back amplified 1/(1 - G)). Otherwise: stop.

    Args:
        table (pandas.DataFrame): loop_gain table (report.loop_gain).
        protocol (dict): The protocol.

    Returns:
        dict: {"circuit <name>": decision}; a decision without stop has "factors":
            {zone: 1 - |G|}.
    """
    gain_max = float(protocol["zone"]["loop_gain"]["gain_max"])
    out = {}
    if table is None or not len(table) or "circuit" not in table:
        return out

    circuits = table[table["circuit"].notna()]
    for _, row in circuits.iterrows():
        key = f"circuit {row['circuit']}"
        G = float(row["gain"])
        factor = 1.0 - abs(G)

        if abs(G) >= gain_max:
            out[key] = {"stop": f"G = {G:.3g} ({row['zone_a']} x {row['zone_b']}): |G| >= "
                                f"{gain_max:g}, an error comes back {1 / max(factor, 1e-12):.3g} "
                                "times; the circuit needs a look before the mesh"}
            continue

        out[key] = {"factors": {row["zone_a"]: factor, row["zone_b"]: factor},
                    "why": f"G = {G:.3g} ({row['zone_a']} x {row['zone_b']}): an error comes "
                           f"back {1 / factor:.3g} times; the mesh and tolerance criteria of "
                           f"both zones times {factor:.3g}"}
    return out
