"""
The pipeline of a case.
"""
import logging
import os
import time
from dataclasses import dataclass

import numpy as np

from pyMBTSA.analysis.metrics import (co2_mole_fraction, recovery_exact,
                                      recovery_from_compositions, recovery_linear)
from pyMBTSA.cycle import results, zones as zc
from pyMBTSA.cycle.case import CaseError, read_case
from pyMBTSA.properties.fluids import liquid_properties, liquid_table
from pyMBTSA.properties.gas import species_cp
from pyMBTSA.tracking import Tracker
from pyMBTSA.utils.constants import MOLAR_MASS, R


log = logging.getLogger(__name__)
K = zc.K


@dataclass
class CycleResult:
    """
    Result of `Pipeline.run`.

    Attributes:
        converged (bool): The cyclic steady state was reached. False also without `numerics.tear`.
        passes (int): Passes run.
        zones (dict): Per zone, the last pass: `build`, `solution`, `profiles`, `solid_in`,
            `gas_in`, `inputs`, `gas` and `water`. `inputs` holds the arguments of
            `Pipeline.run_zone` that repeat the zone alone.
        tears (dict): Tear streams of the last pass.
        history (list): Per pass: `cycle`, `tears`, `changes` (None without `numerics.tear`),
            `metrics`, `time_s` and, with `numerics.timing_reps`, `timing`.
        metrics (dict): `{"cycle": {...}, <zone>: {...}}`.
        targets (dict): `{section: {key: (model, target)}}`, from the `targets` block.
        run_dir (str): Results folder. None when the run was not saved.
    """
    converged: bool
    passes: int
    zones: dict
    tears: dict
    history: list
    metrics: dict
    targets: dict
    run_dir: str = None


def stream(flow, amounts, T_K):
    """
    Gas stream from its molar flows.

    Args:
        flow (float): Total molar flow [mol/s].
        amounts (dict): `{species: molar flow [mol/s]}` of the explicit species.
        T_K (float): Temperature [K].

    Returns:
        dict: `{flow_mol_s, y_<sp>, T_K}`; the balance species is the rest.
    """
    out = dict(flow_mol_s=float(flow))
    for x, a in amounts.items():
        out[f"y_{x}"] = float(a / flow)
    out["T_K"] = float(T_K)
    return out


def stream_y(s, sp) -> list:
    """
    Mole fractions of a stream, balance species included.

    Args:
        s (dict): Stream with `y_<sp>` of the explicit species.
        sp (Species): Species of the case.

    Returns:
        list: Mole fractions in the order of `sp.gas`.
    """
    y = {x: s[f"y_{x}"] for x in sp.explicit}
    y_bal = 1.0 - y[sp.explicit[0]]
    for x in sp.explicit[1:]:
        y_bal = y_bal - y[x]
    y[sp.balance] = y_bal
    return [y[x] for x in sp.gas]


def cp_gas(s, sp):
    """
    Molar heat capacity of a stream at its temperature.

    Args:
        s (dict): Stream.
        sp (Species): Species of the case.

    Returns:
        float: cp [J/(mol·K)].
    """
    ys = stream_y(s, sp)
    cp = ys[0] * float(species_cp(s["T_K"], sp.data[0]))
    for y, g in zip(ys[1:], sp.data[1:]):
        cp = cp + y * float(species_cp(s["T_K"], g))
    return cp


def mix(streams, sp):
    """
    Adiabatic mixing of gas streams (ideal gas, cp of each stream at its own T).

    Args:
        streams (list): Streams; None and zero-flow entries are skipped.
        sp (Species): Species of the case.

    Returns:
        dict: The mixed stream.
    """
    streams = [s for s in streams if s is not None and s["flow_mol_s"] > 0.0]
    n = sum(s["flow_mol_s"] for s in streams)
    amounts = {x: sum(s["flow_mol_s"] * s[f"y_{x}"] for s in streams) for x in sp.explicit}
    C = [s["flow_mol_s"] * cp_gas(s, sp) for s in streams]
    T = sum(c * s["T_K"] for c, s in zip(C, streams)) / sum(C)
    return stream(n, amounts, T)


def feed_stream(d):
    """
    Feed stream of the input.

    Args:
        d (dict): The input.

    Returns:
        dict: Stream; a `flow_m3_h` is taken at the feed T and the pressure of the feed zone.
    """
    f, sp = d["feed"], zc.case_species(d)
    y, T = {x: float(f[f"y_{x}"]) for x in sp.explicit}, K + float(f["T_C"])
    if "flow_m3_h" in f:
        P = float(d[feed_zone(d)]["pressure_kPa"]) * 1e3
        n = float(f["flow_m3_h"]) / 3600.0 * P / (R * T)
    else:
        ys = stream_y({f"y_{x}": v for x, v in y.items()}, sp)
        M = ys[0] * MOLAR_MASS[sp.gas[0]]
        for v, x in zip(ys[1:], sp.gas[1:]):
            M = M + v * MOLAR_MASS[x]
        n = float(f["flow_kg_s"]) / M
    return stream(n, {x: n * v for x, v in y.items()}, T)


def feed_zone(d):
    """
    Zone whose gas inlet is the feed.

    Args:
        d (dict): The input.

    Returns:
        str: The zone.
    """
    return next(z for z in d["case"]["zones"] if zc.gas_block(d, z).get("inlet") == "feed")


def input_stream(g, sp):
    """
    Stream from a gas block of the input.

    Args:
        g (dict): Block with `flow_mol_s`, `y_<sp>` and `T_C`.
        sp (Species): Species of the case.

    Returns:
        dict: Stream.
    """
    n = float(g["flow_mol_s"])
    return stream(n, {x: n * float(g[f"y_{x}"]) for x in sp.explicit}, K + float(g["T_C"]))


def gas_in_block(s, sp, flow_key="flow_mol_s", flow=None) -> dict:
    """
    The `gas_in` of `run_zone` from a stream.

    Args:
        s (dict): Stream.
        sp (Species): Species of the case.
        flow_key (str): Key of the flow in the block.
        flow (float): Value of the flow. Default: the molar flow of `s`.

    Returns:
        dict: `{flow_key: ..., y_<sp>: ..., T_C: ...}`.
    """
    out = {flow_key: s["flow_mol_s"] if flow is None else flow}
    out.update({f"y_{x}": s[f"y_{x}"] for x in sp.explicit})
    out["T_C"] = s["T_K"] - K
    return out


def profiles(b, sol, solid_in):
    """
    Final axial profiles of a zone.

    Args:
        b (ZoneBuild): Build of the zone.
        sol (diffrax.Solution): Solution of the zone.
        solid_in (dict): Solid entering the zone; gives the loadings of a zone without gas.

    Returns:
        dict: `Cg_<sp>` and `y_<sp>` of the explicit species, `q_<sp>` of the adsorbing
            ones, `Tg`, `Ts` [K]; `Tf` and `Tw` (exchanger wall) when in the state.
    """
    blocks = np.asarray(sol.ys[-1]).reshape(-1, b.N)
    sp = b.spec.species
    if b.spec.gas == "none":
        Ts, Tw, Tf = blocks
        p = {f"q_{x}": np.full(b.N, solid_in[f"q_{x}"]) for x in sp.adsorbing}
        return dict(**p, Ts=Ts, Tf=Tf, Tw=Tw)
    named = dict(zip(b.spec.layout, blocks))
    Tg = named["Tg"]
    p = {}
    for x in sp.explicit:
        p[f"Cg_{x}"] = named[f"Cg_{x}"]
        p[f"y_{x}"] = named[f"Cg_{x}"] * R * Tg / b.P
    p.update({f"q_{x}": named[f"q_{x}"] for x in sp.adsorbing})
    p.update(Tg=Tg, Ts=named["Ts"])
    if b.spec.exchanger:
        p["Tf"], p["Tw"] = named["Tf"], named["T_hx"]
    return p


def solid_out(p, sp):
    """
    Solid leaving the bottom of a zone.

    Args:
        p (dict): Profiles of the zone.
        sp (Species): Species of the case.

    Returns:
        dict: `{T_K, q_<sp>}` and, in zones with gas, `Cg_<sp>` of the void gas carried.
    """
    s = dict(T_K=float(p["Ts"][0]))
    s.update({f"q_{x}": float(p[f"q_{x}"][0]) for x in sp.adsorbing})
    s.update({f"Cg_{x}": float(p[f"Cg_{x}"][0]) for x in sp.explicit if f"Cg_{x}" in p})
    return s


def zone_solid_out(d, z, p, solid_in, sp):
    """
    Solid leaving zone z, mixed with the bypassed solid under a partial contact.

    With a partial contact, the contacted solid (f) is mixed with the solid that crossed
    the zone unchanged (1 - f, at its inlet state): loadings and temperature are weighted
    by mass (same heat capacity of the solid; the heat capacity of the adsorbed phase is
    neglected). The void gas carried (Cg) is that of the contacted solid.

    Args:
        d (dict): The input.
        z (str): Zone.
        p (dict): Profiles of the zone.
        solid_in (dict): Solid entering the zone.
        sp (Species): Species of the case.

    Returns:
        dict: Solid state, as `solid_out`.
    """
    s = solid_out(p, sp)
    pc = zc.partial_contact(d, z)
    if pc is None:
        return s
    f = pc[1]
    s["T_K"] = f * s["T_K"] + (1.0 - f) * solid_in["T_K"]
    for x in sp.adsorbing:
        s[f"q_{x}"] = f * s[f"q_{x}"] + (1.0 - f) * solid_in[f"q_{x}"]
    return s


def bypass_outlet(d, z, gas, inflow, sp):
    """
    Gas outlet of zone z mixed with the gas bypass of a partial contact.

    The outlet of the zone (which saw only (1 - phi) of `inflow`) is mixed adiabatically
    with phi of `inflow`.

    Args:
        d (dict): The input.
        z (str): Zone.
        gas (dict): Output of `zone_gas`.
        inflow (dict): Gas stream entering the zone, or None.
        sp (Species): Species of the case.

    Returns:
        dict: `gas` with the mixed `outlet` and the unmixed `zone_outlet`; `gas` unchanged
            without a partial contact or a gas inlet.
    """
    pc = zc.partial_contact(d, z)
    if pc is None or inflow is None or gas["outlet"] is None:
        return gas
    phi = pc[0]
    bypass = dict(inflow, flow_mol_s=phi * inflow["flow_mol_s"])
    return dict(gas, outlet=mix([gas["outlet"], bypass], sp), zone_outlet=gas["outlet"])


def contacted_inflow(d, z, inflow):
    """
    Part of `inflow` that goes through zone z: (1 - phi) of it with a partial contact, all of it otherwise.

    Args:
        d (dict): The input.
        z (str): Zone.
        inflow (dict): Gas stream entering the zone, or None.

    Returns:
        dict: Stream, or None.
    """
    pc = zc.partial_contact(d, z)
    if pc is None or inflow is None:
        return inflow
    return dict(inflow, flow_mol_s=(1.0 - pc[0]) * inflow["flow_mol_s"])


def zone_gas(b, p, solid_in, ms, inflow):
    """
    Gas leaving a zone, from its species balances.

    The solid releases ms·(q_in − q_out) of each adsorbing species.

    Args:
        b (ZoneBuild): Build of the zone.
        p (dict): Profiles of the zone.
        solid_in (dict): Solid entering the zone.
        ms (float): Solid flow through the zone [kg/s].
        inflow (dict): Gas stream entering the zone, or None.

    Returns:
        dict: `outlet` (to `gas.outlet`) and `carried` (void gas leaving the bottom with
            the solid); each a stream or None.
    """
    sp = b.spec.species
    rel = {x: ms * (solid_in[f"q_{x}"] - p[f"q_{x}"][0]) for x in sp.adsorbing}
    gas, carried = b.spec.gas, None
    if gas == "none":
        return dict(outlet=None, carried=None)
    inp, ead = b.params.inputs, b.params.particle.ead

    def released_total(start):
        total = start
        for x in sp.adsorbing:
            total = total + rel[x]
        return total

    def plus_released(amount, x):
        return amount + rel[x] if x in sp.adsorbing else amount

    if gas == "inlet_bottom":
        n_in = inflow["flow_mol_s"]
        amounts = {x: plus_released(n_in * inflow[f"y_{x}"], x) for x in sp.explicit}
        outlet = stream(released_total(n_in), amounts, p["Tg"][-1])
    elif gas in ("closed_bottom", "bottom_with_solid"):
        D, Dc = 0.0, {x: 0.0 for x in sp.explicit}
        if gas == "bottom_with_solid":
            D = -ead * b.vs * b.P / (R * p["Tg"][0]) * b.A
            Dc = {x: D * p[f"y_{x}"][0] for x in sp.explicit}
            carried = stream(D, Dc, p["Tg"][0])
        total = rel[sp.adsorbing[0]]
        for x in sp.adsorbing[1:]:
            total = total + rel[x]
        outlet = stream(total - D, {x: rel.get(x, 0.0) - Dc[x] for x in sp.explicit},
                        p["Tg"][-1])
    else:
        top = gas == "top_with_solid"
        n_top = float(inp.F_top_mol_m2_s) * b.A if top else 0.0
        y_top = [float(v) for v in inp.y_top] if top else [0.0] * len(sp.explicit)
        amounts = {x: plus_released(n_top * y_top[i], x) for i, x in enumerate(sp.explicit)}
        outlet = stream(released_total(n_top), amounts, p["Tg"][0])
    return dict(outlet=outlet, carried=carried)


def zone_water(d, z, b, p):
    """
    Exchanger liquid of a zone: inlet and outlet temperatures and heat taken from the bed.

    Args:
        d (dict): The input.
        z (str): Zone.
        b (ZoneBuild): Build of the zone.
        p (dict): Profiles of the zone.

    Returns:
        dict: `{T_in_K, T_out_K, Q_W}`; `Q_W` [W] is negative when the liquid gives heat.
    """
    f = d[z]["fluid"]
    table = liquid_table(d["fluids"][f["name"]], f["name"])
    T_in, T_out = float(b.params.inputs.Tf_in), float(p["Tf"][-1])
    cp = 0.5 * (float(liquid_properties(table, T_in)[3]) + float(liquid_properties(table, T_out)[3]))
    return dict(T_in_K=T_in, T_out_K=T_out, Q_W=float(f["flow_kg_s"]) * cp * (T_out - T_in))


def initial_tears(d, zones):
    """
    Tear streams of the first pass, from the guesses of the input.

    Args:
        d (dict): The input.
        zones (list): Zones in the order of the solid.

    Returns:
        dict: `{solid, water, gas, recycle, purge}`.
    """
    sp = zc.case_species(d)
    tears = dict(solid=zc.solid_state(d, d["solid"]["initial"]),
                 water={}, gas={}, recycle=None, purge={})
    for c, (first, _) in zc.water_loops(d).items():
        tears["water"][c] = K + float(d[first]["fluid"]["T_in_guess_C"])
    for z in zones:
        src = zc.gas_block(d, z).get("inlet")
        if src in zones and zones.index(src) > zones.index(z):
            tears["gas"][z] = input_stream(d[z]["gas"]["inlet_guess"], sp)
        purge = zc.gas_block(d, z).get("purge") or {}
        if "from" in purge and zones.index(purge["from"]) > zones.index(z):
            tears["purge"][z] = {f"y_{x}": float(purge[f"y_{x}_guess"]) for x in sp.explicit}
    return tears


def purge_into(d, z, out, tears):
    """
    Purge entering zone z: fixed (`y_<sp>`) or with the composition of the outlet of zone `from`.

    Args:
        d (dict): The input.
        z (str): Zone.
        out (dict): Outputs of the zones already run in the pass.
        tears (dict): Tear streams of the pass.

    Returns:
        dict: Stream.
    """
    p, sp = d[z]["gas"]["purge"], zc.case_species(d)
    if "from" not in p:
        return input_stream(p, sp)
    src = p["from"]
    y = out[src]["gas"]["outlet"] if src in out else tears["purge"][z]
    return input_stream(dict(flow_mol_s=p["flow_mol_s"], T_C=p["T_C"],
                             **{f"y_{x}": y[f"y_{x}"] for x in sp.explicit}), sp)


def gas_into(d, z, zones, out, tears, A_ads):
    """
    Gas entering zone z in this pass.

    Args:
        d (dict): The input.
        z (str): Zone.
        zones (list): Zones in the order of the solid.
        out (dict): Outputs of the zones already run in the pass.
        tears (dict): Tear streams of the pass.
        A_ads (float): Flow area of the first zone [m²], for the feed velocity.

    Returns:
        tuple: `(gas_in, inflow)`: the `gas_in` of `run_zone` and the stream for the
            balance; each may be None.

    Raises:
        CaseError: A recycle meets a feed given in `flow_m3_h`.
    """
    g, sp = zc.gas_block(d, z), zc.case_species(d)
    src = g.get("inlet")
    if src == "feed" and "flow_m3_h" in d["feed"]:
        if tears["recycle"] is not None:
            raise CaseError("a recycle mixes with a feed given in flow_kg_s, not flow_m3_h")
        return None, feed_stream(d)
    if src == "feed":
        inflow = mix([feed_stream(d), tears["recycle"]], sp)
        P = float(d[z]["pressure_kPa"]) * 1e3
        u = inflow["flow_mol_s"] * R * inflow["T_K"] / (P * A_ads)
        return gas_in_block(inflow, sp, "velocity_m_s", u), inflow
    if src == "purge":
        s = purge_into(d, z, out, tears)
        return gas_in_block(s, sp), s
    if src in zones:
        s = out[src]["gas"]["outlet"] if src in out else tears["gas"][z]
        return gas_in_block(s, sp), s
    if g.get("top") == "feed":
        f = feed_stream(d)
        s = dict(f, flow_mol_s=float(g["top_feed_ratio"]) * f["flow_mol_s"])
        return gas_in_block(s, sp), s
    if g.get("top") == "moves_with_solid":
        s = out[zones[zones.index(z) - 1]]["gas"]["carried"]
        return gas_in_block(s, sp), None
    return None, None


def water_into_C(d, z, out, tears):
    """
    Inlet temperature of the exchanger liquid of zone z in this pass.

    Args:
        d (dict): The input.
        z (str): Zone.
        out (dict): Outputs of the zones already run in the pass.
        tears (dict): Tear streams of the pass.

    Returns:
        float: Temperature [°C].

    Raises:
        CaseError: No circuit gives the inlet.
    """
    f = d[z]["fluid"]
    if "T_in_C" in f:
        return float(f["T_in_C"])
    for c, (first, second) in zc.water_loops(d).items():
        if z == first:
            return tears["water"][c] - K
        if z == second:
            return out[first]["water"]["T_out_K"] - K
    raise CaseError(f"{z}.fluid: no circuit gives its inlet")


def one_pass(d, mat, zones, ms, tears, walls, on_zone=None):
    """
    One pass of the solid through the zones.

    Args:
        d (dict): The input.
        mat (Material): Adsorbent.
        zones (list): Zones in the order of the solid.
        ms (float): Solid flow [kg/s].
        tears (dict): Tear streams entering the pass.
        walls (dict): `{zone: wall profile}` of the previous pass.
        on_zone (Callable): Called as `on_zone(zone, out)` after each zone.

    Returns:
        tuple: `(out, new)`: per zone, the output of the pass, and the new tear streams.
    """
    A_ads = zc.zone_flow_area(d["equipment"][zones[0]])
    out, solid, sp = {}, tears["solid"], zc.case_species(d)
    for z in zones:
        kw = dict(solid_in=solid, wall_in=walls.get(z))
        gas_in, inflow = gas_into(d, z, zones, out, tears, A_ads)
        if gas_in is not None:
            kw["gas_in"] = gas_in
        if d[z]["fluid"] != "none":
            kw["water_T_C"] = water_into_C(d, z, out, tears)
        b, sol = zc.run_zone(d, z, mat, **kw)
        p = profiles(b, sol, solid)
        pc = zc.partial_contact(d, z)
        ms_z = ms if pc is None else pc[1] * ms
        gas = zone_gas(b, p, solid, ms_z, contacted_inflow(d, z, inflow))
        out[z] = dict(build=b, solution=sol, profiles=p, solid_in=solid, gas_in=inflow,
                      inputs={k: v for k, v in kw.items() if k != "wall_in"},
                      gas=bypass_outlet(d, z, gas, inflow, sp),
                      solid_out=zone_solid_out(d, z, p, solid, sp),
                      water=zone_water(d, z, b, p) if isinstance(d[z]["fluid"], dict)
                      and "flow_kg_s" in d[z]["fluid"] and "Tf" in p else None)
        if on_zone is not None:
            on_zone(z, out[z])
        solid = out[z]["solid_out"]
    new = dict(solid=solid, water={}, gas={}, recycle=None, purge={})
    for c, (_, second) in zc.water_loops(d).items():
        new["water"][c] = out[second]["water"]["T_out_K"]
    for z in tears["gas"]:
        new["gas"][z] = out[d[z]["gas"]["inlet"]]["gas"]["outlet"]
    for z in tears["purge"]:
        src = out[d[z]["gas"]["purge"]["from"]]["gas"]["outlet"]
        new["purge"][z] = {f"y_{x}": src[f"y_{x}"] for x in sp.explicit}
    rec = [out[z]["gas"]["outlet"] for z in zones if zc.gas_block(d, z).get("outlet") == "recycle"]
    if rec:
        new["recycle"] = mix(rec, sp)
    return out, new


def y_keys(s):
    """Keys `y_<sp>` of a stream."""
    return [k for k in s if k.startswith("y_")]


def gas_change(a, b, tol):
    """
    Largest change of a gas stream over its tolerance (flow, mole fractions, temperature).

    Args:
        a (dict): Previous stream, or None.
        b (dict): New stream.
        tol (dict): The `numerics.tear` block.

    Returns:
        float: Change/tolerance; inf when `a` is None.
    """
    if a is None:
        return np.inf
    return max([abs(a["flow_mol_s"] - b["flow_mol_s"]) / tol["gas_mol_s"]]
               + [abs(a[k] - b[k]) / tol["gas_y"] for k in y_keys(b)]
               + [abs(a["T_K"] - b["T_K"]) / tol["gas_T_K"]])


def tear_changes(old, new, tol):
    """
    Change of each tear stream over its tolerance.

    Args:
        old (dict): Tears entering the pass.
        new (dict): Tears leaving the pass.
        tol (dict): The `numerics.tear` block.

    Returns:
        dict: `{tear: change/tolerance}`; all ≤ 1 at the cyclic steady state.
    """
    s0, s1 = old["solid"], new["solid"]
    q_keys = [k for k in s1 if k.startswith("q_")]
    ch = {"solid": max([abs(s0["T_K"] - s1["T_K"]) / tol["solid_T_K"]]
                       + [abs(s0[k] - s1[k]) / tol["solid_q_mol_kg"] for k in q_keys])}
    for c in new["water"]:
        ch[f"water {c}"] = abs(old["water"][c] - new["water"][c]) / tol["water_K"]
    for z in new["gas"]:
        ch[f"gas into {z}"] = gas_change(old["gas"][z], new["gas"][z], tol)
    for z in new["purge"]:
        ch[f"purge into {z}"] = max(abs(old["purge"][z][k] - new["purge"][z][k]) / tol["gas_y"]
                                    for k in new["purge"][z])
    if new["recycle"] is not None:
        ch["recycle"] = gas_change(old["recycle"], new["recycle"], tol)
    return ch


def log_tears(k, t, ch, dt):
    """Logs the tear streams of pass k and its largest change."""
    s = t["solid"]
    q = "/".join(f"{s[x]:.4f}" for x in s if x.startswith("q_"))
    parts = [f"solid {s['T_K'] - K:.2f} °C, q {q}"]
    parts += [f"water {c} {T - K:.2f} °C" for c, T in t["water"].items()]

    def gas(g):
        y = "/".join(f"{g[x]:.4f}" for x in y_keys(g))
        return f"{g['flow_mol_s']:.1f} mol/s y {y} {g['T_K'] - K:.1f} °C"
    parts += [f"gas into {z} {gas(g)}" for z, g in t["gas"].items()]
    if t["recycle"] is not None:
        parts.append(f"recycle {gas(t['recycle'])}")
    line = f"pass {k} ({dt:.0f} s): " + "; ".join(parts)
    if ch:
        worst = max(ch, key=ch.get)
        line += f" | largest change/tol: {worst} {ch[worst]:.3g}"
    log.info(line)


def zone_metrics(d, z, o):
    """
    Metrics of one zone in a pass.

    Args:
        d (dict): The input.
        z (str): Zone.
        o (dict): Output of the zone in the pass.

    Returns:
        dict: Solid temperatures and loadings, gas mole fractions at the ends, gas outlet
            and, with an exchanger liquid, its duty and outlet temperature.
    """
    p, s, sp = o["profiles"], o["solid_in"], o["build"].spec.species
    so = o.get("solid_out") or solid_out(p, sp)
    m = dict(T_solid_in_C=s["T_K"] - K, T_solid_out_C=so["T_K"] - K,
             T_rise_C=float(p["Ts"].max()) - s["T_K"])
    m.update({f"q_{x}_out_mol_kg": so[f"q_{x}"] for x in sp.adsorbing})
    m.update({f"q_{x}_bottom_mol_kg": float(p[f"q_{x}"][0]) for x in sp.adsorbing})
    for x in sp.explicit:
        if f"y_{x}" in p:
            m.update({f"y_{x}_bottom": float(p[f"y_{x}"][0]), f"y_{x}_top": float(p[f"y_{x}"][-1]),
                      f"y_{x}_max": float(p[f"y_{x}"].max())})
    if o["gas"]["outlet"] is not None:
        m["gas_out_mol_s"] = o["gas"]["outlet"]["flow_mol_s"]
        m.update({f"gas_out_y_{x}": o["gas"]["outlet"][f"y_{x}"] for x in sp.explicit})
    if o["gas"]["carried"] is not None:
        m["gas_carried_mol_s"] = o["gas"]["carried"]["flow_mol_s"]
    if "Tf" in p:
        m["T_fluid_out_C"] = float(p["Tf"][-1]) - K
    if o["water"] is not None:
        m["heat_duty_MW"] = abs(o["water"]["Q_W"]) / 1e6
        m["T_water_out_C"] = o["water"]["T_out_K"] - K
    return m


def outlet_node(b):
    """
    Node of the gas outlet of a zone.

    Args:
        b (ZoneBuild): Build of the zone.

    Returns:
        int: -1 (top) when the gas rises, 0 (bottom) otherwise.
    """
    return -1 if b.spec.gas in ("inlet_bottom", "closed_bottom", "bottom_with_solid") else 0


def outlet_y(b, y, species=None, wet=False):
    """
    Mole fraction of an explicit species at the gas outlet node of a state.

    Args:
        b (ZoneBuild): Build of the zone.
        y (Array): State of the zone.
        species (str): Species. Default: the product species.
        wet (bool): Over the whole gas; by default on a dry basis (without the condensable
            species; for the dry binary, C_CO2/(C_CO2 + C_N2)).

    Returns:
        float: Mole fraction [-].
    """
    sp = b.spec.species
    x = species or sp.product
    blocks, i = np.asarray(y).reshape(-1, b.N), outlet_node(b)
    C = {e: float(blocks[b.spec.block(f"Cg_{e}"), i]) for e in sp.explicit}
    Tg = float(blocks[b.spec.block("Tg"), i])
    C_bal = b.P / (R * Tg)
    for e in sp.explicit:
        C_bal = C_bal - C[e]
    C[sp.balance] = C_bal
    others = [e for e in sp.gas if e != x and (wet or e not in sp.condensable)]
    rest = max(C[others[0]], 1e-12)
    for e in others[1:]:
        rest = rest + max(C[e], 0.0)
    return co2_mole_fraction(max(C[x], 1e-12), rest)


def dry_fraction(y: dict, x: str, sp) -> float:
    """
    Mole fraction of species x on a dry basis (without the condensable species).

    Args:
        y (dict): `{species: mole fraction}` of the explicit species.
        x (str): Species.
        sp (Species): Species of the case.

    Returns:
        float: Dry mole fraction [-].
    """
    rest = 1.0
    for c in sp.condensable:
        rest = rest - y[c]
    return y[x] / rest if sp.condensable else y[x]


def separation_metrics(d, out, zones):
    """
    Separation metrics from the vent outlet (y1) and the product outlet (y2).

    The metrics are the recovery (from y0, y1, y2; linear and exact, with y0 of the fresh
    feed), the time mean of y2 over the saved times, and the loading of the product species
    taken up in the feed zone and given off in the product zone. Mole fractions are on a
    dry basis; with condensable species the wet y1 and y2 are added (`_wet`).

    Args:
        d (dict): The input.
        out (dict): Outputs of the zones in the pass.
        zones (list): Zones in the order of the solid.

    Returns:
        dict: The metrics; empty unless exactly one zone vents and one gives the product.
    """
    vent = [z for z in zones if zc.gas_block(d, z).get("outlet") == "atmosphere"]
    prod = [z for z in zones if zc.gas_block(d, z).get("outlet") == "product"]
    if len(vent) != 1 or len(prod) != 1:
        return {}
    sp = zc.case_species(d)
    x = sp.product
    a, p = out[vent[0]], out[prod[0]]
    y0 = dry_fraction({e: float(d["feed"][f"y_{e}"]) for e in sp.explicit}, x, sp)
    y1 = outlet_y(a["build"], a["solution"].ys[-1])
    if zc.partial_contact(d, vent[0]) is not None:
        g = a["gas"]["outlet"]
        y1 = dry_fraction({e: g[f"y_{e}"] for e in sp.explicit}, x, sp)
    y2 = outlet_y(p["build"], p["solution"].ys[-1])
    a_out = a.get("solid_out") or solid_out(a["profiles"], sp)
    p_out = p.get("solid_out") or solid_out(p["profiles"], sp)
    m = {f"y_{x}_vent": y1, f"y_{x}_product": y2,
         f"{x}_recovery_pct": 100.0 * recovery_from_compositions(y0, y1, y2),
         f"{x}_recovery_linear_pct": 100.0 * recovery_linear(y0, y1),
         f"{x}_recovery_exact_pct": 100.0 * recovery_exact(y0, y1),
         f"delta_q_{x}_ads_mol_kg": a_out[f"q_{x}"] - a["solid_in"][f"q_{x}"],
         f"delta_q_{x}_des_mol_kg": a_out[f"q_{x}"] - p_out[f"q_{x}"]}
    if sp.condensable:
        m[f"y_{x}_vent_wet"] = outlet_y(a["build"], a["solution"].ys[-1], wet=True)
        m[f"y_{x}_product_wet"] = outlet_y(p["build"], p["solution"].ys[-1], wet=True)
    ts, ys = np.asarray(p["solution"].ts), np.asarray(p["solution"].ys)
    if len(ts) > 2:
        y2_t = np.array([outlet_y(p["build"], y) for y in ys])
        m[f"y_{x}_product_mean"] = float(np.trapezoid(y2_t, ts) / (ts[-1] - ts[0]))
    return {k: float(v) for k, v in m.items()}


def cycle_metrics(d, out, zones):
    """
    Cycle metrics of a pass.

    Purity, capture, productivity and duty of the product species, and the closure of the
    balance of each explicit species over the cycle: without the solid
    (`<sp>_balance_closure_pct`, zero at the cyclic steady state) and with what the solid
    accumulates in the pass, ms·(q leaving the last zone − q entering the first)
    (`<sp>_balance_closure_with_solid_pct`, zero in every pass for an adsorbing species).

    Args:
        d (dict): The input.
        out (dict): Outputs of the zones in the pass.
        zones (list): Zones in the order of the solid.

    Returns:
        dict: The metrics, with those of `separation_metrics`.
    """
    sp, ms = zc.case_species(d), zc.solid_flow_kg_s(d)
    x = sp.product
    feed = feed_stream(d)
    prod = [out[z]["gas"]["outlet"] for z in zones if zc.gas_block(d, z).get("outlet") == "product"]
    vent = [out[z]["gas"]["outlet"] for z in zones
            if zc.gas_block(d, z).get("outlet") == "atmosphere"]
    purge_in = [out[z]["gas_in"] for z in zones if zc.gas_block(d, z).get("inlet") == "purge"]
    purge_in += [out[z]["gas_in"] for z in zones if zc.gas_block(d, z).get("top") == "feed"]

    def flows(streams, e):
        return sum(s["flow_mol_s"] * s[f"y_{e}"] for s in streams)

    co2_feed = feed["flow_mol_s"] * feed[f"y_{x}"]
    co2_prod = flows(prod, x)
    co2_vent = flows(vent, x)
    co2_purge = flows(purge_in, x)
    n_prod = sum(s["flow_mol_s"] for s in prod)
    captured = co2_prod * MOLAR_MASS[x]
    heat = [-o["water"]["Q_W"] for z, o in out.items()
            if o["water"] is not None and "T_in_C" in d[z]["fluid"] and o["water"]["Q_W"] < 0]
    heat = sum(heat) if any(o["water"] is not None for o in out.values()) else None
    inventory = sum((1.0 - o["build"].params.particle.ead - o["build"].params.particle.xi_pack)
                    * o["build"].params.particle.rhos * zc.zone_flow_area(d["equipment"][z])
                    * o["build"].L for z, o in out.items())
    m = dict(**separation_metrics(d, out, zones))
    m[f"{x}_purity_pct"] = 100.0 * co2_prod / n_prod
    if sp.condensable:
        m[f"{x}_purity_dry_pct"] = 100.0 * co2_prod / (
            n_prod - sum(flows(prod, c) for c in sp.condensable))
    m.update({f"{x}_capture_pct": 100.0 * co2_prod / co2_feed,
              f"{x}_captured_kg_s": captured,
              f"productivity_kg{x}_t_h": captured * 3600.0 / (inventory / 1000.0),
              f"thermal_duty_MJ_kg{x}": None if heat is None else heat / captured / 1e6,
              f"{x}_balance_closure_pct": 100.0 * (co2_prod + co2_vent - co2_feed - co2_purge)
              / co2_feed,
              "sorbent_inventory_t": inventory / 1000.0})
    first, last = out[zones[0]]["solid_in"], out[zones[-1]]["solid_out"]
    for e in sp.explicit:
        e_feed = feed["flow_mol_s"] * feed[f"y_{e}"]
        e_out = flows(prod, e) + flows(vent, e)
        e_in = e_feed + flows(purge_in, e)
        if e != x:
            m[f"{e}_balance_closure_pct"] = (100.0 * (e_out - e_in) / e_feed if e_feed
                                             else float("nan"))
        if e in sp.adsorbing:
            acc = ms * (last[f"q_{e}"] - first[f"q_{e}"])
            m[f"{e}_balance_closure_with_solid_pct"] = (100.0 * (e_out + acc - e_in) / e_feed
                                                        if e_feed else float("nan"))
    return m


def compare_targets(d, metrics):
    """
    Compares the metrics with the `targets` block and logs the deviations.

    Args:
        d (dict): The input.
        metrics (dict): Metrics of the last pass.

    Returns:
        dict: `{section: {key: (model, target)}}`.
    """
    res = {}
    for sec, t in (d.get("targets") or {}).items():
        res[sec] = {k: (metrics[sec][k], float(v)) for k, v in t.items()}
        for k, (m, v) in res[sec].items():
            dev = f"{100.0 * (m - v) / v:+.1f} %" if v else ""
            log.info(f"  {sec:11s} {k:24s} model {m:10.4g}   target {v:10.4g}   {dev}")
    return res


def pass_metrics(d, out, zones):
    """Metrics of every zone and of the cycle in a pass, `{zone: {...}, "cycle": {...}}`."""
    m = {z: zone_metrics(d, z, out[z]) for z in zones}
    m["cycle"] = cycle_metrics(d, out, zones)
    return m


def run_cycle(case, out_dir: str = None, save: bool = True, tracker: Tracker = None) -> CycleResult:
    """
    Runs the coupled cycle of a pipeline (the body of `Pipeline.run`).

    Args:
        case (Pipeline): The case.
        out_dir (str): Parent of the results folder. Default: `numerics.output_dir`, else `results/`.
        save (bool): Writes every pass to a results folder (cycle/results.py).
        tracker (Tracker): Follows the run.

    Returns:
        CycleResult: The result.
    """
    d, zones = case.d, case.zones
    zc.check_runnable(d)
    tracker = tracker or Tracker()
    folder = None
    if save:
        folder = results.RunFolder(out_dir or d["numerics"].get("output_dir", "results"), d)
        case.log_parameters()
    try:
        tracker.start(d, folder.path if folder else None, zones, int(d["numerics"]["n_cycles"]))
        result = cycle_passes(case, folder, tracker)
    except Exception as e:
        if folder is not None:
            log.error(f"run stopped: {type(e).__name__}: {e}\n  partial results in {folder.path}")
        tracker.fail(e)
        raise
    finally:
        if folder is not None:
            folder.close()
    tracker.finish(result)
    return result


def cycle_passes(case, folder, tracker) -> CycleResult:
    """
    Repeats the pass until the tears converge or `numerics.n_cycles` passes have run.

    Args:
        case (Pipeline): The case.
        folder (RunFolder): Results folder, or None.
        tracker (Tracker): Follows the run.

    Returns:
        CycleResult: The result.
    """
    d, mat, zones = case.d, case.material, case.zones
    num = d["numerics"]
    n_cycles, tol = int(num["n_cycles"]), num.get("tear")
    ms = zc.solid_flow_kg_s(d)
    tears, walls = initial_tears(d, zones), {}
    log.info(f"cycle: {' → '.join(zones)}, solid {ms:g} kg/s, "
             + (f"at most {n_cycles} passes; tolerances "
                + ", ".join(f"{k} {v:g}" for k, v in tol.items()) if tol
                else f"{n_cycles} passes"))
    history, converged = [], False
    for k in range(1, n_cycles + 1):
        t0 = time.time()
        out, new = one_pass(d, mat, zones, ms, tears, walls,
                            on_zone=lambda z, o, k=k: tracker.zone_done(k, z, o))
        walls = {z: o["profiles"]["Tw"] for z, o in out.items() if "Tw" in o["profiles"]}
        ch = tear_changes(tears, new, tol) if tol else None
        metrics = pass_metrics(d, out, zones)
        entry = dict(cycle=k, tears=new, changes=ch, metrics=metrics, time_s=time.time() - t0)
        timing = {z: o["build"].timing for z, o in out.items() if o["build"].timing}
        if timing:
            entry["timing"] = timing
        history.append(entry)
        log_tears(k, new, ch, entry["time_s"])
        if folder is not None:
            results.save_pass(folder.path, k, out, entry)
        tracker.pass_done(entry)
        tears = new
        if ch is not None and max(ch.values()) <= 1.0:
            converged = True
            break
    if tol and not converged:
        log.warning(f"cycle: not converged in {k} passes (largest change/tol "
                    f"{max(ch.values()):.3g})")
    c, x = metrics["cycle"], zc.case_species(d).product
    state = ("converged" if converged else "NOT converged") if tol else "ran"
    line = f"cycle: {state} in {k} passes; "
    if f"{x}_recovery_pct" in c:
        line += (f"recovery {c[f'{x}_recovery_pct']:.2f} %, y_{x} product "
                 f"{c[f'y_{x}_product']:.4f}, ")
    log.info(line + f"purity {c[f'{x}_purity_pct']:.2f} %, capture {c[f'{x}_capture_pct']:.1f} %, "
             f"{c[f'{x}_captured_kg_s']:.2f} kg/s {x}, {x} balance "
             f"{c[f'{x}_balance_closure_pct']:+.2f} %")
    targets = compare_targets(d, metrics)
    if folder is not None:
        results.finish(folder.path, history, bool(num.get("save_figures", True)),
                       bool(num.get("save_animations", False)))
    return CycleResult(converged=converged, passes=k, zones=out, tears=tears, history=history,
                       metrics=metrics, targets=targets, run_dir=folder.path if folder else None)


class Pipeline:
    """
    One case: an input file, checked as a whole before anything runs.

    The pipeline runs the complete cycle with `run`, or one zone with `run_zone`.

    Args:
        source (str | dict): Path of the input file, or its dict from `read_case`.
        out_dir (str): Folder of the results of `run`. Default: `numerics.output_dir`, else
            `results/`.

    Attributes:
        d (dict): The checked input.
        zones (list): Zones of `case.zones`, in the order of the solid.
        material (Material): Adsorbent of the case.

    Raises:
        CaseError: The input file does not describe a valid case.

    Examples:
        Read a case, run the cycle and run one zone alone:

        >>> from pyMBTSA import Pipeline
        >>> case = Pipeline("inputs/mondino2022_activated_carbon.yaml")
        >>> result = case.run()
        >>> b, sol = case.run_zone("adsorption")
    """

    def __init__(self, source, out_dir: str = None):
        if isinstance(source, dict):
            d = source
            zc.check_zone_case(d)
        else:
            try:
                d = read_case(source)
                zc.check_zone_case(d)
            except CaseError as e:
                raise type(e)(f"{os.path.basename(source)}: {e}") from None
        self.d = d
        self.out_dir = out_dir
        self.zones = list(d["case"]["zones"])
        self.material = zc.material_of(d)
        self.log_parameters()

    def log_parameters(self):
        """Logs the case, material, model, numerics and the settings of each zone."""
        d, mat, num = self.d, self.material, self.d["numerics"]
        fit = d["case"]["isotherm"]
        log.info(f"case {d['case']['name']}: zones {self.zones}, solid "
                 f"{zc.solid_flow_kg_s(d):g} kg/s")
        log.info(f"  material {mat.name}: isotherm {fit} (fit {mat.isotherm_range_C} °C, "
                 f"{mat.isotherm_range_kPa} kPa), kinetics {d['material']['kinetics']['model']} "
                 f"(fit {mat.kinetics_range_C} °C)")
        log.info("  model: " + ", ".join(f"{k} {d['model'][k]}" for k in zc.MODEL_FIELDS))
        lim = f" {num['limiter']}" if num["scheme"] == "vf" else ""
        stop = (f"steady rtol {num['steady_rtol']:g} atol {num['steady_atol']:g}"
                if zc.steady_stop(d) else f"to t_final, {num['n_save']} saved times")
        log.info(f"  numerics: {num['scheme']}{lim}, {stop}")
        for z in self.zones:
            e, zd, zn = d["equipment"][z], d[z], zc.zone_numerics(d, z)
            eps = zc.zone_particle(e, mat).ead
            line = (f"  {z}: H {e['height_m']} m, A {zc.zone_flow_area(e):.4g} m², ε {eps:.4g}, "
                    f"N {num['N'][z]} {zn['mesh']}, {zn['solver']}, "
                    f"t_final {zn['t_final_over_t_res']:g}·t_res")
            if (zn["scheme"], zn["limiter"]) != (num["scheme"], num.get("limiter")):
                line += f", {zn['scheme']}" + (f" {zn['limiter']}" if zn["scheme"] == "vf" else "")
            if zd["gas"] != "none":
                line += f", P {zd['pressure_kPa']} kPa"
            if zd["fluid"] != "none":
                f = zd["fluid"]
                T = f.get("T_in_C", f.get("T_in_guess_C"))
                flow = f"{f['flow_kg_s']} kg/s" if "flow_kg_s" in f else f"{f['flow_m3_h']} m³/h"
                line += f", {f['name']} {flow} at {T} °C"
            if z in zc.GAS_ENDS and zd["gas"] != "none":
                end = zc.GAS_ENDS[z][0]
                line += f", gas {end}: {zd['gas'][end]}"
            log.info(line)

    def run_zone(self, zone: str, solid_in: dict = None, gas_in: dict = None,
                 water_T_C: float = None, tracker: Tracker = None):
        """
        Runs one zone until its profiles are steady.

        The streams not given are those of the zone run alone: `<zone>.solid_in_isolated`, the
        gas of `<zone>.gas` and the water of `<zone>.fluid`.

        Args:
            zone (str): Zone of `case.zones`.
            solid_in (dict): Solid entering the zone, `{"T_K": ..., "q_CO2": ..., "q_N2": ...}`.
            gas_in (dict): Gas entering the zone, with the keys of the gas block of the input file,
                such as `{"flow_mol_s": ..., "y_CO2": ..., "T_C": ...}`.
            water_T_C (float): Inlet temperature of the exchanger water, in °C.
            tracker (Tracker): Follows the run, as a cycle of one pass and one zone.

        Returns:
            tuple: `(b, sol)`. `b` is the build of the zone, with its mesh in `b.params.geometry.z`
                and its state layout in `b.spec.layout`. `sol` is the solution of the integrator,
                with the saved times in `sol.ts` and the states in `sol.ys`.

        Raises:
            CaseError: `zone` is not in `case.zones`.
            RuntimeError: The solver stops before the end without reaching the steady state.

        Examples:
            Run the desorption with a given solid inlet:

            >>> b, sol = case.run_zone("desorption", solid_in={"T_K": 385.0, "q_CO2": 0.35, "q_N2": 0.01})
        """
        if zone not in self.zones:
            raise CaseError(f"zone {zone!r} is not in case.zones {self.zones}")
        if tracker is None:
            return zc.run_zone(self.d, zone, self.material, solid_in=solid_in, gas_in=gas_in,
                               water_T_C=water_T_C)
        solid = solid_in or zc.isolated_solid(self.d, zone)
        tracker.start(self.d, None, [zone], 1)
        try:
            b, sol = zc.run_zone(self.d, zone, self.material, solid_in=solid, gas_in=gas_in,
                                 water_T_C=water_T_C)
        except Exception as e:
            tracker.fail(e)
            raise
        tracker.zone_done(1, zone, dict(build=b, solution=sol, profiles=profiles(b, sol, solid),
                                        solid_in=solid))
        tracker.finish(None)
        return b, sol

    def run(self, out_dir: str = None, save: bool = True, tracker: Tracker = None) -> CycleResult:
        """
        Runs the coupled cycle until the streams between zones stop changing.

        Each pass runs every zone in the order of the solid, with the outlets of the others. The
        run stops at the cyclic steady state or after `numerics.n_cycles` passes.

        Args:
            out_dir (str): Folder of the results. Default: the `out_dir` of the pipeline, else
                `numerics.output_dir`, else `results/`.
            save (bool): Writes the results folder.
            tracker (Tracker): Follows the run, for example `ClearMLTracker`.

        Returns:
            CycleResult: The last pass, the history of the passes and the metrics.

        Raises:
            CaseError: The case cannot run as a coupled cycle (for example, no `numerics.n_cycles`).
            RuntimeError: The solver of a zone stops before the end.

        Examples:
            Run the cycle and read the CO₂ capture:

            >>> result = case.run()
            >>> result.converged, result.passes
            >>> result.metrics["cycle"]["CO2_capture_pct"]
        """
        return run_cycle(self, out_dir=out_dir or self.out_dir, save=save, tracker=tracker)
