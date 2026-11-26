"""
A priori analysis of a zone, before any refinement.
"""
import numpy as np

from pyMBTSA import models as zm
from pyMBTSA.properties.fluids import liquid_properties, liquid_table


PE_MESH_MAX = 2.0
CELLS_MIN = 2.0

FIELDS = {3: ("Ts", "Tt", "Tf"),
          5: ("C_CO2", "q_CO2", "q_N2", "Tg", "Ts"),
          7: ("C_CO2", "q_CO2", "q_N2", "Tg", "Ts", "Tf", "Tw")}


def node_spacing(z):
    """
    Spacing at each node: the larger of its two neighboring spacings.

    Args:
        z (np.ndarray): Node positions [m].

    Returns:
        np.ndarray: Δz at each node [m].
    """
    dz = np.diff(z)
    return np.maximum(np.r_[dz[0], dz], np.r_[dz, dz[-1]])


def steepest_steps(y, z, N):
    """
    Largest change between neighboring nodes of each field of the state.

    Args:
        y (array-like): State, n_blocks × N, flattened.
        z (np.ndarray): Node positions [m].
        N (int): Number of nodes.

    Returns:
        dict: {field: {"step_frac", "z_m", "range"}}: the largest |Δ| over the range of
            the field, where it occurs, and the range.
    """
    blocks = np.asarray(y, dtype=float).reshape(-1, N)
    out = {}
    for name, f in zip(FIELDS[blocks.shape[0]], blocks):
        rng = float(f.max() - f.min())
        j = np.abs(np.diff(f))
        i = int(j.argmax())
        out[name] = dict(step_frac=float(j[i] / rng) if rng > 0 else 0.0,
                         z_m=float(0.5 * (z[i] + z[i + 1])), range=rng)
    return out


def capacity_ratio(d, zone, b, Tf_mean_K=None):
    """
    Heat capacity ratio of the solid and the exchanger liquid, ṁ_s·cp_s / (ṁ_f·cp_f).

    Args:
        d (dict | None): Checked input of the case.
        zone (str): Zone name.
        b (ZoneBuild): Zone build (cycle.zones).
        Tf_mean_K (float, optional): Liquid temperature for its properties [K]; the inlet
            temperature when None.

    Returns:
        float | None: The ratio; None without input, without a liquid or without its flow.
    """
    if d is None:
        return None
    f = d[zone].get("fluid")
    if not isinstance(f, dict) or f.get("name") not in d.get("fluids", {}):
        return None
    if d["fluids"][f["name"]].get("phase") != "liquid":
        return None
    from pyMBTSA.cycle.zones import solid_flow_kg_s
    table = liquid_table(d["fluids"][f["name"]], f["name"])
    T = Tf_mean_K if Tf_mean_K is not None else float(b.params.inputs.Tf_in)
    _, rho, _, cp = (float(v) for v in liquid_properties(table, T))
    if "flow_kg_s" in f:
        m_f = float(f["flow_kg_s"])
    elif "flow_m3_h" in f:
        m_f = float(f["flow_m3_h"]) / 3600.0 * rho
    else:
        return None
    return solid_flow_kg_s(d) * float(b.params.particle.cps) / (m_f * cp)


def zone_numbers(b, y, d=None) -> dict:
    """
    A priori numbers of a zone on one of its states.

    Args:
        b (ZoneBuild): Zone build (cycle.zones).
        y (array-like): State of the zone, e.g. sol.ys[-1].
        d (dict, optional): Checked input of the case; adds the capacity ratio of the
            liquid.

    Returns:
        dict: Mesh, residence time, steepest steps and capacity ratio; for a zone with
            gas also velocities, D_ax, Pe, PeΔ, k_LDF, Da and the layer thicknesses.

    Raises:
        ValueError: The zone does not hold the dry binary CO2/N2.
    """
    from pyMBTSA.convergence_study.qois import require_dry_binary
    require_dry_binary(b)
    y = np.asarray(y, dtype=float)
    N, L = b.N, float(b.L)
    z = np.asarray(b.params.geometry.z, dtype=float)
    t_res = L / abs(float(b.vs))
    out = dict(zone=b.zone, N=N, L_m=L, t_res_s=t_res, vs_mm_s=abs(float(b.vs)) * 1e3,
               dz_min_mm=1e3 * float(np.diff(z).min()), dz_max_mm=1e3 * float(np.diff(z).max()))
    steps = steepest_steps(y, z, N)
    out["steps"] = steps
    Tf_mean = float(np.mean(y.reshape(-1, N)[5])) if y.size == 7 * N else None
    out["capacity_solid_over_liquid"] = capacity_ratio(d, b.zone, b, Tf_mean)
    if b.spec.gas == "none":
        return out

    _, aux = zm.compute_derivatives(y, b.params, 0.0, b.spec, return_aux=True)
    v = np.abs(np.asarray(aux["v"], dtype=float))
    Dax = np.asarray(aux["Dax"]["CO2"], dtype=float)
    k = np.asarray(aux["k_ldf"], dtype=float)
    pe_mesh = v * node_spacing(z) / Dax
    i = int(pe_mesh.argmax())
    layer = 2.0 * Dax / np.maximum(v, 1e-300)
    j = int(layer.argmin())
    out.update(
        v_gas_median_m_s=float(np.median(v)), v_gas_min_m_s=float(v.min()),
        v_gas_max_m_s=float(v.max()), Dax_median_m2_s=float(np.median(Dax)),
        Pe_bed=float(np.median(v) * L / np.median(Dax)),
        dispersion_layer_mm=1e3 * float(layer[j]), dispersion_layer_z_m=float(z[j]),
        Pe_mesh_max=float(pe_mesh[i]), Pe_mesh_max_z_m=float(z[i]),
        N_uniform_Pe_mesh_2=int(np.ceil(1 + L * np.max(v / Dax) / PE_MESH_MAX)),
        k_ldf_inlet_1_s={"CO2": float(k[0, -1]), "N2": float(k[1, -1])},
        k_ldf_range_1_s={"CO2": (float(k[0].min()), float(k[0].max())),
                         "N2": (float(k[1].min()), float(k[1].max()))},
        Da={"CO2": float(k[0, -1] * t_res), "N2": float(k[1, -1] * t_res)},
        relaxation_layer_mm={"CO2": 1e3 * L / float(k[0, -1] * t_res),
                             "N2": 1e3 * L / float(k[1, -1] * t_res)},
    )
    return out


def expectations(n: dict) -> dict:
    """
    Mesh expected from the a priori numbers: the thinnest layer, where it is, how many
    nodes cross it, and the end to refine.

    Args:
        n (dict): Output of zone_numbers.

    Returns:
        dict: "layers", "limiting" (thinnest layer), "mesh" ("uniform" or
            "nonuniform"), "side" ("z0", "zL", "bi" or None) and "Pe_mesh_ok".
    """
    if "Pe_bed" not in n:
        return dict(limiting="none (thermal zone)", mesh="uniform", side=None)
    dz_end = {"z0": None, "zL": None}
    layers = []
    disp_end = "z0" if n["dispersion_layer_z_m"] < 0.5 * n["L_m"] else "zL"
    layers.append(("dispersion (Pe)", n["dispersion_layer_mm"], disp_end))
    relax = min(n["relaxation_layer_mm"].values())
    layers.append(("relaxation of the solid (Da)", relax, "zL"))
    dz = n["dz_max_mm"]
    refine = []
    rows = []
    for name, width, end in layers:
        cells = width / dz
        rows.append(dict(layer=name, width_mm=width, end=end, cells_at_N=cells))
        if cells < CELLS_MIN:
            refine.append(end)
    side = None
    if refine:
        side = "bi" if set(refine) == {"z0", "zL"} else refine[0]
    limiting = min(rows, key=lambda r: r["cells_at_N"])
    return dict(layers=rows, limiting=limiting["layer"],
                mesh="nonuniform" if side else "uniform", side=side,
                Pe_mesh_ok=n["Pe_mesh_max"] < PE_MESH_MAX)


def cycle_numbers(result, d=None) -> dict:
    """
    zone_numbers and expectations of every zone in the last pass of a cycle.

    Args:
        result (CycleResult): Result of Pipeline.run.
        d (dict, optional): Checked input of the case.

    Returns:
        dict: {zone: numbers}, each with its "expect".
    """
    out = {}
    for z, o in result.zones.items():
        n = zone_numbers(o["build"], o["solution"].ys[-1], d)
        n["expect"] = expectations(n)
        out[z] = n
    return out


def table(numbers: dict):
    """
    A priori numbers of several zones as a table.

    Args:
        numbers (dict): {zone: numbers} (cycle_numbers).

    Returns:
        pandas.DataFrame: One row per number, one column per zone.
    """
    import pandas as pd
    rows = {}
    for z, n in numbers.items():
        r = {k: v for k, v in n.items() if not isinstance(v, dict) and k != "zone"}
        for k in ("Da", "relaxation_layer_mm", "k_ldf_inlet_1_s"):
            for c, v in n.get(k, {}).items():
                r[f"{k}[{c}]"] = v
        for f, s in n["steps"].items():
            r[f"step[{f}]"] = s["step_frac"]
            r[f"range[{f}]"] = s["range"]
        e = n.get("expect")
        if e:
            r["expect_mesh"] = e["mesh"] + (f" ({e['side']})" if e.get("side") else "")
            r["limiting_layer"] = e["limiting"]
        rows[z] = r
    return pd.DataFrame(rows)
