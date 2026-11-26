"""
Mesh convergence.
"""
import copy
import logging

import numpy as np

from pyMBTSA.utils.constants import GCI_FS


log = logging.getLogger(__name__)


def observed_order(eps21, eps32, r21, r32, itmax=200, tol=1e-10):
    """
    Observed order p (Celik et al., 2008, Eqs. 35-36).

        p = |ln|ε32/ε21| + q(p)| / ln(r21),   q(p) = ln((r21^p − s)/(r32^p − s))

    Closed form when r21 == r32; otherwise fixed-point iteration.

    Args:
        eps21 (float): Change between the medium and the finest mesh, φ1 − φ2.
        eps32 (float): Change between the coarsest and the medium mesh, φ2 − φ3.
        r21 (float): Refinement ratio N1/N2.
        r32 (float): Refinement ratio N2/N3.
        itmax (int): Maximum number of fixed-point iterations.
        tol (float): Tolerance on p of the iteration.

    Returns:
        tuple: `(p, flag)`, flag `ok`, `oscillatory`, or `degenerate` when p cannot be
            computed.
    """
    if eps21 == 0:
        return np.nan, "degenerate"
    ratio = eps32 / eps21
    if not np.isfinite(ratio):
        return np.nan, "degenerate"
    s = np.sign(ratio)
    base = np.log(r21)
    if abs(r21 - r32) < 1e-9:
        p = abs(np.log(abs(ratio))) / base
        return float(p), ("oscillatory" if s < 0 else "ok")
    p = abs(np.log(abs(ratio))) / base
    for _ in range(itmax):
        q = np.log((r21**p - s) / (r32**p - s))
        p_new = abs(np.log(abs(ratio)) + q) / base
        if abs(p_new - p) < tol:
            p = p_new
            break
        p = p_new
    return float(p), ("oscillatory" if s < 0 else "ok")


def gci_celik(ns_to_phi):
    """
    Grid convergence index of the finest mesh (Celik et al., 2008).

    With more than three meshes, the three finest are used.

    Args:
        ns_to_phi (dict): `{N: value}` of one quantity, on three meshes or more.

    Returns:
        dict | None: None with fewer than three meshes. Otherwise:

    | Key | Content |
    |---|---|
    | `p` | observed order |
    | `gci21` | GCI of the finest mesh, in % |
    | `gci32` | GCI of the medium mesh, in % |
    | `ratio` | asymptotic ratio, 1 in the asymptotic range |
    | `phi_ext` | Richardson extrapolation |
    | `e_a21` | relative change between the two finest meshes, in % |
    | `flag` | `ok`, `oscillatory`, or why the GCI could not be computed |
    | `N`, `phi` | meshes and values used, finest first |

    Examples:
        GCI of three values of one quantity:

        >>> g = gci_celik({50: 0.171193, 100: 0.169291, 200: 0.168354})
        >>> g["gci21"], g["p"], g["phi_ext"]
    """
    Ns = sorted(ns_to_phi)
    if len(Ns) < 3:
        return None
    N3, N2, N1 = Ns[-3], Ns[-2], Ns[-1]
    phi3, phi2, phi1 = ns_to_phi[N3], ns_to_phi[N2], ns_to_phi[N1]
    if not np.isfinite(phi1) or abs(phi1) < 1e-12:
        return None
    r21, r32 = N1 / N2, N2 / N3
    eps21, eps32 = phi1 - phi2, phi2 - phi3
    base = dict(N=(N1, N2, N3), phi=(phi1, phi2, phi3))
    if abs(eps21) < 1e-12 and abs(eps32) < 1e-12:
        return dict(p=np.nan, gci21=0.0, gci32=0.0, ratio=1.0, phi_ext=phi1,
                    e_a21=0.0, flag="converged (Δ≈0)", **base)
    p, flag = observed_order(eps21, eps32, r21, r32)
    if not np.isfinite(p) or p <= 0:
        return dict(p=p, gci21=np.nan, gci32=np.nan, ratio=np.nan, phi_ext=np.nan,
                    e_a21=abs(eps21 / phi1) * 100,
                    flag="non-monotonic / outside the asymptotic range", **base)
    phi_ext = (r21**p * phi1 - phi2) / (r21**p - 1.0)
    e_a21 = abs(eps21 / phi1)
    gci21 = GCI_FS * e_a21 / (r21**p - 1.0)
    e_a32 = abs(eps32 / phi2) if phi2 != 0 else np.nan
    gci32 = GCI_FS * e_a32 / (r32**p - 1.0)
    ratio = gci32 / (r21**p * gci21) if (np.isfinite(gci21) and gci21 != 0) else np.nan
    return dict(p=p, gci21=gci21 * 100, gci32=gci32 * 100, ratio=ratio,
                phi_ext=phi_ext, e_a21=e_a21 * 100, flag=flag, **base)


def default_criteria():
    """(criteria, absolute) of the default protocol of the convergence study."""
    from pyMBTSA.convergence_study.protocol import DEFAULT
    return DEFAULT["criteria"], DEFAULT["absolute"]


def gci_accepted(g, crit=None):
    """
    Verdict of a result of `gci_celik`.

    A result is accepted when the values do not change between meshes, or when
    `gci21 < gci_max_pct`, `abs(ratio - 1) < ratio_tol` and `p >= order_min`, or when
    `gci21 < gci_roundoff_pct`.

    Args:
        g (dict): Result of `gci_celik`.
        crit (dict): `criteria` of the convergence study protocol. Default: its defaults.

    Returns:
        tuple: `(accepted, flag)`.
    """
    if g is None:
        return False, "no GCI"
    crit = crit or default_criteria()[0]
    converged = str(g["flag"]).startswith("converged")
    within_criteria = (np.isfinite(g["gci21"])
                       and g["gci21"] < crit["gci_max_pct"]
                       and abs(g["ratio"] - 1) < crit["ratio_tol"]
                       and g["p"] >= crit["order_min"])
    roundoff = np.isfinite(g["gci21"]) and g["gci21"] < crit.get("gci_roundoff_pct", 0.0)
    flag = g["flag"]
    if roundoff and not within_criteria:
        flag = f'{flag}; p, ratio not judged (GCI < {crit["gci_roundoff_pct"]:g} %)'
    return bool(converged or within_criteria or roundoff), flag


def is_converged(g, crit=None) -> bool:
    """
    True when a result of `gci_celik` passes the criteria of `gci_accepted`.

    Args:
        g (dict): Result of `gci_celik`.
        crit (dict): `criteria` of the convergence study protocol. Default: its defaults.

    Returns:
        bool
    """
    return gci_accepted(g, crit)[0]


def absolute_tol(qoi, crit_abs):
    """
    Absolute tolerance of a quantity, by the start of its name.

    Args:
        qoi (str): Name of the quantity, for example `q_CO2_out`.
        crit_abs (dict): `absolute` block of the convergence study protocol.

    Returns:
        float | None: The tolerance, or None when no prefix of `absolute.by_prefix` matches.
    """
    for prefix, tol in crit_abs["by_prefix"].items():
        if qoi.startswith(prefix):
            return float(tol)
    return None


def judge_triplet(qoi, series, values=None, crit=None, crit_abs=None) -> dict:
    """
    Verdict of one quantity on three meshes.

    A value near zero is judged by its change between the two finest meshes against the
    absolute tolerance. Any other value is judged by `gci_accepted`. The convergence study and
    `mesh_study` use this function.

    Args:
        qoi (str): Name of the quantity.
        series (dict): `{N: value}` on three meshes.
        values (dict): The same values as given to the GCI, with temperatures in K. Default:
            `series`.
        crit (dict): `criteria` of the protocol. Default: its defaults.
        crit_abs (dict): `absolute` of the protocol. Default: its defaults.

    Returns:
        dict: `qoi`, `N_fine`, `triplet`, `value_fine`, `change_abs`,
            `change_coarse_abs`, `judged` (`GCI` or `absolute`), `accepted`; `tol_abs` when
            judged by the absolute tolerance; the GCI values `p`, `gci_pct`, `ratio`,
            `flag`, `band_abs` when judged by the GCI.
    """
    if crit is None or crit_abs is None:
        d_crit, d_abs = default_criteria()
        crit, crit_abs = crit or d_crit, crit_abs or d_abs
    values = values or series
    n3, n2, n1 = sorted(series)[-3:]
    row = dict(qoi=qoi, N_fine=n1, triplet=f"{n3}-{n2}-{n1}", value_fine=series[n1],
               change_abs=series[n1] - series[n2],
               change_coarse_abs=series[n2] - series[n3])
    tol = absolute_tol(qoi, crit_abs)
    if tol is not None and abs(series[n1]) < crit_abs["near_zero_factor"] * tol:
        row.update(judged="absolute", tol_abs=tol,
                   accepted=bool(abs(row["change_abs"]) <= tol))
        return row
    g = gci_celik({n3: values[n3], n2: values[n2], n1: values[n1]})
    if g is None:
        row.update(judged="GCI", flag="no GCI", accepted=False)
        return row
    accepted, flag = gci_accepted(g, crit)
    band_abs = abs(g["gci21"] / 100 * values[n1]) if np.isfinite(g["gci21"]) else np.nan
    row.update(judged="GCI", p=g["p"], gci_pct=g["gci21"], ratio=g["ratio"], flag=flag,
               accepted=accepted, band_abs=band_abs)
    return row


def state_blocks(y, N, n):
    """Splits the state vector into `n` blocks of size N."""
    return [np.asarray(y[i * N:(i + 1) * N], dtype=float) for i in range(n)]


def trapezoid(f, z):
    """Trapezoidal integral of f over z."""
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(f, z))


def zone_qois(b, sol) -> dict:
    """
    Quantities of interest of the final profile of a zone.

    | Zone | Quantities |
    |---|---|
    | Adsorption | loading of each species where the solid leaves, integral of the CO₂ loading, largest solid temperature, gas temperature and `y_CO2` at the gas outlet, CO₂ removed from the gas |
    | Zones with exchanger | loading of each species where the solid leaves, integral of the CO₂ loading, solid temperature where it leaves, fluid temperature at `z = L`, `y_CO2` at the gas outlet |
    | Cooling without gas | solid, tube and fluid temperatures |

    Args:
        b (ZoneBuild): Build of the zone, from `Pipeline.run_zone`.
        sol (Solution): Solution of the zone, from `Pipeline.run_zone`.

    Returns:
        dict: `{name: value}`.
    """
    from pyMBTSA.cycle.pipeline import outlet_y
    N = b.N
    y = np.asarray(sol.ys[-1], dtype=float)
    z = np.asarray(b.params.geometry.z, dtype=float)
    n = y.size // N

    if b.spec.gas == "none":
        Ts, Tt, Tf = state_blocks(y, N, 3)
        return {
            "Ts(z=0) [K]": float(Ts[0]),
            "Tf(z=L) [K]": float(Tf[-1]),
            "Tt(z=0) [K]":       float(Tt[0]),
        }
    sp = b.spec.species
    blocks = dict(zip(b.spec.layout, state_blocks(y, N, n)))
    p = sp.product
    out = {f"q_{x}(z=0) [mol/kg]": float(blocks[f"q_{x}"][0]) for x in sp.adsorbing}
    out["int q dz [mol·m/kg]"] = trapezoid(blocks[f"q_{p}"], z)
    if not b.spec.exchanger:
        y_out = outlet_y(b, y)
        y_in = float(b.params.inputs.y_in[sp.explicit.index(p)])
        out.update({"Ts_max [K]": float(np.max(blocks["Ts"])),
                    "Tg(z=L) [K]": float(blocks["Tg"][-1]),
                    f"y_{p} outlet [-]": y_out,
                    "recovery [%]": (100.0 * (y_in - y_out) / y_in) if y_in else np.nan})
        return out
    out.update({"Ts(z=0) [K]": float(blocks["Ts"][0]), "Tf(z=L) [K]": float(blocks["Tf"][-1]),
                f"y_{p} outlet [-]": outlet_y(b, y)})
    return out


def mesh_study(case, solid_in=None, qoi_fn=None, verbose=True):
    """
    Runs one zone alone on several meshes and judges each quantity of interest.

    The zone and the meshes come from `numerics.mesh_study` of the case. The verdict uses the
    three finest meshes and the criteria of the convergence study.

    Args:
        case (Pipeline): The case, with `numerics.mesh_study: {zone, N: [...]}`.
        solid_in (dict): Solid entering the zone. Default: `<zone>.solid_in_isolated`.
        qoi_fn (callable): `f(b, sol)` returning `{name: value}`. Default: `zone_qois`.
        verbose (bool): Logs the progress and the table of the study.

    Returns:
        tuple: `(values, gcis)`. `values` is `{N: {name: value}}`. `gcis` is
            `{name: result of gci_celik}`, each with `judgement`, the result of
            `judge_triplet`.

    Raises:
        ValueError: The case has no `numerics.mesh_study`.

    Examples:
        Study the mesh of the adsorption on four meshes:

        >>> d = read_case("inputs/mondino2022_activated_carbon.yaml")
        >>> d["numerics"]["mesh_study"] = {"zone": "adsorption", "N": [50, 100, 200, 400]}
        >>> values, gcis = mesh_study(Pipeline(d))
    """
    from pyMBTSA.cycle.zones import run_zone

    ms = case.d["numerics"].get("mesh_study")
    if ms is None:
        raise ValueError("the input has no numerics.mesh_study block {zone, N: [...]}")
    zone, Ns = ms["zone"], sorted(int(n) for n in ms["N"])
    qoi_fn = qoi_fn or zone_qois
    values = {}
    for i, N in enumerate(Ns):
        d = copy.deepcopy(case.d)
        d["numerics"]["N"][zone] = N
        if verbose:
            log.info(f"\n{'='*70}\n  {zone.upper()} — N = {N}  ({i+1}/{len(Ns)})\n{'='*70}")
        b, sol = run_zone(d, zone, case.material, solid_in=solid_in)
        values[N] = qoi_fn(b, sol)

    names = list(next(iter(values.values())))
    gcis = {}
    for name in names:
        series = {N: values[N][name] for N in Ns}
        g = gci_celik(series) or {}
        g["judgement"] = judge_triplet(name, series)
        gcis[name] = g

    if verbose:
        print_report(zone, Ns, values, gcis)
    return values, gcis


def print_report(zone, Ns, values, gcis):
    """Prints the table of a mesh study: the value on each mesh, and the GCI and verdict of
    the three finest."""
    crit, _ = default_criteria()
    log.info("\n" + "=" * 86)
    log.info(f"  MESH CONVERGENCE — {zone.upper()}   (Celik 2008, Fs={GCI_FS}, "
             f"triplet N={Ns[-3:]})")
    log.info(f"  Accepted if  GCI_fine < {crit['gci_max_pct']:g}%,  |ratio − 1| < "
             f"{crit['ratio_tol']:g}  and  p ≥ {crit['order_min']:g}  "
             f"(GCI_fine < {crit['gci_roundoff_pct']:g}%: GCI alone)")
    log.info("=" * 86)
    header = f"  {'QoI':<24}" + "".join(f"{'N='+str(N):>14}" for N in Ns)
    log.info(header + f"{'p':>7}{'GCI%':>9}{'ratio':>8}  verdict")
    log.info("-" * 86)
    for name, g in gcis.items():
        line = f"  {name:<24}" + "".join(f"{values[N][name]:>14.6g}" for N in Ns)
        j = g["judgement"]
        if j["judged"] == "absolute":
            log.info(line + f"{'—':>7}{'—':>9}{'—':>8}  "
                     + ("CONVERGED" if j["accepted"] else "CHECK")
                     + f" (near zero: change {abs(j['change_abs']):.2g} vs {j['tol_abs']:g})")
            continue
        p, gci, ratio = (g.get(k, float("nan")) for k in ("p", "gci21", "ratio"))
        log.info(line + f"{p:>7.2f}{gci:>9.3f}{ratio:>8.3f}  "
                 + ("CONVERGED" if j["accepted"] else f"CHECK ({j['flag']})"))
    log.info("-" * 86)
    n_ok = sum(g["judgement"]["accepted"] for g in gcis.values())
    log.info(f"  {n_ok}/{len(gcis)} QoIs converged on mesh N={Ns[-1]}.")
    if n_ok < len(gcis):
        log.info("  A QoI outside the criterion is not 'almost there': either the triplet is")
        log.info("  not in the asymptotic range, or the fine mesh does not resolve it yet.")
    log.info("=" * 86)
