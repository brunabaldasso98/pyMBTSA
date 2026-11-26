"""
Mass and energy balance of one zone over the whole bed, for both spatial schemes.
"""
import dataclasses
import logging

import jax.numpy as jnp
import numpy as np

from pyMBTSA import models as zm
from pyMBTSA.utils.constants import R


log = logging.getLogger(__name__)


@dataclasses.dataclass
class Balance:
    """
    Result of `zone_balance`, as dicts of floats.

    Attributes:
        zone (str): Zone name.
        kind (str): `thermal` (no gas phase) or the gas boundary of the spec (`spec.gas`).
        scheme (str): Spatial scheme of the run.
        N (int): Number of nodes.
        mass (dict | None): `{species or "total": {term: value}}` [mol/(m²·s)], each gas
            species in the order of `species.gas`.
        energy (dict | None): `{term: value}` [W/m²].
        y_max (dict | None): Keys `state`, `z_state_m` and, with a trajectory, `trajectory`.
        gas_velocity (dict | None): Keys `min`, `max` [m/s], `fraction_against` and
            `expected_direction`.
    """
    zone: str
    kind: str
    scheme: str
    N: int
    mass: dict = None
    energy: dict = None
    y_max: dict = None
    gas_velocity: dict = None

    def as_rows(self) -> dict:
        """
        Flattens the balance into `{name: float}`, for CSV files and logged scalars.

        Returns:
            dict: Keys such as `mass_CO2_residual_relative` and `energy_residual_relative`.
        """
        out = {}
        for species, terms in (self.mass or {}).items():
            for name, value in terms.items():
                out[f"mass_{species}_{name}"] = value
        for name, value in (self.energy or {}).items():
            out[f"energy_{name}"] = value
        for name, value in (self.y_max or {}).items():
            out[f"y_max_{name}"] = value
        for name, value in (self.gas_velocity or {}).items():
            out[f"gas_velocity_{name}"] = value
        return out


def to_float(x):
    """
    JAX or NumPy scalar as a Python float.

    Args:
        x (float | jax.Array | numpy.ndarray): Scalar.

    Returns:
        float: Value.
    """
    return float(np.asarray(x))


def state_blocks(y, n_blocks):
    """
    State vector reshaped by blocks.

    Args:
        y (jax.Array): State vector.
        n_blocks (int): Number of state blocks.

    Returns:
        jax.Array: State, shape `(n_blocks, N)`.
    """
    y = jnp.asarray(y)
    return y.reshape(n_blocks, -1)


def pressure_at_nodes(params, N):
    """
    Pressure at the nodes: the pressure profile of the zone, or a uniform pressure [Pa].

    Args:
        params (object): Zone parameters.
        N (int): Number of nodes.

    Returns:
        jax.Array: Pressure, shape `(N,)` [Pa].
    """
    profile = getattr(params.inputs, "pressure_profile", None)
    if profile is None:
        return jnp.ones(N) * params.inputs.pressure_Pa
    return jnp.broadcast_to(jnp.asarray(profile), (N,))


def relative_or_nan(value, scale):
    """
    Ratio `value/|scale|`, or NaN when the scale is zero.

    Args:
        value (float): Numerator.
        scale (float): Scale.

    Returns:
        float: Relative value.
    """
    if abs(scale) > 0:
        return value / abs(scale)
    return float("nan")


def mass_terms(flux_z0, flux_zL, accumulation, exchange, zone_exchange):
    """
    Mass balance of one species over the bed.

    Args:
        flux_z0 (float | jax.Array): Signed flux at `z = 0`, gas and solid [mol/(m²·s)].
        flux_zL (float | jax.Array): Signed flux at `z = L`, gas and solid [mol/(m²·s)].
        accumulation (float | jax.Array): Integral over the bed of the time derivative of
            the inventory [mol/(m²·s)].
        exchange (float | jax.Array): Amount of the species the solid leaves in the bed,
            solid in - solid out [mol/(m²·s)].
        zone_exchange (float): Exchange of the zone, `sum(|exch_i|)`, the scale of the
            relative residual [mol/(m²·s)].

    Returns:
        dict: `flux_z0`, `flux_zL`, `accumulation`, `residual`, `exchange` and
            `residual_relative`.
    """
    residual = to_float(flux_z0 - flux_zL - accumulation)
    return dict(
        flux_z0=to_float(flux_z0),
        flux_zL=to_float(flux_zL),
        accumulation=to_float(accumulation),
        residual=residual,
        exchange=to_float(exchange),
        residual_relative=relative_or_nan(residual, to_float(zone_exchange)),
    )


def zone_kind(spec):
    """
    Kind of a zone: `thermal` without a gas phase, otherwise the gas boundary.

    Args:
        spec (ZoneSpec): Zone specification.

    Returns:
        str: `thermal` or `spec.gas`.
    """
    if spec.gas == "none":
        return "thermal"
    return spec.gas


GAS_DIRECTION = {"inlet_bottom": +1, "closed_bottom": +1, "bottom_with_solid": +1,
                 "closed_top": -1, "top_with_solid": -1}


def largest_mole_fraction(Cg, Tg, P):
    """
    Largest mole fraction `Cg/C_T` at the nodes, before the clip of the right-hand side.

    Args:
        Cg (jax.Array): Gas concentration of the species at each node [mol/m³].
        Tg (jax.Array): Gas temperature at each node [K].
        P (jax.Array): Pressure at each node [Pa].

    Returns:
        tuple: `(value, node)`, the largest mole fraction [-] and its node index.
    """
    y_CO2 = Cg / jnp.maximum(P / (R * Tg), 1e-12)
    node = int(jnp.argmax(y_CO2))
    return to_float(y_CO2[node]), node


def gas_zone_balance(y, params, spec):
    """
    Balance of the whole bed of a zone with a gas phase.

    The terms are those of `aux["balance"]`, from `models.zone_model.balance_terms`.

    Args:
        y (jax.Array): Zone state.
        params (object): Parameters of the run.
        spec (ZoneSpec): Zone specification of the run.

    Returns:
        tuple: `(mass, energy, y_max, gas_velocity)`, as in `Balance`.

    Raises:
        NotImplementedError: The gas boundary does not return the balance terms.
    """
    N = params.geometry.z.shape[0]
    n_blocks = zm.n_states(spec)
    sp = spec.species

    dy, aux = zm.compute_derivatives(y, params, 0.0, return_aux=True, spec=spec)
    if "balance" not in aux:
        raise NotImplementedError(f"the boundary {spec.gas_bc.name!r} does not return the "
                                  f"balance terms (it has no vf_end_fluxes)")
    terms = aux["balance"]
    blocks = dict(zip(spec.layout, state_blocks(y, n_blocks)))
    rates = dict(zip(spec.layout, state_blocks(dy, n_blocks)))
    Tg, dTg, dTs = blocks["Tg"], rates["Tg"], rates["Ts"]

    width = terms["cell_width"]
    porosity = terms["porosity"]
    solid_density = terms["solid_density"]
    Ct = aux["Ct"]

    dCt = -Ct / Tg * dTg
    dC = {x: rates[f"Cg_{x}"] for x in sp.explicit}
    dC_bal = dCt
    for x in sp.explicit:
        dC_bal = dC_bal - dC[x]
    dC[sp.balance] = dC_bal

    gas_end = {x: terms["gas_end"][x] for x in sp.explicit}
    gas_total_z0, gas_total_zL = terms["gas_total_end"]
    bal_z0, bal_zL = gas_total_z0, gas_total_zL
    for x in sp.explicit:
        bal_z0, bal_zL = bal_z0 - gas_end[x][0], bal_zL - gas_end[x][1]
    gas_end[sp.balance] = (bal_z0, bal_zL)

    solid_z0 = solid_density * terms["solid_q_end"][0]
    solid_zL = solid_density * terms["solid_q_end"][1]

    exchange = {x: solid_z0[i] - solid_zL[i] for i, x in enumerate(sp.adsorbing)}
    zone_exchange = abs(to_float(exchange[sp.adsorbing[0]]))
    for x in sp.adsorbing[1:]:
        zone_exchange = zone_exchange + abs(to_float(exchange[x]))

    mass, accumulation, flux_z0, flux_zL = {}, {}, {}, {}
    for x in sp.gas:
        acc = porosity * dC[x]
        f0, fL = gas_end[x]
        if x in sp.adsorbing:
            i = sp.ads_index(x)
            acc = acc + solid_density * rates[f"q_{x}"]
            f0, fL = f0 + solid_z0[i], fL + solid_zL[i]
        accumulation[x] = jnp.sum(width * acc)
        flux_z0[x], flux_zL[x] = f0, fL
        mass[x] = mass_terms(f0, fL, accumulation[x], exchange.get(x, 0.0), zone_exchange)
    total_z0, total_zL = gas_total_z0, gas_total_zL
    for i in range(len(sp.adsorbing)):
        total_z0, total_zL = total_z0 + solid_z0[i], total_zL + solid_zL[i]
    total_acc, total_exch = accumulation[sp.gas[0]], exchange[sp.adsorbing[0]]
    for x in sp.gas[1:]:
        total_acc = total_acc + accumulation[x]
    for x in sp.adsorbing[1:]:
        total_exch = total_exch + exchange[x]
    mass["total"] = mass_terms(total_z0, total_zL, total_acc, total_exch, zone_exchange)

    Ts_flux_z0, Ts_flux_zL = terms["solid_T_end"]
    energy_solid = terms["solid_advected_capacity"][0] * (Ts_flux_z0 - Ts_flux_zL)

    energy_gas = jnp.sum(width * terms["gas_energy_transport"])

    energy_wall = jnp.sum(width * (terms["q_wall"] + terms["q_hx_gas"] + terms["q_hx_solid"]))
    energy_adsorption = jnp.sum(width * terms["q_ads"])

    energy_packing_conduction = jnp.sum(width * terms["cond_pack"])

    energy_accumulation = jnp.sum(width * (terms["gas_heat_capacity"] * dTg
                                           + terms["solid_accumulation_capacity"] * dTs))
    energy_residual = (energy_solid + energy_gas + energy_wall + energy_adsorption
                       + energy_packing_conduction - energy_accumulation)

    all_terms = (energy_solid, energy_gas, energy_wall, energy_adsorption,
                 energy_packing_conduction, energy_accumulation)
    largest_term = max(abs(to_float(x)) for x in all_terms)
    energy = dict(solid=to_float(energy_solid),
                  gas=to_float(energy_gas),
                  wall=to_float(energy_wall),
                  adsorption=to_float(energy_adsorption),
                  packing_conduction=to_float(energy_packing_conduction),
                  accumulation=to_float(energy_accumulation),
                  residual=to_float(energy_residual),
                  residual_relative=relative_or_nan(to_float(energy_residual), largest_term))

    largest_y, node = largest_mole_fraction(blocks[f"Cg_{sp.product}"], Tg,
                                            pressure_at_nodes(params, N))
    y_max = dict(state=largest_y, z_state_m=to_float(params.geometry.z[node]))

    direction = GAS_DIRECTION[spec.gas]
    v = np.asarray(aux["v"])
    tolerance = 1e-12 * max(np.max(np.abs(v)), 1e-300)
    fraction_against = np.sum(direction * v < -tolerance) / v.size
    gas_velocity = dict(min=float(v.min()), max=float(v.max()),
                        fraction_against=float(fraction_against),
                        expected_direction=float(direction))

    return mass, energy, y_max, gas_velocity


def thermal_zone_balance(y, params, spec):
    """
    Energy balance of the zone without a gas phase.

    The terms are those of `aux["balance"]`, from
    `models.cooling.thermal_only_balance_terms`. The control volume is the whole zone,
    solid, exchanger wall and oil, so the heat the wall exchanges with each phase cancels.
    The balance of the solid alone, with the wall as a source, is returned as
    `solid_residual` and `solid_residual_relative`.

    Args:
        y (jax.Array): Zone state, shape `(3N,)`.
        params (object): Parameters of the run.
        spec (ZoneSpec): Zone specification of the run.

    Returns:
        dict: Energy terms, residuals and relative residuals [W/m² of bed].
    """
    dy, aux = zm.compute_derivatives(y, params, 0.0, return_aux=True, spec=spec)
    terms = aux["balance"]
    dTs, dThx, dTf = state_blocks(dy, 3)[:3]
    width = terms["cell_width"]

    Ts_flux_z0, Ts_flux_zL = terms["solid_T_end"]
    energy_solid = terms["solid_advected_capacity"][0] * (Ts_flux_z0 - Ts_flux_zL)

    energy_wall = jnp.sum(width * terms["q_hx_solid"])

    energy_packing_conduction = jnp.sum(width * terms["cond_pack"])

    solid_accumulation = jnp.sum(width * terms["solid_accumulation_capacity"] * dTs)
    solid_residual = (energy_solid + energy_wall + energy_packing_conduction
                      - solid_accumulation)
    solid_terms = (energy_solid, energy_wall, energy_packing_conduction, solid_accumulation)
    solid_largest = max(abs(to_float(x)) for x in solid_terms)

    energy_oil = jnp.sum(terms["oil_width"] * terms["oil_capacity_per_bed"]
                         * terms["oil_advection"])

    wall_accumulation = jnp.sum(terms["wall_width"] * terms["wall_capacity_per_bed"] * dThx)
    oil_accumulation = jnp.sum(terms["oil_width"] * terms["oil_capacity_per_bed"] * dTf)
    energy_accumulation = solid_accumulation + wall_accumulation + oil_accumulation

    energy_residual = (energy_solid + energy_oil + energy_packing_conduction
                       - energy_accumulation)

    all_terms = (energy_solid, energy_oil, energy_packing_conduction, energy_accumulation)
    largest_term = max(abs(to_float(x)) for x in all_terms)
    return dict(solid=to_float(energy_solid),
                oil=to_float(energy_oil),
                wall=to_float(energy_wall),
                packing_conduction=to_float(energy_packing_conduction),
                accumulation=to_float(energy_accumulation),
                residual=to_float(energy_residual),
                residual_relative=relative_or_nan(to_float(energy_residual), largest_term),
                solid_residual=to_float(solid_residual),
                solid_residual_relative=relative_or_nan(to_float(solid_residual),
                                                        solid_largest))


def largest_mole_fraction_in_time(ys, params, spec, N):
    """
    Largest mole fraction `Cg/C_T` of the product species over the saved trajectory [-].

    Args:
        ys (array_like): Saved states (`sol.ys`); rows that are not finite, left by an
            event stop, are skipped.
        params (object): Zone parameters.
        spec (ZoneSpec): Zone specification, for the state layout.
        N (int): Number of nodes.

    Returns:
        float: Largest mole fraction [-].
    """
    Y = np.asarray(ys)
    Y = Y[np.all(np.isfinite(Y), axis=1)]
    Y = Y.reshape(Y.shape[0], zm.n_states(spec), N)
    P = np.asarray(pressure_at_nodes(params, N))
    Ct = np.maximum(P / (R * Y[:, spec.block("Tg"), :]), 1e-12)
    return float(np.max(Y[:, spec.block(f"Cg_{spec.species.product}"), :] / Ct))


def zone_balance(zone: str, y, params, spec, ys=None) -> Balance:
    """
    Balance of a zone at a state.

    Args:
        zone (str): Zone name, used as a label.
        y (jax.Array): State, usually `sol.ys[-1]`.
        params (object): Parameters of the run (`ZoneBuild.params`).
        spec (ZoneSpec): Zone specification of the run (`ZoneBuild.spec`), with its scheme.
        ys (array_like | None): Saved trajectory (`sol.ys`), for `y_max` over time.

    Returns:
        Balance: Mass and energy balance of the zone.
    """
    y = jnp.asarray(y)
    kind = zone_kind(spec)
    N = params.geometry.z.shape[0]
    if kind == "thermal":
        return Balance(zone, kind, spec.scheme, N, energy=thermal_zone_balance(y, params, spec))

    mass, energy, y_max, gas_velocity = gas_zone_balance(y, params, spec)
    if ys is not None:
        y_max["trajectory"] = largest_mole_fraction_in_time(ys, params, spec, N)
    return Balance(zone, kind, spec.scheme, N, mass, energy, y_max, gas_velocity)


def build_balance(b, sol) -> Balance:
    """
    Balance of one zone at the end of its run.

    Args:
        b (ZoneBuild): Zone build.
        sol (object): Solution of `run_zone`.

    Returns:
        Balance: Balance at `sol.ys[-1]`, with `y_max` over the trajectory.
    """
    return zone_balance(b.zone, sol.ys[-1], b.params, b.spec, ys=sol.ys)


def log_balance(b: Balance):
    """
    Writes the balance to the log, one line per species and the energy terms.

    Args:
        b (Balance): Balance of a zone.
    """
    log.info(f"\n-- Balance - {b.zone} ({b.kind}) - scheme={b.scheme} - N={b.N}")
    if b.mass:
        log.info(f"   {'':6} {'F(z=0)':>12} {'F(z=L)':>12} {'accum.':>12} "
                 f"{'exchange':>12} {'residual':>12} {'relative':>10}   [mol/(m²·s)]")
        for species, d in b.mass.items():
            log.info(f"   {species:6} {d['flux_z0']:12.4e} {d['flux_zL']:12.4e} "
                     f"{d['accumulation']:12.4e} {d['exchange']:12.4e} {d['residual']:12.4e} "
                     f"{100 * d['residual_relative']:9.3f}%")
        log.info("   relative: residual over the zone exchange Σ |exch_i| (adsorbing species)")
    if b.energy:
        e = b.energy
        parts = "  ".join(f"{k}={e[k]:.4e}" for k in e if k not in ("residual", "residual_relative"))
        log.info(f"   energy [W/m²]: {parts}")
        log.info(f"   energy: residual={e['residual']:.4e}  "
                 f"relative={100 * e['residual_relative']:.3f}% (of the largest term)")
    if b.y_max:
        line = (f"   largest y (product species) before the clip: state={b.y_max['state']:.5f} "
                f"(z={b.y_max['z_state_m']:.3f} m)")
        if "trajectory" in b.y_max:
            line += f"  trajectory={b.y_max['trajectory']:.5f}"
        if max(b.y_max.get("trajectory", 0), b.y_max["state"]) > 1:
            line += "   WARNING > 1"
        log.info(line)
    if b.gas_velocity:
        v = b.gas_velocity
        sign = "+" if v["expected_direction"] > 0 else "-"
        log.info(f"   gas velocity: min={v['min']:.4e} max={v['max']:.4e} m/s, "
                 f"against the expected direction ({sign}z): "
                 f"{100 * v['fraction_against']:.1f}% of the nodes")
