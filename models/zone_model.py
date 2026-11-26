"""
Mass and energy balances of the moving bed, written once for every zone.
"""
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Callable, Optional

import jax.numpy as jnp
from jax import jacfwd, jit, lax, vmap

from pyMBTSA.correlations.adsorption import equilibrium_loadings, heat_of_adsorption, virial_dq_dC
from pyMBTSA.correlations.mass_transfer import (axial_dispersion, axial_dispersion_wakao,
                                                binary_diffusivity)
from pyMBTSA.dimensionless.numbers import schmidt
from pyMBTSA.models.params import KineticParams
from pyMBTSA.models.species import Species, state_names
from pyMBTSA.numerics.finite_differences import (cumulative_trapezoid, danckwerts_inlet_gradient,
                                                 fixed_value, grad_central, hold_fixed_value,
                                                 upwind_backward, upwind_forward, zero_end_flux,
                                                 zero_gradient_d2C_dz2)
from pyMBTSA.numerics.finite_volumes import (cell_faces, divergence, face_fluxes, face_values,
                                             faces_with_ends, harmonic_mean, inlet_flux,
                                             limited_slopes, no_dispersion_at_ends, outlet_flux)
from pyMBTSA.numerics.time_integration import integrate
from pyMBTSA.properties.mixture import (cross_lj_energy, fractions_from_explicit,
                                        inverse_molar_mass_sum, mean_molecular_diameter,
                                        mixture_properties)
from pyMBTSA.transfer.exchanger import exchanger_terms
from pyMBTSA.transfer.heat import gas_transport_props
from pyMBTSA.transfer.mass import (ldf_coefficient, ldf_coefficient_arrhenius,
                                   ldf_coefficient_lumped)
from pyMBTSA.utils.constants import C_FLOOR, PA_PER_BAR, U_MIN_FLOOR, R


def no_check(spec):
    """Boundary usable with every ZoneSpec."""


@dataclass(frozen=True)
class GasBoundary:
    """
    Where the gas enters and leaves a zone: the functions the base calls for the parts
    of the right-hand side that depend on it. Each zone module provides its own.

    Attributes:
        name (str): Label of the boundary.
        gas (str): "inlet_bottom" (enters at z = 0, leaves at z = L), "closed_bottom",
            "closed_top", "bottom_with_solid", "top_with_solid" (the end is open to the
            void gas carried by the solid) or "none" (no gas phase).
        velocity (callable): (inp, source, source_bed, Ct, Tg, P, z, dz_w, ead) -> (v, u),
            the interstitial and superficial gas velocity at the nodes [m/s].
        df_gradients (callable): (spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar, dz,
            dz0, dzL, z, ead, molefrac) -> dict(dC_dz, dTg_dz, dCt_dz, disp, cond), the DF
            gas terms with the boundary conditions.
        vf_velocity (callable): (spec, inp, Tg, Ct, source, zc, zf, vol, dzc, ead,
            cp_molar, rcp, lim) -> (u_f, upwind sign at the internal faces, inlet heat
            data); None when the boundary has no VF form.
        vf_end_fluxes (callable): (inp, u_f, Cg, h, rcp, heat_in) -> ((G0, H0, M0),
            (GL, HL, ML)), the gas fluxes of one species, enthalpy and ρcp·u at z = 0 and
            z = L.
        check (callable): (spec) -> None, raises if the boundary cannot be used with `spec`.
        rhs (callable): (y, params, return_aux=False, spec=None) -> dy/dt (or
            (dy/dt, aux)); zones without gas phase only.
    """
    name: str
    gas: str
    velocity: Optional[Callable] = field(default=None, repr=False)
    df_gradients: Optional[Callable] = field(default=None, repr=False)
    vf_velocity: Optional[Callable] = field(default=None, repr=False)
    vf_end_fluxes: Optional[Callable] = field(default=None, repr=False)
    check: Callable = field(default=no_check, repr=False)
    rhs: Optional[Callable] = field(default=None, repr=False)


@dataclass(frozen=True)
class ZoneSpec:
    """
    What exists in a zone. Static argument of `compute_derivatives`.

    The boundary functions (`gas_bc`) see one gas species at a time: the transport is
    called once per explicit species with that species' Cg and inlet mole fractions.

    Attributes:
        name (str): Label of the zone.
        gas_bc (GasBoundary): Where the gas enters and leaves.
        exchanger (bool): Exchanger wall (T_hx) and fluid (Tf) are states.
        side_wall (callable): U(params, u, rhog, mug, kg, cp_mass) of a side wall at
            imposed T_lat (adsorption); None without side wall.
        inlet_dirichlet (bool): With a gas inlet, node 0 is held at the inlet values
            (Pe → ∞).
        gas_upwind (str): "sign" (upwind side from the local velocity sign) or "fixed".
        scheme (str): "df" (finite differences, first-order upwind) or "vf" (conservative
            finite volumes, MUSCL with `limiter`).
        limiter (str): "vanleer", "minmod", "superbee", "upwind1" or "central".
        sips_secant (bool): VF with the Sips isotherm: below u_min = b(Ts_in)·y_ref·
            c_min_frac·P_bar, (b·y·P)^n is replaced by its secant; y_ref is the gas
            inlet, or inputs.y_ref without one.
        c_min_frac (float): Fraction of the reference gas that sets u_min.
        u_film (float): Superficial velocity for the film Reynolds number of the lumped
            LDF in zones without a feed [m/s].
        species (Species): The gas and adsorbing species (state layout).
    """
    name: str
    gas_bc: GasBoundary
    exchanger: bool
    side_wall: Optional[Callable] = None
    inlet_dirichlet: bool = False
    gas_upwind: str = "sign"
    scheme: str = "df"
    limiter: str = "vanleer"
    sips_secant: bool = True
    c_min_frac: float = 1e-6
    u_film: float = None
    species: Optional[Species] = None

    @property
    def gas(self):
        """The `gas` kind of the boundary (GasBoundary.gas)."""
        return self.gas_bc.gas

    @property
    def layout(self) -> list:
        """Names of the N-blocks of the state."""
        if self.gas == "none":
            return ["Ts", "T_hx", "Tf"]
        return state_names(self.species, self.exchanger)

    def block(self, name: str) -> int:
        """Index of the N-block `name` of the state (e.g. "Tg", "q_CO2")."""
        return self.layout.index(name)


def n_states(spec: ZoneSpec) -> int:
    """Number of N-blocks in the state vector."""
    if spec.gas == "none":
        return 3
    return len(spec.layout)


def check_scheme(spec):
    """Raises if `spec` has no species, an unknown scheme, or a boundary that does not
    support it."""
    if spec.species is None:
        raise ValueError(f"ZoneSpec {spec.name!r} has no species (models.species).")
    if spec.scheme not in ("df", "vf"):
        raise ValueError(f"unknown ZoneSpec.scheme: {spec.scheme!r}. Use 'df' or 'vf'.")
    spec.gas_bc.check(spec)
    if spec.scheme == "vf" and spec.gas_bc.vf_velocity is None:
        raise NotImplementedError(f"scheme='vf' is not available for {spec.gas_bc.name}.")


def check_species(params, spec):
    """Static check that the parameters follow spec.species (shapes and the Sips
    adsorbing tuple); a mismatch would read one species' block as another's."""
    sp = spec.species
    inp = params.inputs
    n_q = jnp.shape(inp.q_in)[0] if jnp.ndim(inp.q_in) else None
    if n_q != len(sp.adsorbing):
        raise ValueError(f"{spec.name}: inputs.q_in has {n_q} loadings, spec.species.adsorbing "
                         f"is {list(sp.adsorbing)}; build the ZoneSpec from the case species")
    ads = getattr(params.isotherms, "adsorbing", None)
    if ads is not None and tuple(ads) != sp.adsorbing:
        raise ValueError(f"{spec.name}: isotherms for {list(ads)}, spec.species.adsorbing is "
                         f"{list(sp.adsorbing)}; build the ZoneSpec from the case species")


def zone_inputs(params, spec):
    """
    Operating inputs under common names (adsorption and the other zones use different
    pytrees).

    Args:
        params (AdsorptionParams | DesorptionParams): The zone parameters.
        spec (ZoneSpec): The zone.

    Returns:
        dict: The inputs; y_in and y_top are the mole fractions of the explicit species,
            (n_explicit,); q_in the loadings of the adsorbing species, (n_adsorbing,);
            N_in the superficial molar inlet flux [mol/(m²·s)] (None without a gas inlet).

    Raises:
        ValueError: A gas inlet without inputs.y_purge (zones other than adsorption).
    """
    inp = params.inputs
    ads = bool(spec.side_wall)
    if spec.gas != "inlet_bottom":
        N_in = y_in = None
    elif ads:
        N_in = inp.u_feed * inp.pressure_Pa / (R * inp.Tg_in)
        y_in = inp.y_in
    else:
        N_in = params.particle.ead * inp.F_purge_mol_m2_s
        if inp.y_purge is None:
            raise ValueError(f"{spec.name}: the gas inlet needs inputs.y_purge.")
        y_in = inp.y_purge
    return dict(
        N_in=N_in,
        y_in=y_in,
        Ts_in=inp.Ts_in,
        Tg_in=inp.Tg_in,
        q_in=inp.q_in,
        vs=inp.vs_ads if ads else inp.vs_des,
        P_Pa=inp.pressure_Pa,
        P_profile=None if ads else inp.pressure_profile,
        u_feed=inp.u_feed if ads else None,
        F_purge=None if ads else inp.F_purge_mol_m2_s,
        T_lat=inp.T_lat if ads else None,
        Tf_in=None if ads else inp.Tf_in,
        y_co2_fluid=None if ads else inp.y_co2_fluid,
        y_ref=None if ads else inp.y_ref,
        Qg=None if ads else inp.Qg,
        F_top=None if ads else inp.F_top_mol_m2_s,
        y_top=None if ads else inp.y_top,
        Tg_top=None if ads else inp.Tg_top,
    )


def unpack_state(y, spec):
    """
    Split the state into its blocks.

    Args:
        y (jnp.ndarray): The state, in the layout of `spec`.
        spec (ZoneSpec): The zone.

    Returns:
        tuple: (N, Cg, qi, Tg, Ts, Tf, T_hx); Cg a tuple with the (N,) concentration of
            each explicit species, qi the (n_adsorbing, N) loadings; Tf and T_hx None
            without exchanger.
    """
    N = y.shape[0] // n_states(spec)
    sp = spec.species

    def block(name):
        return lax.dynamic_slice(y, (spec.block(name) * N,), (N,))

    Cg = tuple(block(f"Cg_{s}") for s in sp.explicit)
    qi = jnp.stack([block(f"q_{s}") for s in sp.adsorbing])
    Tg = block("Tg")
    Ts = block("Ts")
    Tf = T_hx = None
    if spec.exchanger:
        Tf = block("Tf")
        T_hx = block("T_hx")
    return N, Cg, qi, Tg, Ts, Tf, T_hx


def gas_fractions(species: Species, y_explicit) -> jnp.ndarray:
    """Mole fractions in the order of species.gas from those of the explicit species; the
    balance species takes the rest."""
    y = dict(zip(species.explicit, y_explicit))
    y_bal = 1.0 - y_explicit[0]
    for v in y_explicit[1:]:
        y_bal = y_bal - v
    y[species.balance] = y_bal
    return jnp.array([y[s] for s in species.gas])


def initial_state(spec, N, Cg_0, q_in, Tg0, Ts0, Tf_0=None, Tw_0=None) -> jnp.ndarray:
    """
    A uniform state in the layout of `spec`.

    Args:
        spec (ZoneSpec): The zone.
        N (int): Number of nodes.
        Cg_0 (list): One concentration per explicit species [mol/m³].
        q_in (array): One loading per adsorbing species [mol/kg].
        Tg0 (float): Gas temperature [K].
        Ts0 (float): Solid temperature [K].
        Tf_0 (jnp.ndarray): Fluid profile [K], (N,); zones with exchanger only.
        Tw_0 (jnp.ndarray): Exchanger wall profile [K], (N,); zones with exchanger only.

    Returns:
        jnp.ndarray: The state, (n_states(spec)·N,).
    """
    blocks = {f"Cg_{s}": jnp.ones(N) * c for s, c in zip(spec.species.explicit, Cg_0)}
    blocks.update({f"q_{s}": jnp.ones(N) * q_in[i] for i, s in enumerate(spec.species.adsorbing)})
    blocks.update(Tg=jnp.ones(N) * Tg0, Ts=jnp.ones(N) * Ts0, Tf=Tf_0, T_hx=Tw_0)
    return jnp.concatenate([blocks[name] for name in spec.layout])


def species_inputs(inp, i):
    """The inputs seen by the gas boundary for explicit species i (its inlet fractions)."""
    out = dict(inp)
    for k in ("y_in", "y_top"):
        if inp[k] is not None:
            out[k] = inp[k][i]
    return out


def solid_inlet_loadings(inp, n_ads):
    """The loadings of the solid entering at z = L, (n_adsorbing,)."""
    q_in = jnp.asarray(inp["q_in"])
    return jnp.stack([q_in[i] for i in range(n_ads)])


def impose_inlets_df(spec, inp, qi, Ts, Tf):
    """DF: solid inlet values at z = L and fluid inlet value at z = 0."""
    qi = fixed_value(qi, "z=L", solid_inlet_loadings(inp, qi.shape[0]))
    Ts = fixed_value(Ts, "z=L", inp["Ts_in"])
    if spec.exchanger:
        Tf = fixed_value(Tf, "z=0", inp["Tf_in"])
    return qi, Ts, Tf


def gas_mass_balance(adv, disp, phi_s, rhos, ead, rate):
    """ε·∂C/∂t = −∂(u·C)/∂z + ε·∂/∂z(C_T·D_z·∂y/∂z) − φs·ρs·K(q* − q), divided by ε.
    `rate` is None for a species inert in the solid."""
    if rate is None:
        return adv + disp
    return (adv
            + disp
            - (phi_s * rhos / ead) * rate)


def solid_mass_balance(adv, rate):
    """∂q/∂t + v_s·∂q/∂z = K(q* − q)."""
    return adv + rate


def gas_energy_balance(adv, cond, rcp, ead, q_gs, q_wall, q_hx_gas):
    """ε·ρcp·(∂Tg/∂t + v·∂Tg/∂z) = ε·∂/∂z(λ·∂Tg/∂z) + q_gs + q_wall + q_hx_gas, divided by ε·ρcp."""
    return (adv
            + cond / rcp
            + q_gs / (ead * rcp)
            + q_wall / (ead * rcp)
            + q_hx_gas / (ead * rcp))


def solid_energy_balance(particle, solid_advection, q_gs, q_hx_solid, q_ads, cond_pack,
                         return_terms=False):
    """
    Energy balance of the solid phase (sorbent and packing), per bed volume:

        (φs·ρs·cps + ξ·ρ_pk·cp_pk)·∂Ts/∂t
            = (φs·ρs·cps + f_adv·ξ·ρ_pk·cp_pk)·(−v_s·∂Ts/∂z)
              − q_gs + q_hx_solid + q_ads + ξ·λ_pk·∂²Ts/∂z²

    f_adv = particle.pack_advected_fraction, the part of the packing that moves down with
    the solid (1: all of it). Each term is divided by the accumulation capacity.

    Args:
        particle (ParticleParams): The particle parameters (φs = 1 − ε − ξ).
        solid_advection (jnp.ndarray): −v_s·∂Ts/∂z of the scheme [K/s], (N,).
        q_gs (jnp.ndarray): Solid → gas [W/m³ of bed], (N,).
        q_hx_solid (jnp.ndarray): Exchanger wall → solid [W/m³ of bed], (N,).
        q_ads (jnp.ndarray): Heat of adsorption → solid [W/m³ of bed], (N,).
        cond_pack (jnp.ndarray): Conduction in the packing ξ·λ_pk·∂²Ts/∂z²
            [W/m³ of bed], (N,).
        return_terms (bool): Also return the two heat capacities of the equation (for the
            balance).

    Returns:
        jnp.ndarray: ∂Ts/∂t [K/s], or (∂Ts/∂t, {"accumulation", "advected"} [J/(m³·K)])
            with `return_terms`.
    """
    phi_s = 1.0 - particle.ead - particle.xi_pack

    solid = phi_s * particle.rhos * particle.cps
    packing = particle.xi_pack * particle.rho_pack * particle.cp_pack
    accumulation = solid + packing

    advected = (solid + particle.pack_advected_fraction * particle.xi_pack
                * particle.rho_pack * particle.cp_pack)

    dTs_dt = (solid_advection * (advected / accumulation)
              - q_gs / accumulation
              + q_hx_solid / accumulation
              + q_ads / accumulation
              + cond_pack / accumulation)
    if return_terms:
        return dTs_dt, dict(accumulation=accumulation, advected=advected)
    return dTs_dt


def exchanger_wall_energy_balance(C_hx, q_gas_hx, q_solid_hx, q_fluid_hx):
    """Exchanger wall: C_hx·∂T_hx/∂t = gas + solid + fluid → wall [W/m³ of zone]."""
    return (q_gas_hx + q_solid_hx + q_fluid_hx) / C_hx


def fluid_energy_balance(adv, alf_fluid, hft, Tf, T_hx, rho_f, cp_f):
    """Fluid: ρf·cpf·(∂Tf/∂t + u_f,z·∂Tf/∂z) = −α·h·(Tf − T_hx) [W/m³ of fluid]."""
    return adv - alf_fluid * hft * (Tf - T_hx) / (rho_f * cp_f)


def gas_velocity(spec, inp, source, source_bed, Ct, Tg, P, z, dz_w, ead):
    """Gas velocity (v, u) [m/s] from the quasi-steady total continuity
    ∂(v·Ct)/∂z = source, with the end condition of `spec.gas_bc`."""
    return spec.gas_bc.velocity(inp, source, source_bed, Ct, Tg, P, z, dz_w, ead)


def pressure_and_composition(params, inp, Cg, Tg, N, species):
    """
    Pressure P [Pa], total concentration Ct [mol/m³] and mole fractions (n_gas, N) in the
    order of species.gas: each explicit species clipped to [0, 1], the balance species
    1 − Σ explicit (floored at 0 when there is more than one explicit species).
    """
    P_Pa = inp["P_Pa"]
    if inp["P_profile"] is None:
        P = jnp.ones(N) * P_Pa
    else:
        if (params.isotherm_mode == "virial_tab" and params.virial_tab is not None
                and jnp.asarray(params.virial_tab["lq0"]).ndim == 2):
            raise ValueError("pressure_profile with a 2D Virial table: the isotherm would ignore "
                             "the profile. Build the table over several pressures.")
        P = jnp.broadcast_to(jnp.asarray(inp["P_profile"]), (N,))
    Ct = jnp.maximum(P / (R * Tg), C_FLOOR)
    y_exp = [jnp.clip(C / Ct, 0.0, 1.0) for C in Cg]
    y_bal = 1.0 - y_exp[0]
    for y_e in y_exp[1:]:
        y_bal = y_bal - y_e
    if len(y_exp) > 1:
        y_bal = jnp.maximum(y_bal, 0.0)
    by_name = dict(zip(species.explicit, y_exp))
    by_name[species.balance] = y_bal
    y_gas = jnp.stack([by_name[s] for s in species.gas])
    return P, Ct, y_gas


def gas_phase_properties(params, Tg, P, y_gas, species: Species):
    """
    ρ, μ, k, cp (molar and mass) at each node, and per explicit species its diffusivity
    in the balance species Dm and Schmidt number Sc (tuples in the order of
    species.explicit).
    """
    gases = species.data
    explicit = tuple(species.gas_index(s) for s in species.explicit)
    bal = species.gas_index(species.balance)
    rhog, mug, kg, cp_molar, cp_mass, _ = vmap(
        lambda T_i, P_i, y_i: mixture_properties(
            T_i, P_i, fractions_from_explicit(y_i, explicit, bal), gases),
        in_axes=(0, 0, 1))(Tg, P, y_gas[jnp.array(explicit)])
    eps_k, sigma = params.tables.eps_k, params.tables.sigma
    b = species.gas_index(species.balance)
    Dm, Sc = [], []
    for s in species.explicit:
        i = species.gas_index(s)
        D = vmap(lambda T_i, P_i: binary_diffusivity(
            T_i, P_i, cross_lj_energy(eps_k[i], eps_k[b]),
            inverse_molar_mass_sum(species.data[i].M, species.data[b].M),
            mean_molecular_diameter(sigma[i], sigma[b])))(Tg, P)
        Dm.append(D)
        Sc.append(vmap(schmidt)(mug, rhog, D))
    return rhog, mug, kg, cp_molar, cp_mass, tuple(Dm), tuple(Sc)


def sips_lower_bound(params, spec, inp):
    """VF with `sips_secant` and the Sips isotherm: u_min per adsorbing species, anchored
    at C_min = c_min_frac·C_in and Ts_in (b without the modifiers)."""
    if not (spec.scheme == "vf" and spec.sips_secant and params.isotherm_mode == "sips"):
        return None, False
    iso, sp = params.isotherms, spec.species
    Pbar = inp["P_Pa"] / PA_PER_BAR
    b_in = iso.b0 * jnp.exp((iso.Q / R) * (1.0 / inp["Ts_in"] - 1.0 / iso.T0))
    y_ref = inp["y_in"] if inp["y_in"] is not None else inp["y_ref"]
    y_ref = {s: y_ref[i] for i, s in enumerate(sp.explicit)}
    y_bal = 1.0 - y_ref[sp.explicit[0]]
    for s in sp.explicit[1:]:
        y_bal = y_bal - y_ref[s]
    y_ref[sp.balance] = y_bal
    u_min = jnp.stack([jnp.maximum(b_in[i] * y_ref[s] * spec.c_min_frac * Pbar, U_MIN_FLOOR)
                       for i, s in enumerate(sp.adsorbing)])
    return u_min, True


def sips_dq_dC(Ts, Tg, P, y_gas, qi, params, u_min, reg):
    """Local slope dq*_i/dC_i of the Sips isotherm [m³/kg], (N, n_adsorbing): the tangent
    (jax.jacfwd) of q*_i in the mole fraction of its own species, at the gas composition and
    the solid temperature, times dy/dC = R·Tg/P. The same isotherm as the adsorption rate
    (regularization and modifiers included). Used by the series-resistance LDF."""
    gi = params.isotherms.gas_index
    mods = bool(params.isotherms.modifiers)

    def one(Ts_i, Tg_i, P_i, y_i, q_i):
        f = lambda yy: jnp.stack(equilibrium_loadings(Ts_i, P_i, yy, params, u_min, reg,
                                                      q_i if mods else None))
        J = jacfwd(f)(y_i)
        return jnp.stack([J[i, g] for i, g in enumerate(gi)]) * R * Tg_i / P_i

    return vmap(one, in_axes=(0, 0, 0, 1, 1))(Ts, Tg, P, y_gas, qi)


def ldf_rates(params, spec, inp, Tg, P, y_gas, qi, Ts, Dm, rhog, mug, Sc, sips=None):
    """LDF coefficient [1/s], (N, n_adsorbing): params.kldf_mode = "empirical", "arrhenius"
    or "lumped" (the CO2/N2 Virial, or the CO2/N2 Sips with `sips` = (u_min, reg))."""
    if params.kldf_mode == "empirical":
        return vmap(lambda Tg_i: ldf_coefficient(Tg_i, params.kinetics))(Tg)
    if params.kldf_mode == "arrhenius":
        if not isinstance(params.kinetics, KineticParams):
            raise ValueError("kldf_mode='arrhenius' requires KineticParams in params.kinetics.")
        return vmap(lambda T_i: ldf_coefficient_arrhenius(T_i, params.kinetics))(Tg)
    if params.kldf_mode == "lumped":
        if not isinstance(params.kinetics, KineticParams):
            raise ValueError("kldf_mode='lumped' requires KineticParams in params.kinetics.")
        if params.isotherm_mode not in ("virial_tab", "sips"):
            raise ValueError("kldf_mode='lumped' exists with isotherm_mode='virial_tab' or 'sips'.")
        if params.isotherm_mode == "sips" and len(params.isotherms.adsorbing) != 2:
            raise ValueError("kldf_mode='lumped' with the Sips: only the dry CO2/N2 binary.")
        if params.kinetics.r_pore is None:
            raise ValueError("kldf_mode='lumped' needs the macropore radius: pore_radius_m in "
                             "the particle block of the material.")
        u_film = inp["u_feed"] if inp["u_feed"] is not None else spec.u_film
        if u_film is None:
            raise ValueError("kldf_mode='lumped' without a feed needs ZoneSpec.u_film (the "
                             "superficial velocity for the film Reynolds number).")
        if params.isotherm_mode == "sips":
            dq_dC = sips_dq_dC(Ts, Tg, P, y_gas, qi, params, *sips)
        else:
            dq_dC = vmap(lambda qn, Tsn: virial_dq_dC(qn, Tsn, params.virial),
                         in_axes=(1, 0))(qi, Ts)
        sp = spec.species
        MW = [sp.data[sp.gas_index(x)].M for x in sp.adsorbing]
        return vmap(lambda T_i, d_i, Dm_i, r_i, m_i, Sc_i: ldf_coefficient_lumped(
            T_i, d_i, Dm_i, r_i, m_i, Sc_i, params.particle, params.kinetics,
            u_film, r_pore=params.kinetics.r_pore, MW=MW))(Tg, dq_dC, Dm[0], rhog, mug, Sc[0])
    raise ValueError(f"unknown kldf_mode: {params.kldf_mode!r}.")


def adsorption_rates(params, spec, inp, Tg, P, y_gas, qi, Ts, Dm, rhog, mug, Sc):
    """∂q/∂t = K·(q* − q) [mol/(kg·s)], (n_ads, N), with q* at Ts; K (n_ads, N) and the
    heats of adsorption."""
    u_min, reg = sips_lower_bound(params, spec, inp)
    if params.isotherm_mode == "sips" and params.isotherms.modifiers:
        qe = vmap(lambda Ts_i, P_i, y_i, q_i: equilibrium_loadings(
            Ts_i, P_i, y_i, params, u_min, reg, q_i), in_axes=(0, 0, 1, 1))(Ts, P, y_gas, qi)
    else:
        qe = vmap(lambda Ts_i, P_i, y_i: equilibrium_loadings(Ts_i, P_i, y_i, params, u_min, reg),
                  in_axes=(0, 0, 1))(Ts, P, y_gas)
    qe = jnp.stack(qe)
    K = ldf_rates(params, spec, inp, Tg, P, y_gas, qi, Ts, Dm, rhog, mug, Sc, (u_min, reg)).T
    dH = [heat_of_adsorption(qi[i], i, params) for i in range(qi.shape[0])]
    rate = K * (qe - qi)
    return rate, K, dH


def sum_rows(x):
    """x[0] + x[1] + ... in this order (a static loop: the binary keeps its last bit)."""
    total = x[0]
    for i in range(1, len(x)):
        total = total + x[i]
    return total


def gas_source(particle, rate):
    """Gas released by the solid [mol/(m³·s)], per gas volume and per bed volume (> 0 when released)."""
    phi_s = 1.0 - particle.ead - particle.xi_pack
    released = sum_rows(rate)
    source = -(phi_s / particle.ead) * particle.rhos * released
    source_bed = -phi_s * particle.rhos * released
    return source, source_bed


def reynolds_velocity(params, u, vs):
    """Velocity of the Reynolds number: params.re_mode = "gas" (|u|) or "relative" (|u − vs|)."""
    if params.re_mode == "gas":
        return jnp.abs(u)
    if params.re_mode == "relative":
        return jnp.abs(u - vs)
    raise ValueError(f"unknown re_mode: {params.re_mode!r}. Use 'relative' or 'gas'.")


def transport_coefficients(params, spec, rhog, mug, kg, cp_mass, v, v_rel, Dm, Sc):
    """Gas-solid h_gs, axial conduction λ and axial dispersion Dax at each node (Dax: a
    tuple, one per Dm/Sc of the explicit species)."""
    dp, ead = params.particle.dp, params.particle.ead
    qualif = spec.exchanger and params.hx.wall_mode == "qualification"
    nu_mode = "akiyama" if qualif else params.nu_mode
    Re, _, _, hgs, lam = vmap(
        lambda r_i, m_i, k_i, c_i, v_i, vr_i: gas_transport_props(
            r_i, m_i, k_i, c_i, v_i, vr_i, dp, ead, nu_mode, params.lambda_mode)
    )(rhog, mug, kg, cp_mass, v, v_rel)
    if params.dz_mode == "wakao":
        Dax = tuple(vmap(lambda re_i, dm_i, sc_i: axial_dispersion_wakao(re_i, dm_i, ead, sc_i))(
            Re, D, S) for D, S in zip(Dm, Sc))
    elif params.dz_mode == "taylor_aris":
        Dax = tuple(vmap(lambda re_i, dm_i, sc_i, v_i: axial_dispersion(
            re_i, dm_i, ead, sc_i, v_i, dp))(Re, D, S, v) for D, S in zip(Dm, Sc))
    else:
        raise ValueError(f"unknown dz_mode: {params.dz_mode!r}.")
    fac = getattr(params, "dax_factor", None)
    if fac is not None:
        Dax = tuple(fac * D for D in Dax)
    return hgs, lam, Dax


def heat_exchange_fluxes(params, spec, inp, N, Tg, Ts, Tf, T_hx, P, v, u, rhog, mug, kg, cp_mass,
                         hgs, rate, dH):
    """
    Heat exchange terms [W/m³ of bed], zero where the zone lacks them:

        q_gs        solid → gas                h_gs·Asg·(Ts − Tg)
        q_wall      side wall → gas            U·Awg·(T_lat − Tg)
        q_hx_gas    exchanger wall → gas       f_gas·α_bed·h_ext·(T_hx − Tg)
        q_hx_solid  exchanger wall → solid     f_sol·α_bed·h_wp·(T_hx − Ts)
        q_ads       adsorption heat → solid    φs·ρs·Σ(−ΔH_i)·∂q_i/∂t

    Returns:
        dict: q_gs, q_wall, q_hx_gas, q_hx_solid, q_ads, (N,) each, and hx (the exchanger
            terms of transfer.exchanger.exchanger_terms, None without exchanger).
    """
    pt = params.particle
    phi_s = 1.0 - pt.ead - pt.xi_pack
    zero = jnp.zeros(N)
    q_gs = hgs * params.geometry.Asg * (Ts - Tg)
    q_wall = zero
    q_hx_gas = zero
    q_hx_solid = zero
    hx = None
    if spec.side_wall:
        U = spec.side_wall(params, u, rhog, mug, kg, cp_mass)
        q_wall = U * params.geometry.Awg * (inp["T_lat"] - Tg)
    if spec.exchanger:
        hx = exchanger_terms(params, inp, N, Tf, T_hx, P, v, rhog, mug, kg, cp_mass)
        q_hx_gas = hx["f_gas"] * hx["alpha_bed"] * hx["h_ext"] * (T_hx - Tg)
        q_hx_solid = hx["f_sol"] * hx["h_wp"] * hx["alpha_bed"] * (T_hx - Ts)
    heat = -dH[0] * rate[0]
    for i in range(1, len(dH)):
        heat = heat - dH[i] * rate[i]
    q_ads = phi_s * pt.rhos * heat
    return dict(q_gs=q_gs, q_wall=q_wall, q_hx_gas=q_hx_gas, q_hx_solid=q_hx_solid,
                q_ads=q_ads, hx=hx)


def danckwerts_check(spec):
    """Raises if DANCKWERTS cannot be used with `spec` (GasBoundary.check)."""
    if spec.scheme == "vf" and spec.inlet_dirichlet:
        raise NotImplementedError("scheme='vf' with a gas inlet: no inlet_dirichlet.")


def danckwerts_velocity(inp, source, source_bed, Ct, Tg, P, z, dz_w, ead):
    """v = (N_in/ε + ∫₀^z source dz')/C_T and u = ε·v [m/s] (GasBoundary.velocity)."""
    v = (inp["N_in"] / ead + cumulative_trapezoid(source, z)) / Ct
    u = ead * v
    return v, u


def danckwerts_df_gradients(spec, inp, Cg, Tg, Ct, yc, v, u, Dax, lam, cp_molar,
                            dz, dz0, dzL, z, ead, molefrac):
    """DF gas gradients with the Danckwerts conditions above at z = 0, or held inlet
    values with `spec.inlet_dirichlet`, and zero gradient at z = L
    (GasBoundary.df_gradients)."""
    Nv = inp["N_in"] / ead
    dy = upwind_backward(yc, dz)
    dCt = upwind_backward(Ct, dz)
    dCt = dCt.at[0].set((Ct[1] - Ct[0]) / dz0)
    dCt = dCt.at[-1].set((Ct[-1] - Ct[-2]) / dzL)
    dT = upwind_backward(Tg, dz)
    if spec.inlet_dirichlet:
        dy = dy.at[0].set((yc[1] - yc[0]) / dz0)
        dT = dT.at[0].set((Tg[1] - Tg[0]) / dz0)
    else:
        dy0 = danckwerts_inlet_gradient(Nv, yc[0], inp["y_in"], Ct[0] * Dax[0])
        dT0 = danckwerts_inlet_gradient(Nv * cp_molar[0], Tg[0], inp["Tg_in"], lam[0])
        dy = dy.at[0].set(dy0)
        dT = dT.at[0].set(dT0)
    dC = upwind_backward(Cg, dz)
    dC = dC.at[0].set(Ct[0] * dy[0] + yc[0] * dCt[0])
    hL = z[-1] - z[-2]
    if molefrac:
        disp = grad_central(zero_end_flux(Ct * Dax * dy, "z=L"), z)
        disp = disp.at[-1].set(zero_gradient_d2C_dz2(yc, hL, "z=L", Ct[-1] * Dax[-1]))
    else:
        disp = Dax * grad_central(zero_end_flux(dC, "z=L"), z)
        disp = disp.at[-1].set(zero_gradient_d2C_dz2(Cg, hL, "z=L", Dax[-1]))
    cond = grad_central(zero_end_flux(lam * dT, "z=L"), z)
    cond = cond.at[-1].set(zero_gradient_d2C_dz2(Tg, hL, "z=L", lam[-1]))
    return dict(dC_dz=dC, dTg_dz=dT, dCt_dz=dCt, disp=disp, cond=cond)


def danckwerts_vf_velocity(spec, inp, Tg, Ct, source, zc, zf, vol, dzc, ead, cp_molar, rcp, lim):
    """VF face velocities u_f = (N_in + cumulative source)/C_T,f (GasBoundary.vf_velocity)."""
    Tg_f, Ct_f, cum_f = vf_inlet_face_state(inp, Tg, source, zc, zf, vol, dzc, ead)
    u_f = (inp["N_in"] + cum_f) / Ct_f
    heat_in = inp["N_in"] * cp_molar[0]
    return u_f, u_f[1:-1], heat_in


def vf_inlet_face_state(inp, Tg, source, zc, zf, vol, dzc, ead):
    """VF with a gas inlet at z = 0: Tg and C_T at the faces, and the cumulative bed source."""
    w = (zf[1:-1] - zc[:-1]) / dzc
    Tg_f = jnp.concatenate([jnp.array([inp["Tg_in"]]), (1.0 - w) * Tg[:-1] + w * Tg[1:],
                            Tg[-1:]])
    Ct_f = jnp.maximum(inp["P_Pa"] / (R * Tg_f), C_FLOOR)
    cum_f = jnp.concatenate([jnp.zeros(1), jnp.cumsum(ead * source * vol)])
    return Tg_f, Ct_f, cum_f


def vf_closed_end_velocity(spec, G, default, Ct, zc, zf, lim, ead):
    """
    VF with one closed end: superficial face velocity u_f = ε·G/C_T,f, with
    G = Σ source·vol from the closed end and C_T reconstructed at the faces.

    Args:
        spec (ZoneSpec): The zone (its `gas_upwind`).
        G (jnp.ndarray): Cumulative source on the faces, (N+1,).
        default (float): +1 (gas expected upward) or −1, used with gas_upwind="fixed".
        Ct (jnp.ndarray): Total gas concentration in the cells [mol/m³], (N,).
        zc (jnp.ndarray): Cell centers [m], (N,).
        zf (jnp.ndarray): Cell faces [m], (N+1,).
        lim (str): Slope limiter.
        ead (float): Bed void fraction ε.

    Returns:
        tuple: (u_f [m/s], (N+1,); upwind sign at the internal faces, (N−1,)).
    """
    N = zc.shape[0]
    sign = G[1:-1] if spec.gas_upwind == "sign" else default * jnp.ones(N - 1)
    Ct_f = faces_with_ends(Ct, sign, zc, zf, lim)
    u_f = ead * G / jnp.maximum(jnp.abs(Ct_f), C_FLOOR)
    return u_f, sign


def vf_inlet_end_fluxes(inp, u_f, Cg, h, rcp, heat_in):
    """VF with a gas inlet at z = 0: inlet fluxes at z = 0 and free outlet at z = L."""
    z0 = (inlet_flux(inp["N_in"], inp["y_in"]), inlet_flux(heat_in, inp["Tg_in"]), heat_in)
    zL = (outlet_flux(u_f[-1], Cg[-1]), outlet_flux(u_f[-1], h[-1]),
          outlet_flux(u_f[-1], rcp[-1]))
    return z0, zL


DANCKWERTS = GasBoundary("danckwerts_inlet", "inlet_bottom",
                         check=danckwerts_check,
                         velocity=danckwerts_velocity,
                         df_gradients=danckwerts_df_gradients,
                         vf_velocity=danckwerts_vf_velocity,
                         vf_end_fluxes=vf_inlet_end_fluxes)


def df_transport(spec, params, inp, Cg, qi, Tg, Ts, Ct, v, u, vs, Dax, lam, cp_molar, source):
    """Transport terms in finite differences (scheme="df"). Cg and Dax: one (N,) array per
    explicit species; adv_C and disp are tuples in the same order."""
    geo, pt = params.geometry, params.particle
    dz, z = geo.dz, geo.z
    dz0 = dz[0] if jnp.ndim(dz) > 0 else dz
    dzL = dz[-1] if jnp.ndim(dz) > 0 else dz
    molefrac = params.disp_mode == "mole_fraction"
    if params.disp_mode not in ("mole_fraction", "concentration"):
        raise ValueError(f"unknown disp_mode: {params.disp_mode!r}.")
    adv_C, disp, thermal = [], [], None
    for i, C in enumerate(Cg):
        yc = C / Ct
        gas = spec.gas_bc.df_gradients(spec, species_inputs(inp, i), C, Tg, Ct, yc, v, u,
                                       Dax[i], lam, cp_molar, dz, dz0, dzL, z, pt.ead, molefrac)
        adv_C.append(-v * gas["dC_dz"] - (C / Ct) * source + (C / Ct) * v * gas["dCt_dz"])
        disp.append(gas["disp"])
        thermal = thermal or gas
    return dict(
        adv_C=tuple(adv_C),
        disp=tuple(disp),
        adv_T=-v * thermal["dTg_dz"],
        cond=thermal["cond"],
        adv_q=-vs * upwind_forward(qi, dz),
        adv_Ts=-vs * upwind_forward(Ts, dz),
        cond_pack=pt.xi_pack * pt.lambda_pack * grad_central(grad_central(Ts, z), z))


def vf_mesh(z, dz_w, limiter):
    """VF cells: centers = mesh nodes, faces at the midpoints and the ends, widths
    from the faces (half cells at the ends)."""
    zf = cell_faces(z)
    return z, zf, zf[1:] - zf[:-1], limiter


def vf_transport(spec, inp, Cg, qi, Tg, Ts, Ct, P, cp_molar, rcp, Dax, lam, source, vs, z,
                 dz_w, ead, xi, lam_pack, disp_mode):
    """
    Transport terms in conservative finite volumes (scheme="vf"). Fluxes per bed area,
    positive upward:

        gas, each explicit species
                   u·C − ε·C_T·D_z·∂y/∂z   (−ε·D_z·∂C/∂z with disp_mode="concentration")
        gas heat   u·ρcp·Tg − ε·λ·∂Tg/∂z   (energy in non-conservative form)
        solid      v_s·q,  v_s·Ts,  −ξ·λ_pack·∂Ts/∂z

    The face velocity comes from the total continuity summed cell by cell (`gas_bc`).

    Returns:
        dict: adv_C and disp (tuples, one per explicit species), adv_T, cond, adv_q,
            adv_Ts, cond_pack, and u_face, flux_gas_face, heat_in for the balance terms.
    """
    zc, zf, vol, lim = vf_mesh(z, dz_w, spec.limiter)
    dzc = zc[1:] - zc[:-1]

    u_f, sign, heat_in = spec.gas_bc.vf_velocity(spec, inp, Tg, Ct, source, zc, zf, vol, dzc,
                                                 ead, cp_molar, rcp, lim)
    h = rcp * Tg
    adv_C, disp, flux_face, thermal = [], [], [], None
    for i, C in enumerate(Cg):
        (G0, H0, M0), (GL, HL, ML) = spec.gas_bc.vf_end_fluxes(species_inputs(inp, i), u_f, C,
                                                               h, rcp, heat_in)
        thermal = thermal or (H0, M0, HL, ML)
        G_adv = face_fluxes(G0, (u_f * faces_with_ends(C, sign, zc, zf, lim))[1:-1], GL)
        if disp_mode == "mole_fraction":
            yc = C / Ct
            Ct_m = 0.5 * (Ct[:-1] + Ct[1:])
            g_dif = -ead * Ct_m * harmonic_mean(Dax[i]) * (yc[1:] - yc[:-1]) / dzc
        else:
            g_dif = -ead * harmonic_mean(Dax[i]) * (C[1:] - C[:-1]) / dzc
        G_dif = no_dispersion_at_ends(g_dif)
        adv_C.append(-divergence(G_adv, vol) / ead)
        disp.append(-divergence(G_dif, vol) / ead)
        flux_face.append(G_adv + G_dif)
    H0, M0, HL, ML = thermal
    H_adv = face_fluxes(H0, (u_f * faces_with_ends(h, sign, zc, zf, lim))[1:-1], HL)
    M_f = face_fluxes(M0, (u_f * faces_with_ends(rcp, sign, zc, zf, lim))[1:-1], ML)

    adv_T = -divergence(H_adv, vol) / (ead * rcp)
    adv_T = adv_T + Tg * (M_f[1:] - M_f[:-1]) / vol / (ead * rcp)
    Q_dif = no_dispersion_at_ends(-ead * harmonic_mean(lam) * (Tg[1:] - Tg[:-1]) / dzc)

    q_in = jnp.stack([inp["q_in"][i] * jnp.ones(()) for i in range(qi.shape[0])])
    q_f = face_values(qi, limited_slopes(qi, zc, lim), zc, zf, vs)
    F_q = face_fluxes(outlet_flux(vs, qi[:, :1]), vs * q_f, inlet_flux(vs, q_in[:, None]))
    Ts_f = face_values(Ts, limited_slopes(Ts, zc, lim), zc, zf, vs)
    F_Ts = face_fluxes(outlet_flux(vs, Ts[0]), vs * Ts_f, inlet_flux(vs, inp["Ts_in"]))
    G_cond = no_dispersion_at_ends(-xi * lam_pack * (Ts[1:] - Ts[:-1]) / dzc)

    return dict(adv_C=tuple(adv_C), disp=tuple(disp),
                adv_T=adv_T, cond=-divergence(Q_dif, vol) / ead,
                adv_q=-divergence(F_q, vol), adv_Ts=-divergence(F_Ts, vol),
                cond_pack=-divergence(G_cond, vol),
                u_face=u_f, flux_gas_face=tuple(flux_face), heat_in=heat_in)


def end_face_velocity(u):
    """
    DF: superficial gas velocity on the N+1 faces, the end faces taking the end nodes.

    Args:
        u (jnp.ndarray): Superficial gas velocity at the nodes [m/s], (N,).

    Returns:
        jnp.ndarray: Velocity on the faces [m/s], (N+1,); only the two ends are used by
            the end-flux functions.
    """
    middle = 0.5 * (u[:-1] + u[1:])
    return jnp.concatenate([u[:1], middle, u[-1:]])


def gas_end_fluxes(spec, inp, u_f, heat_in, C, rcp, mole_fraction_in=None):
    """
    Gas molar flux per bed area at z = 0 and z = L (positive upward), from the zone's
    own boundary condition (`gas_bc.vf_end_fluxes`).

    Args:
        spec (ZoneSpec): The zone.
        inp (dict): zone_inputs.
        u_f (jnp.ndarray): Superficial velocity on the faces [m/s], (N+1,).
        heat_in: The inlet data returned by `gas_bc.vf_velocity`.
        C (jnp.ndarray): The concentration carried out of the end cells [mol/m³], (N,):
            Cg of an explicit species, C_T for the total gas.
        rcp (jnp.ndarray): ρ·cp of the gas [J/(m³·K)], (N,) (needed by the function,
            not used here).
        mole_fraction_in (float): None keeps the inlet mole fractions of `inp` (those of
            one species, species_inputs); 1.0 for the total gas.

    Returns:
        tuple: (flux at z = 0, flux at z = L) [mol/(m²·s)].
    """
    inp_for_balance = dict(inp)
    if mole_fraction_in is not None:
        inp_for_balance["y_in"] = mole_fraction_in
        inp_for_balance["y_top"] = mole_fraction_in

    h = rcp
    (flux_z0, _, _), (flux_zL, _, _) = spec.gas_bc.vf_end_fluxes(inp_for_balance, u_f, C, h,
                                                                 rcp, heat_in)
    return flux_z0, flux_zL


def balance_terms(spec, params, inp, tr, q, solid_capacity, Cg, Ct, qi, Tg, Ts, u, rcp, cp_molar,
                  source):
    """
    The terms of the zone's own balance equations, so that a mass or energy balance over
    the whole bed only sums them (analysis.balance). Each term is the one that enters
    dy/dt, multiplied by its capacity:

        mass of an explicit species
                   Σ w·(ε·∂Cg/∂t + φs·ρs·∂q/∂t) = gas end fluxes + solid end fluxes
        energy     Σ w·(ε·ρcp·∂Tg/∂t + (φs·ρs·cps + ξ·ρ_pk·cp_pk)·∂Ts/∂t)
                     = gas transport + (φs·ρs·cps + f_adv·ξ·ρ_pk·cp_pk)·(solid end fluxes)
                       + Σ w·(q_wall + q_hx_gas + q_hx_solid + q_ads + cond_pack)

    The gas-solid exchanges (K·(q* − q) and q_gs) enter one equation with + and the other
    with −, so they cancel in the sum and are not here. The gas energy is in non-conservative
    form in both schemes, so its transport enters as the model term integrated over the
    bed, ε·(ρcp·adv_T + cond).

    Args:
        spec (ZoneSpec): The zone.
        params (AdsorptionParams | DesorptionParams): The zone parameters.
        inp (dict): zone_inputs.
        tr (dict): The transport terms (vf_transport or df_transport).
        q (dict): The heat exchange terms (heat_exchange_fluxes).
        solid_capacity (dict): The heat capacities of solid_energy_balance (accumulation,
            advected) [J/(m³·K)].
        Cg (tuple): The concentrations of the explicit species [mol/m³], (N,) each.
        Ct (jnp.ndarray): Total gas concentration [mol/m³], (N,).
        qi (jnp.ndarray): Loadings [mol/kg], (n_adsorbing, N).
        Tg (jnp.ndarray): Gas temperature [K], (N,).
        Ts (jnp.ndarray): Solid temperature [K], (N,), with the inlet value at z = L in df.
        u (jnp.ndarray): Superficial gas velocity at the nodes [m/s], (N,).
        rcp (jnp.ndarray): ρ·cp of the gas [J/(m³·K)], (N,).
        cp_molar (jnp.ndarray): Molar cp of the gas [J/(mol·K)], (N,).
        source (jnp.ndarray): Gas released by the solid per gas volume [mol/(m³·s)], (N,).

    Returns:
        dict: The terms; fluxes per bed area, positive upward; per-cell terms per bed
            volume.
    """
    pt, geo = params.particle, params.geometry
    N = Ct.shape[0]
    vs = inp["vs"]

    zc, zf, cell_width, lim = vf_mesh(geo.z, geo.dz_w, spec.limiter)

    if spec.scheme == "vf":
        u_f = tr["u_face"]
        heat_in = tr["heat_in"]
    else:
        u_f = end_face_velocity(u)
        dzc = zc[1:] - zc[:-1]
        _, _, heat_in = spec.gas_bc.vf_velocity(spec, inp, Tg, Ct, source, zc, zf, cell_width,
                                                dzc, pt.ead, cp_molar, rcp, lim)

    gas_end = {s: gas_end_fluxes(spec, species_inputs(inp, i), u_f, heat_in, Cg[i], rcp)
               for i, s in enumerate(spec.species.explicit)}
    gas_total_end = gas_end_fluxes(spec, inp, u_f, heat_in, Ct, rcp, mole_fraction_in=1.0)

    q_in = solid_inlet_loadings(inp, qi.shape[0])
    solid_q_end = (outlet_flux(vs, qi[:, 0]), inlet_flux(vs, q_in))
    solid_T_end = (outlet_flux(vs, Ts[0]), inlet_flux(vs, inp["Ts_in"]))

    gas_energy_transport = pt.ead * (rcp * tr["adv_T"] + tr["cond"])

    ones = jnp.ones(N)
    return dict(
        cell_width=cell_width,
        porosity=pt.ead,
        solid_density=(1.0 - pt.ead - pt.xi_pack) * pt.rhos,
        gas_end=gas_end,
        gas_total_end=gas_total_end,
        solid_q_end=solid_q_end,
        solid_T_end=solid_T_end,
        solid_accumulation_capacity=solid_capacity["accumulation"] * ones,
        solid_advected_capacity=solid_capacity["advected"] * ones,
        gas_heat_capacity=pt.ead * rcp,
        gas_energy_transport=gas_energy_transport,
        q_wall=q["q_wall"],
        q_hx_gas=q["q_hx_gas"],
        q_hx_solid=q["q_hx_solid"],
        q_ads=q["q_ads"],
        cond_pack=tr["cond_pack"])


def gas_solid_rhs(y, params, spec, return_aux=False):
    """Right-hand side of the zones with a gas phase (layout of spec.species)."""
    check_scheme(spec)
    check_species(params, spec)
    vf = spec.scheme == "vf"
    inp = zone_inputs(params, spec)
    pt, geo = params.particle, params.geometry
    vs = inp["vs"]

    N, Cg, qi, Tg, Ts, Tf, T_hx = unpack_state(y, spec)
    if not vf:
        qi, Ts, Tf = impose_inlets_df(spec, inp, qi, Ts, Tf)

    P, Ct, y_gas = pressure_and_composition(params, inp, Cg, Tg, N, spec.species)
    rhog, mug, kg, cp_molar, cp_mass, Dm, Sc = gas_phase_properties(params, Tg, P, y_gas,
                                                                    spec.species)

    rate, k_ldf, dH = adsorption_rates(params, spec, inp, Tg, P, y_gas, qi, Ts, Dm, rhog,
                                       mug, Sc)
    source, source_bed = gas_source(pt, rate)

    v, u = gas_velocity(spec, inp, source, source_bed, Ct, Tg, P, geo.z, geo.dz_w, pt.ead)
    v_rel = reynolds_velocity(params, u, vs)
    hgs, lam, Dax_sp = transport_coefficients(params, spec, rhog, mug, kg, cp_mass, v, v_rel,
                                              Dm, Sc)

    rcp = rhog * cp_mass
    if vf:
        tr = vf_transport(spec, inp, Cg, qi, Tg, Ts, Ct, P, cp_molar, rcp, Dax_sp, lam, source,
                          vs, geo.z, geo.dz_w, pt.ead, pt.xi_pack, pt.lambda_pack, params.disp_mode)
    else:
        tr = df_transport(spec, params, inp, Cg, qi, Tg, Ts, Ct, v, u, vs, Dax_sp, lam, cp_molar,
                          source)

    q = heat_exchange_fluxes(params, spec, inp, N, Tg, Ts, Tf, T_hx, P, v, u, rhog, mug, kg,
                             cp_mass, hgs, rate, dH)

    phi_s = 1.0 - pt.ead - pt.xi_pack
    dqi_dt = solid_mass_balance(tr["adv_q"], rate)
    sp = spec.species
    dCg_dt = [gas_mass_balance(tr["adv_C"][i], tr["disp"][i], phi_s, pt.rhos, pt.ead,
                               rate[sp.ads_index(s)] if s in sp.adsorbing else None)
              for i, s in enumerate(sp.explicit)]
    dTg_dt = gas_energy_balance(tr["adv_T"], tr["cond"], rcp, pt.ead, q["q_gs"], q["q_wall"],
                                q["q_hx_gas"])
    dTs_dt, solid_capacity = solid_energy_balance(pt, tr["adv_Ts"], q["q_gs"], q["q_hx_solid"],
                                                  q["q_ads"], tr["cond_pack"], return_terms=True)

    if not vf:
        dqi_dt, dTs_dt = hold_fixed_value(dqi_dt, "z=L"), hold_fixed_value(dTs_dt, "z=L")
    if spec.gas == "inlet_bottom" and spec.inlet_dirichlet:
        dCg_dt = [d.at[0].set(0.0) for d in dCg_dt]
        dTg_dt = dTg_dt.at[0].set(0.0)

    out = dCg_dt + [dqi_dt[i] for i in range(len(sp.adsorbing))] + [dTg_dt, dTs_dt]
    if spec.exchanger:
        out += exchanger_balances(params, q["hx"], N, Tg, Ts, Tf, T_hx, geo.dz,
                                  vf_cells=vf_mesh(geo.z, geo.dz_w, spec.limiter) if vf else None)
    dy_dt = jnp.concatenate(out)
    if return_aux:
        aux = dict(u=u, v=v, Ct=Ct, Dax=dict(zip(sp.explicit, Dax_sp)), source=source, rate=rate, k_ldf=k_ldf,
                   rcp=rcp, q_wall=q["q_wall"],
                   q_hx_gas=q["q_hx_gas"], q_hx_solid=q["q_hx_solid"], q_ads=q["q_ads"])
        if vf:
            aux.update(u_face=tr["u_face"],
                       flux_gas_face=dict(zip(sp.explicit, tr["flux_gas_face"])))
        if spec.gas_bc.vf_end_fluxes is not None:
            aux["balance"] = balance_terms(spec, params, inp, tr, q, solid_capacity, Cg, Ct, qi,
                                           Tg, Ts, u, rcp, cp_molar, source)
        return dy_dt, aux
    return dy_dt


def exchanger_balances(params, hx, N, Tg, Ts, Tf, T_hx, dz, vf_cells=None):
    """
    Fluid and exchanger wall balances.

    Args:
        params (DesorptionParams): The zone parameters.
        hx (dict): The exchanger terms (heat_exchange_fluxes()["hx"]).
        N (int): Number of nodes.
        Tg, Ts, Tf, T_hx (jnp.ndarray): Gas, solid, fluid and wall temperatures [K], (N,).
        dz (float | jnp.ndarray): Node spacing [m] (DF).
        vf_cells (tuple): (zc, zf, vol, limiter) for the VF scheme: the fluid enters as the
            face flux u·Tf_in at z = 0, in the form −∂(u·T)/∂z + T·∂u/∂z. None: DF.

    Returns:
        list: [dTf/dt, dT_hx/dt] [K/s], (N,) each.

    Raises:
        ValueError: tf_mode="measured" without K_fluid_eff.
    """
    p = params.hx
    u_fz = hx["G_fluid"] / hx["rho_f"] * (hx["Lz"] / hx["Lx"])
    if vf_cells is None:
        adv_f = -u_fz * upwind_backward(Tf, dz)
    else:
        zc, zf, vol, lim = vf_cells
        uz = jnp.broadcast_to(u_fz, (N,))
        uz_f = faces_with_ends(uz, 1.0, zc, zf, lim)
        Tf_f = faces_with_ends(Tf, 1.0, zc, zf, lim)
        F_h = face_fluxes(inlet_flux(uz_f[:1], hx["Tf_in"]), (uz_f * Tf_f)[1:-1],
                          outlet_flux(uz_f[-1:], Tf[-1:]))
        adv_f = -(F_h[1:] - F_h[:-1]) / vol + Tf * (uz_f[1:] - uz_f[:-1]) / vol
    dTf_dt = fluid_energy_balance(adv_f, hx["alf_fluid"], hx["hft"],
                                  Tf, T_hx, hx["rho_f"], hx["cp_f"])
    q_fluid = hx["alf_t_int"] * hx["hft"] * (Tf - T_hx)
    if p.tf_mode == "measured":
        if p.K_fluid_eff is None:
            raise ValueError('tf_mode="measured" needs K_fluid_eff in the exchanger parameters.')
        dTf_dt = jnp.zeros(N)
        q_fluid = p.K_fluid_eff * (hx["Tf_in"] - T_hx)
    dTw_dt = exchanger_wall_energy_balance(
        p.rho_t * p.steel_fraction * p.cp_t,
        hx["f_gas"] * hx["alf_t_ext"] * hx["h_ext"] * (Tg - T_hx),
        hx["f_sol"] * hx["h_wp"] * hx["alf_t_ext"] * (Ts - T_hx),
        q_fluid)
    if p.wall_mode == "imposed":
        dTw_dt = jnp.zeros(N)
        dTf_dt = jnp.zeros(N)
    if vf_cells is None:
        dTf_dt = dTf_dt.at[0].set(0.0)
    return [dTf_dt, dTw_dt]


@partial(jit, static_argnames=("spec", "return_aux"))
def compute_derivatives(y, params, t, spec: ZoneSpec, return_aux: bool = False):
    """
    dy/dt of the zone described by `spec`.

    Args:
        y (jnp.ndarray): The state, in the layout of `spec`.
        params (AdsorptionParams | DesorptionParams | CoolingParams): The zone parameters.
        t (float): Time [s] (unused: the system is autonomous).
        spec (ZoneSpec): The zone (static).
        return_aux (bool): Also return aux. Without gas, aux has only `balance`. With gas:
            u, v, Ct, Dax (one per explicit species), source, rate and k_ldf
            (n_adsorbing, N), the energy terms (rcp, q_wall, q_hx_gas, q_hx_solid, q_ads)
            and `balance` (balance_terms), for balance checks and the a priori analysis.

    Returns:
        jnp.ndarray: dy/dt, or (dy/dt, aux) with `return_aux`.

    Raises:
        ValueError: A zone with both a side wall and an exchanger, or an invalid
            configuration (check_scheme, check_species).
    """
    if spec.gas == "none":
        if return_aux:
            return spec.gas_bc.rhs(y, params, return_aux=True, spec=spec)
        return spec.gas_bc.rhs(y, params, spec=spec)
    if spec.side_wall and spec.exchanger:
        raise ValueError("side wall and exchanger in the same zone are not implemented.")
    return gas_solid_rhs(y, params, spec, return_aux)


def scaled_atol(y0, spec, atol=1e-6, P_ref=None, q_ref=1.0, T_ref=1.0):
    """
    Absolute tolerance per state block, with the same relative weight in every variable:
    atol·C_T,ref for the gas (C_T,ref = P_ref/(R·mean Tg)), atol·q_ref for the
    loadings and atol·T_ref for the temperatures.

    Args:
        y0 (jnp.ndarray): Initial state (its Tg sets C_T,ref).
        spec (ZoneSpec): The zone.
        atol (float): Base absolute tolerance.
        P_ref (float): Reference pressure [Pa]; required in zones with gas.
        q_ref (float): Loading scale [mol/kg].
        T_ref (float): Temperature scale [K].

    Returns:
        jnp.ndarray: The tolerance per state entry, same shape as `y0`.

    Raises:
        ValueError: A zone with gas without `P_ref`.
    """
    nb = n_states(spec)
    N = y0.shape[0] // nb
    if spec.gas == "none":
        scales = [T_ref, T_ref, T_ref]
    else:
        k = spec.block("Tg")
        Tg = jnp.asarray(y0)[k * N:(k + 1) * N]
        if P_ref is None:
            raise ValueError("scaled_atol: give P_ref [Pa] in zones with gas.")
        Ct_ref = P_ref / (R * jnp.mean(Tg))
        scale = {"C": Ct_ref, "q": q_ref, "T": T_ref}
        scales = [scale[name[0]] for name in spec.layout]
    return jnp.concatenate([jnp.full(N, atol * e) for e in scales])


@lru_cache(maxsize=None)
def vector_field(spec):
    """f(t, y, params) of the zone, cached so that diffrax compiles it once per spec."""
    return lambda t, y, a: compute_derivatives(y, a, t, spec=spec)


def solve(spec, params, y0, t_final, solver="Kvaerno5", rtol=1e-6,
          atol=1e-6, scale_atol=True, stop_at_steady_state=True, ss_rtol=1e-6, ss_atol=1e-8,
          dt0=1e-7, max_steps=5_000_000, n_save=2, progress=False):
    """
    Integrate the zone up to t_final or, with `stop_at_steady_state`, until
    |dy/dt| ≤ ss_atol + ss_rtol·|y|.

    Args:
        spec (ZoneSpec): The zone.
        params (AdsorptionParams | DesorptionParams | CoolingParams): The zone parameters.
        y0 (jnp.ndarray): Initial state.
        t_final (float): Final time [s].
        solver (str): diffrax solver name.
        rtol (float): Relative tolerance of the step controller and the Newton solver.
        atol (float): Absolute tolerance (of the Newton solver; of the step controller
            when `scale_atol` is False).
        scale_atol (bool): Step-controller tolerance per state block (`scaled_atol`).
        stop_at_steady_state (bool): Stop when |dy/dt| ≤ ss_atol + ss_rtol·|y|.
        ss_rtol (float): Relative tolerance of the steady-state event.
        ss_atol (float): Absolute tolerance of the steady-state event.
        dt0 (float): Initial step [s].
        max_steps (int): Maximum number of steps.
        n_save (int): Number of saved times without the steady-state stop.
        progress (bool): Show a diffrax progress meter.

    Returns:
        diffrax.Solution: The solution; ys[-1] is the final state.
    """
    if scale_atol:
        P_ref = None if spec.gas == "none" else params.inputs.pressure_Pa
        atol_vec = scaled_atol(y0, spec, atol, P_ref=P_ref)
    else:
        atol_vec = atol
    return integrate(vector_field(spec), y0, params, t_final, solver=solver, rtol=rtol,
                     atol=atol, step_atol=atol_vec, stop_at_steady_state=stop_at_steady_state,
                     ss_rtol=ss_rtol, ss_atol=ss_atol, dt0=dt0, max_steps=max_steps,
                     n_save=n_save, progress=progress)
