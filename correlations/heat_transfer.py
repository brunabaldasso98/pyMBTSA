"""
Heat transfer coefficients of the zones.
"""
import jax.numpy as jnp
from jax import jit

from pyMBTSA.dimensionless.numbers import peclet_solid, prandtl, reynolds
from pyMBTSA.properties.mixture import gas_properties
from pyMBTSA.utils.constants import EPS, G_GRAV


@jit
def nusselt_gunn(
    rho_gas,
    v_gas,
    mu_gas,
    k_gas,
    cp_gas,
    particle_diameter,
    void_fraction,
):
    """
    Particle Nusselt number in a packed bed, Gunn (1978) [-].

    The gas-particle closure used by default.

    Args:
        rho_gas (float | jax.Array): Gas density [kg/m³].
        v_gas (float | jax.Array): Gas velocity [m/s].
        mu_gas (float | jax.Array): Gas viscosity [Pa·s].
        k_gas (float | jax.Array): Gas thermal conductivity [W/(m·K)].
        cp_gas (float | jax.Array): Gas heat capacity [J/(kg·K)].
        particle_diameter (float | jax.Array): Particle diameter [m].
        void_fraction (float | jax.Array): Bed void fraction [-].

    Returns:
        float | jax.Array: Nusselt number [-].
    """

    Re = reynolds(
        rho_gas,
        v_gas,
        particle_diameter,
        mu_gas,
    )

    Pr = prandtl(
        cp_gas,
        mu_gas,
        k_gas,
    )

    Re = jnp.maximum(Re, EPS)
    Pr = jnp.maximum(Pr, EPS)

    diffusive_term = (
        (7.0 - 10.0 * void_fraction + 5.0 * void_fraction**2)
        * (1.0 + 0.7 * (Re**0.2) * (Pr ** (1.0 / 3.0)))
    )

    convective_term = (
        (1.33 - 2.4 * void_fraction + 1.2 * void_fraction**2)
        * (Re**0.7)
        * (Pr ** (1.0 / 3.0))
    )

    Nu = diffusive_term + convective_term

    return Nu


@jit
def overall_heat_transfer_wall(
    v_gas,
    rho_gas,
    mu_gas,
    k_gas,
    cp_gas,
    hydraulic_diameter,
    wall_thickness,
    k_wall,
    h_outer,
    aspect_ratio,
):
    """
    Overall heat transfer coefficient from the gas to the wall [W/(m²·K)].

    The gas side is a rectangular duct with aspect ratio `alpha = min(side)/max(side)`.

    ```text
    Re < 2300          Shah & London, laminar
    2300 <= Re <= 4000 linear blend
    Re > 4000          Gnielinski, with the Petukhov friction factor
    ```

    The outer convection is added when `h_outer` is given.

    Args:
        v_gas (float | jax.Array): Gas velocity [m/s].
        rho_gas (float | jax.Array): Gas density [kg/m³].
        mu_gas (float | jax.Array): Gas viscosity [Pa·s].
        k_gas (float | jax.Array): Gas thermal conductivity [W/(m·K)].
        cp_gas (float | jax.Array): Gas heat capacity [J/(kg·K)].
        hydraulic_diameter (float): Hydraulic diameter of the duct [m].
        wall_thickness (float): Wall thickness [m].
        k_wall (float): Wall thermal conductivity [W/(m·K)].
        h_outer (float | None): Outer convection coefficient [W/(m²·K)]. None when the
            imposed temperature is that of the wall surface.
        aspect_ratio (float): Aspect ratio of the duct [-].

    Returns:
        float | jax.Array: Overall coefficient [W/(m²·K)].
    """

    Re = jnp.maximum(jnp.abs(v_gas) * hydraulic_diameter * rho_gas / mu_gas, 1e-6)
    Pr = jnp.maximum(cp_gas * mu_gas / k_gas, 0.1)

    a = aspect_ratio
    Nu_lam = 7.541 * (
        1.0 - 2.610 * a + 4.970 * a**2 - 5.141 * a**3 + 2.232 * a**4
    )

    f = (1.82 * jnp.log10(jnp.maximum(Re, 2300.0)) - 1.64) ** (-2.0)

    Nu_turb = (
        (f / 8.0)
        * (Re - 1000.0)
        * Pr
        / (
            1.0
            + 12.7
            * jnp.sqrt(f / 8.0)
            * (Pr ** (2.0 / 3.0) - 1.0)
        )
    )

    alpha_trans = jnp.clip((Re - 2300.0) / 1700.0, 0.0, 1.0)
    Nu = jnp.where(
        Re < 2300.0,
        Nu_lam,
        (1.0 - alpha_trans) * Nu_lam + alpha_trans * Nu_turb,
    )

    h_inner = Nu * k_gas / hydraulic_diameter

    U = 1.0 / (
        1.0 / jnp.maximum(h_inner, 1e-3)
        + wall_thickness / k_wall
        + (0.0 if h_outer is None else 1.0 / h_outer)
    )

    return U


@jit
def axial_thermal_conductivity(Re, Pr, kg, v_gas, dp, rho_gas, cp_gas):
    """
    Effective axial thermal conductivity of the gas [W/(m·K)].

    The closure used by default.

    ```text
    Re < 2000           lam = kg + rho*cp*v**2*dp**2 / (192*alpha_g)   thermal Taylor-Aris
    Re > 3000           lam = kg + rho*cp*v*dp*0.05*sqrt(Re)           turbulent dispersion
    2000 <= Re <= 3000  linear interpolation
    ```

    Args:
        Re (float | jax.Array): Reynolds number [-].
        Pr (float | jax.Array): Prandtl number [-].
        kg (float | jax.Array): Gas thermal conductivity [W/(m·K)].
        v_gas (float | jax.Array): Gas velocity [m/s].
        dp (float | jax.Array): Length scale [m].
        rho_gas (float | jax.Array): Gas density [kg/m³].
        cp_gas (float | jax.Array): Gas heat capacity [J/(kg·K)].

    Returns:
        float | jax.Array: Axial thermal conductivity [W/(m·K)].
    """
    alpha_g = kg / (rho_gas * cp_gas)

    k_taylor   = (rho_gas * cp_gas * v_gas**2 * dp**2) / (192.0 * alpha_g)
    k_laminar  = kg + k_taylor

    k_turbulent = kg + rho_gas * cp_gas * v_gas * dp * 0.05 * jnp.sqrt(jnp.maximum(Re, 1e-6))

    k_eff = jnp.where(
        Re < 2000.0,
        k_laminar,
        jnp.where(
            Re < 3000.0,
            k_laminar + (Re - 2000.0) * (k_turbulent - k_laminar) / 1000.0,
            k_turbulent,
        ),
    )

    return k_eff


@jit
def fluid_tube_heat_transfer(Tf, P_Pa, y_co2, G_fluid, d_h, L_straight, tables):
    """
    Coefficient between the heating gas and the wall of a circular serpentine tube [W/(m²·K)].

    Regimes after Incropera:

    ```text
    Re < 2300, Gz < 0.05   Nu = 3.66
    Re < 2300, Gz >= 0.05  Hausen (1943)
    2300 <= Re < 4000      linear interpolation
    Re >= 4000             Gnielinski (1976)
    ```

    Args:
        Tf (float | jax.Array): Fluid temperature [K].
        P_Pa (float | jax.Array): Pressure [Pa].
        y_co2 (float | jax.Array): CO₂ mole fraction of the fluid [-].
        G_fluid (float | jax.Array): Mass flux, with `Re = G*d_h/mu` [kg/(m²·s)].
        d_h (float): Inner diameter [m].
        L_straight (float): Straight length between bends, for the Graetz number [m].
        tables (GasTables): Property tables of the gas.

    Returns:
        float | jax.Array: Heat transfer coefficient [W/(m²·K)].
    """
    _, muf, kf, _, cp_f, _ = gas_properties(Tf, P_Pa, y_co2, tables)

    Re_f = G_fluid * d_h / muf
    Pr_f = muf * cp_f / kf
    Gz   = (d_h / L_straight) * Re_f * Pr_f

    Nu_lam_dev    = 3.66
    Nu_lam_entry  = 3.66 + (0.0668 * Gz) / (1.0 + 0.04 * Gz ** (2.0 / 3.0))
    Nu_lam        = jnp.where(Gz < 0.05, Nu_lam_dev, Nu_lam_entry)

    Re_safe = jnp.maximum(Re_f, EPS)
    f       = (0.790 * jnp.log(Re_safe) - 1.64) ** (-2.0)
    Nu_turb = (f / 8.0 * (Re_f - 1000.0) * Pr_f) / (
        1.0 + 12.7 * jnp.sqrt(f / 8.0) * (Pr_f ** (2.0 / 3.0) - 1.0)
    )
    Nu_turb = jnp.maximum(Nu_turb, 3.66)

    alpha   = (Re_f - 2300.0) / (4000.0 - 2300.0)
    Nu_trans = (1.0 - alpha) * Nu_lam + alpha * Nu_turb

    Nu_f = jnp.where(
        Re_f < 2300.0,
        Nu_lam,
        jnp.where(Re_f < 4000.0, Nu_trans, Nu_turb),
    )

    return Nu_f * kf / d_h


@jit
def fluid_baffle_heat_transfer(Tf, Tw, P_Pa, y_co2, G_fluid, d_eq, tables):
    """
    Coefficient between the heating gas and the wall of the baffled ducts of the desorption plates [W/(m²·K)].

    Correlation of Kakaç (2012), with `Re` and `Nu` based on the equivalent diameter `d_eq`:

    ```text
    20 <= Re < 400   Nu = 0.471 * Re**0.5  * Pr**0.33 * (mu_b/mu_w)**0.14
    Re >= 1000       Nu = 0.1   * Re**0.76 * Pr**0.33 * (mu_b/mu_w)**0.14
    400 <= Re < 1000 linear interpolation
    ```

    Args:
        Tf (float | jax.Array): Bulk fluid temperature [K].
        Tw (float | jax.Array): Wall temperature [K].
        P_Pa (float | jax.Array): Pressure [Pa].
        y_co2 (float | jax.Array): CO₂ mole fraction of the fluid [-].
        G_fluid (float | jax.Array): Mass flux, with `Re = G*d_eq/mu` [kg/(m²·s)].
        d_eq (float): Equivalent diameter [m].
        tables (GasTables): Property tables of the gas.

    Returns:
        float | jax.Array: Heat transfer coefficient [W/(m²·K)].
    """
    _, muf, kf, _, cp_f, _ = gas_properties(Tf, P_Pa, y_co2, tables)
    _, muw, _,  _, _,    _ = gas_properties(Tw, P_Pa, y_co2, tables)

    Re_f  = G_fluid * d_eq / muf
    Pr_f  = muf * cp_f / kf
    visc_corr = (muf / muw) ** 0.14

    Nu_120 = 0.471 * jnp.maximum(Re_f, EPS) ** 0.5  * Pr_f ** 0.33 * visc_corr
    Nu_121 = 0.100 * jnp.maximum(Re_f, EPS) ** 0.76 * Pr_f ** 0.33 * visc_corr

    alpha = jnp.clip((Re_f - 400.0) / (1000.0 - 400.0), 0.0, 1.0)
    Nu_f  = (1.0 - alpha) * Nu_120 + alpha * Nu_121

    return Nu_f * kf / d_eq


@jit
def gas_plate_heat_transfer(v_gas, rho_gas, mu_gas, k_gas, cp_gas, plate_spacing):
    """
    Coefficient between the gas and the plates of a channel between parallel plates [W/(m²·K)].

    The hydraulic diameter is `d_h = 2*plate_spacing`.

    ```text
    Re < 2300   Nu = 7.54, Shah & London (1978)
    Re >= 2300  Gnielinski (1976), blended linearly up to Re = 4000
    ```

    Args:
        v_gas (float | jax.Array): Gas velocity [m/s].
        rho_gas (float | jax.Array): Gas density [kg/m³].
        mu_gas (float | jax.Array): Gas viscosity [Pa·s].
        k_gas (float | jax.Array): Gas thermal conductivity [W/(m·K)].
        cp_gas (float | jax.Array): Gas heat capacity [J/(kg·K)].
        plate_spacing (float): Distance between the plates [m].

    Returns:
        float | jax.Array: Heat transfer coefficient [W/(m²·K)].
    """
    d_h = 2.0 * plate_spacing
    Re  = jnp.maximum(jnp.abs(v_gas) * d_h * rho_gas / mu_gas, EPS)
    Pr  = cp_gas * mu_gas / k_gas

    Nu_lam = 7.54

    f        = (0.790 * jnp.log(Re) - 1.64) ** (-2.0)
    Nu_turb  = (f / 8.0) * (Re - 1000.0) * Pr / (
        1.0 + 12.7 * jnp.sqrt(f / 8.0) * (Pr ** (2.0 / 3.0) - 1.0)
    )
    Nu_turb  = jnp.maximum(Nu_turb, Nu_lam)

    alpha    = (Re - 2300.0) / 1700.0
    Nu_trans = (1.0 - alpha) * Nu_lam + alpha * Nu_turb

    Nu = jnp.where(
        Re < 2300.0,
        Nu_lam,
        jnp.where(Re < 4000.0, Nu_trans, Nu_turb),
    )
    return Nu * k_gas / d_h


@jit
def nusselt_akiyama(Re, Pr):
    """
    Particle Nusselt number in a countercurrent moving bed, Akiyama et al. (1993) [-].

    ```text
    Nu = 2.0 + 0.39 * Re**0.5 * Pr**(1/3)
    ```

    Args:
        Re (float | jax.Array): Reynolds number, based on the gas-solid relative velocity [-].
        Pr (float | jax.Array): Prandtl number [-].

    Returns:
        float | jax.Array: Nusselt number [-].
    """
    return 2.0 + 0.39 * jnp.sqrt(jnp.maximum(Re, EPS)) * jnp.maximum(Pr, EPS) ** (1.0 / 3.0)


@jit
def nusselt_wakao(Re, Pr):
    """
    Particle Nusselt number, Wakao et al. (1979) [-].

    The closure of Mondino et al. (2019), Tab. B8.

    ```text
    Nu = 2.0 + 1.1 * Re**0.6 * Pr**(1/3)
    ```

    Args:
        Re (float | jax.Array): Reynolds number [-].
        Pr (float | jax.Array): Prandtl number [-].

    Returns:
        float | jax.Array: Nusselt number [-].
    """
    return 2.0 + 1.1 * jnp.maximum(Re, EPS) ** 0.6 * jnp.maximum(Pr, EPS) ** (1.0 / 3.0)


@jit
def axial_thermal_conductivity_wakao(Re, Pr, kg):
    """
    Effective axial thermal conductivity of the gas, Wakao et al. (1979) [W/(m·K)].

    The closure of Mondino et al. (2019), Tab. B8.

    ```text
    lam_ax = kg * (7 + 0.5*Pr*Re)
    ```

    Args:
        Re (float | jax.Array): Reynolds number [-].
        Pr (float | jax.Array): Prandtl number [-].
        kg (float | jax.Array): Gas thermal conductivity [W/(m·K)].

    Returns:
        float | jax.Array: Axial thermal conductivity [W/(m·K)].
    """
    return kg * (7.0 + 0.5 * jnp.maximum(Pr, EPS) * jnp.maximum(Re, EPS))


@jit
def minimum_fluidization_velocity(dp, rho_s, rho_g, mu_g, phi_s, e_mf, g=G_GRAV):
    """
    Minimum fluidization velocity, from the Ergun equation [m/s].

    Kunii & Levenspiel (1969); Kim et al. (2016), Eq. 28. The velocity is the positive root
    of

    ```text
    1.75/(phi*e**3) * Re_mf**2 + 150*(1 - e)/(phi**2*e**3) * Re_mf = dp**3*rho_g*(rho_s - rho_g)*g/mu_g**2
    ```

    with `Re_mf = dp*v_mf*rho_g/mu_g`.

    Args:
        dp (float | jax.Array): Particle diameter [m].
        rho_s (float | jax.Array): Particle density [kg/m³].
        rho_g (float | jax.Array): Gas density [kg/m³].
        mu_g (float | jax.Array): Gas viscosity [Pa·s].
        phi_s (float | jax.Array): Particle sphericity [-].
        e_mf (float | jax.Array): Void fraction at minimum fluidization; the bed void fraction when it is
            not measured [-].
        g (float): Gravitational acceleration [m/s²].

    Returns:
        float | jax.Array: Minimum fluidization velocity [m/s].
    """
    a = 1.75 / (phi_s * e_mf**3)
    b = 150.0 * (1.0 - e_mf) / (phi_s**2 * e_mf**3)
    c = dp**3 * rho_g * jnp.maximum(rho_s - rho_g, EPS) * g / mu_g**2

    Re_mf = (-b + jnp.sqrt(b**2 + 4.0 * a * c)) / (2.0 * a)
    return jnp.maximum(Re_mf, EPS) * mu_g / (dp * rho_g)


@jit
def kim_renewal_bracket(v_gas_superficial, rho_g, mu_g, rho_s, dp, e, phi_s, a_h, g=G_GRAV):
    """
    Packet-renewal group of Kim et al. (2016), Eqs. 26-27 [-].

    ```text
    f_n = v_g / v_mf
    X   = g*dp / (v_mf**2 * (f_n - a_h)**2)
    ```

    Args:
        v_gas_superficial (float | jax.Array): Gas superficial velocity, magnitude [m/s].
        rho_g (float | jax.Array): Gas density [kg/m³].
        mu_g (float | jax.Array): Gas viscosity [Pa·s].
        rho_s (float | jax.Array): Particle density [kg/m³].
        dp (float | jax.Array): Particle diameter [m].
        e (float | jax.Array): Bed void fraction [-].
        phi_s (float | jax.Array): Particle sphericity [-].
        a_h (float | jax.Array): Empirical factor of Baskakov et al. (1973) [-].
        g (float): Gravitational acceleration [m/s²].

    Returns:
        tuple: `(X, v_mf)`, the group [-] and the minimum fluidization velocity [m/s].
    """
    v_mf = minimum_fluidization_velocity(dp, rho_s, rho_g, mu_g, phi_s, e, g)
    f_n  = v_gas_superficial / jnp.maximum(v_mf, EPS)
    X = g * dp / (
        jnp.maximum(v_mf, EPS) ** 2 * jnp.maximum((f_n - a_h) ** 2, EPS)
    )
    return X, v_mf


@jit
def kim_packet_fraction(v_gas_superficial, rho_g, mu_g, rho_s, dp, e, phi_s, a_h, g=G_GRAV):
    """
    Fraction of time the wall is covered by a solid packet, Kim et al. (2016) [-].

    ```text
    f_b = 0.33 * X**(-0.14),   limited to the range 0 to 1
    ```

    Args:
        v_gas_superficial (float | jax.Array): Gas superficial velocity, magnitude [m/s].
        rho_g (float | jax.Array): Gas density [kg/m³].
        mu_g (float | jax.Array): Gas viscosity [Pa·s].
        rho_s (float | jax.Array): Particle density [kg/m³].
        dp (float | jax.Array): Particle diameter [m].
        e (float | jax.Array): Bed void fraction [-].
        phi_s (float | jax.Array): Particle sphericity [-].
        a_h (float | jax.Array): Empirical factor of Baskakov et al. (1973) [-].
        g (float): Gravitational acceleration [m/s²].

    Returns:
        float | jax.Array: Packet fraction [-].
    """
    X, _ = kim_renewal_bracket(v_gas_superficial, rho_g, mu_g, rho_s, dp, e, phi_s, a_h, g)
    return jnp.clip(0.33 * jnp.maximum(X, EPS) ** (-0.14), 0.0, 1.0)


@jit
def kim_wall_to_gas_heat_transfer(rho_g, mu_g, k_g, cp_g, rho_s, dp, g=G_GRAV):
    """
    Coefficient between the wall and the gas of a moving bed, Kim et al. (2016), Eqs. 20-21 [W/(m²·K)].

    The coefficient does not depend on the gas velocity.

    ```text
    Ar = dp**3 * rho_g * (rho_s - rho_g) * g / mu_g**2
    Nu = 0.009 * Ar**0.5 * Pr**(1/3),   h = Nu*k_g/dp
    ```

    Args:
        rho_g (float | jax.Array): Gas density [kg/m³].
        mu_g (float | jax.Array): Gas viscosity [Pa·s].
        k_g (float | jax.Array): Gas thermal conductivity [W/(m·K)].
        cp_g (float | jax.Array): Gas heat capacity [J/(kg·K)].
        rho_s (float | jax.Array): Particle density [kg/m³].
        dp (float | jax.Array): Particle diameter [m].
        g (float): Gravitational acceleration [m/s²].

    Returns:
        float | jax.Array: Heat transfer coefficient [W/(m²·K)].
    """
    Pr = prandtl(cp_g, mu_g, k_g)
    Ar = dp**3 * rho_g * jnp.maximum(rho_s - rho_g, EPS) * g / jnp.maximum(mu_g, EPS) ** 2
    Nu = 0.009 * jnp.sqrt(jnp.maximum(Ar, EPS)) * Pr ** (1.0 / 3.0)
    return Nu * k_g / dp


@jit
def kim_wall_to_solid_heat_transfer(
    v_gas_superficial, rho_g, mu_g, k_g, rho_s, cp_s, k_s,
    dp, e, phi_s, d_tube, a_h, g=G_GRAV,
):
    """
    Coefficient between the wall and the solid of a moving bed [W/(m²·K)].

    Kim et al. (2016), Eqs. 22-23 and 26-27, after Baskakov et al. (1973):

    ```text
    k_pa = (3.58 - 2.5*e) * k_g * (k_s/k_g)**(0.46*(1 - e))
    tau  = 0.44 * X**0.14 * (dp/D)**0.225
    h_ws = 2 * sqrt(k_pa*rho_s*cp_s*(1 - e) / (pi*tau))
    ```

    The wall-gas term is not included; it is `kim_wall_to_gas_heat_transfer`.

    Args:
        v_gas_superficial (float | jax.Array): Gas superficial velocity, magnitude [m/s].
        rho_g (float | jax.Array): Gas density [kg/m³].
        mu_g (float | jax.Array): Gas viscosity [Pa·s].
        k_g (float | jax.Array): Gas thermal conductivity [W/(m·K)].
        rho_s (float | jax.Array): Particle density [kg/m³].
        cp_s (float | jax.Array): Particle heat capacity [J/(kg·K)].
        k_s (float | jax.Array): Particle thermal conductivity [W/(m·K)].
        dp (float | jax.Array): Particle diameter [m].
        e (float | jax.Array): Bed void fraction [-].
        phi_s (float | jax.Array): Particle sphericity [-].
        d_tube (float): Length scale `D`; for a channel between flat plates, its hydraulic
            diameter `2*plate_spacing` [m].
        a_h (float | jax.Array): Empirical factor, 0.7 to 0.9 in Baskakov et al. (1973) [-].
        g (float): Gravitational acceleration [m/s²].

    Returns:
        float | jax.Array: Heat transfer coefficient [W/(m²·K)].
    """
    X, _ = kim_renewal_bracket(v_gas_superficial, rho_g, mu_g, rho_s, dp, e, phi_s, a_h, g)

    tau = 0.44 * (jnp.maximum(X, EPS) ** 0.14 * (dp / d_tube) ** 0.225)

    k_pa = (3.58 - 2.5 * e) * k_g * jnp.maximum(k_s / k_g, EPS) ** (0.46 * (1.0 - e))

    h_ws = 2.0 * jnp.sqrt(
        jnp.maximum(k_pa * rho_s * cp_s * (1.0 - e) / (jnp.pi * jnp.maximum(tau, EPS)), 0.0)
    )
    return h_ws


def sorbent_tube_heat_transfer_mondino(vs, rho_b, cp_s, s_ext, k_g=0.10, a=0.808, b=0.445):
    """
    Coefficient between the sorbent and the tubes, measured by Mondino et al. (2022) [W/(m²·K)].

    Mondino et al. (2022), Eqs. 9-11, for activated carbon flowing across square tubes of
    8 mm rotated by 45°:

    ```text
    Pe = rho_b * cp_s * v_s * s_ext / k_g
    Nu = a * Pe**b
    h  = Nu * k_g / s_ext
    ```

    The correlation was measured for `v_s` from 2.4 to 7.7 mm/s. The paper does not give
    `k_g`; the value 0.10 W/(m·K) reproduces its Tab. 3 within 5 %. The exponent 0.445 is
    that of Eq. 11.

    Args:
        vs (float | jax.Array): Solid velocity [m/s].
        rho_b (float | jax.Array): Bulk density [kg/m³].
        cp_s (float | jax.Array): Sorbent heat capacity [J/(kg·K)].
        s_ext (float): Side of the tube [m].
        k_g (float): Gas thermal conductivity [W/(m·K)].
        a (float): Coefficient of the correlation [-].
        b (float): Exponent of the correlation [-].

    Returns:
        float | jax.Array: Heat transfer coefficient [W/(m²·K)].
    """
    Pe = peclet_solid(rho_b, cp_s, vs, s_ext, k_g)
    Nu = a * Pe ** b
    return Nu * k_g / s_ext


def liquid_tube_heat_transfer(mu, k, cp, G, d, L):
    """
    Coefficient between a liquid and the inner wall of a tube [W/(m²·K)].

    ```text
    Re < 2300         Mondino et al. (2022), Eq. 6, thermal entry length:
                      Nu = 3.66 + 0.065*X / (1 + 0.04*X**(2/3)),   X = (d/L)*Re*Pr
    2300 <= Re < 4000 linear interpolation
    Re >= 4000        Gnielinski (1976)
    ```

    The length `L = 0.600 m` reproduces the Nusselt number of Mondino et al. (2022), Tab. 3.

    Args:
        mu (float | jax.Array): Liquid viscosity [Pa·s].
        k (float | jax.Array): Liquid thermal conductivity [W/(m·K)].
        cp (float | jax.Array): Liquid heat capacity [J/(kg·K)].
        G (float | jax.Array): Mass flux [kg/(m²·s)].
        d (float): Inner diameter [m].
        L (float): Length for the Graetz number [m].

    Returns:
        float | jax.Array: Heat transfer coefficient [W/(m²·K)].
    """
    Re = G * d / mu
    Pr = mu * cp / k
    X = (d / L) * Re * Pr
    Nu_lam = 3.66 + 0.065 * X / (1.0 + 0.04 * X ** (2.0 / 3.0))
    Re_t = jnp.maximum(Re, 4000.0)
    f = (0.790 * jnp.log(Re_t) - 1.64) ** (-2.0)
    Nu_tur = (f / 8.0) * (Re_t - 1000.0) * Pr / (1.0 + 12.7 * jnp.sqrt(f / 8.0) * (Pr ** (2.0 / 3.0) - 1.0))
    a = jnp.clip((Re - 2300.0) / (4000.0 - 2300.0), 0.0, 1.0)
    Nu = (1.0 - a) * Nu_lam + a * Nu_tur
    return Nu * k / d


def oil_tube_heat_transfer(rho_oil, cp_oil, mu_oil, k_oil, uf_oil, d_h, Lx):
    """
    Coefficient between oil and the wall of a circular serpentine tube, node by node [W/(m²·K)].

    The regimes are those of `fluid_tube_heat_transfer`.

    Args:
        rho_oil (jax.Array): Oil density at each node [kg/m³].
        cp_oil (jax.Array): Oil heat capacity at each node [J/(kg·K)].
        mu_oil (jax.Array): Oil viscosity at each node [Pa·s].
        k_oil (jax.Array): Oil thermal conductivity at each node [W/(m·K)].
        uf_oil (float | jax.Array): Oil velocity in the tube [m/s].
        d_h (float): Inner diameter [m].
        Lx (float): Straight length for the Graetz number [m].

    Returns:
        jax.Array: Heat transfer coefficient at each node [W/(m²·K)].
    """
    Re = rho_oil * uf_oil * d_h / mu_oil
    Pr = mu_oil * cp_oil / k_oil
    Gz = (d_h / Lx) * Re * Pr

    Nu_lam_dev = 3.66
    Nu_lam_ent = 3.66 + (0.0668 * Gz) / (1.0 + 0.04 * Gz ** (2.0 / 3.0))
    Nu_lam     = jnp.where(Gz < 0.05, Nu_lam_dev, Nu_lam_ent)

    f_fric  = (0.790 * jnp.log(jnp.maximum(Re, 1e-6)) - 1.64) ** (-2)
    Nu_turb = (f_fric / 8.0 * (Re - 1000.0) * Pr) / \
              (1.0 + 12.7 * jnp.sqrt(f_fric / 8.0) * (Pr ** (2.0 / 3.0) - 1.0))
    Nu_turb = jnp.maximum(Nu_turb, 3.66)

    alpha    = (Re - 2300.0) / 1700.0
    Nu_trans = (1.0 - alpha) * Nu_lam + alpha * Nu_turb

    Nu = jnp.where(Re < 2300.0, Nu_lam,
         jnp.where(Re < 4000.0, Nu_trans, Nu_turb))

    return Nu * k_oil / d_h
