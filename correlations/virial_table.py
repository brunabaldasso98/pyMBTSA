"""
Tabulated multicomponent Virial isotherm, used by `isotherm_mode="virial_tab"`.
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import fsolve

from pyMBTSA.correlations import adsorption
from pyMBTSA.utils.constants import COEF_FLOOR, PA_PER_BAR, R


def solve_virial_grid(vp, T_K, y_grid, P_bar):
    """
    Equilibrium loadings of the Virial isotherm on a `(T, y_CO2)` grid, with SciPy.

    The solver marches in `y` and takes the previous solution as initial guess. A root off
    the physical branch is rejected, with the criterion of `adsorption.virial_stable`. The
    function runs in NumPy, outside JAX.

    Args:
        vp (VirialParams): Virial parameters.
        T_K (numpy.ndarray): Temperature axis [K].
        y_grid (numpy.ndarray): CO₂ mole fraction axis [-].
        P_bar (float): Total pressure [bar].

    Returns:
        tuple: `(q0, q1)`, loadings of CO₂ and N₂, each of shape `(n_T, n_y)` [mol/kg].
            NaN where the physical branch has no root, at low temperature.
    """
    A0, A1 = np.array(vp.A0), np.array(vp.A1)
    B0, B1 = np.array(vp.B0), np.array(vp.B1)
    C0, C1 = np.array(vp.C0), np.array(vp.C1)
    KHi, dh = np.array(vp.KH_inf), np.array(vp.delh)

    q0 = np.full((T_K.size, y_grid.size), np.nan)
    q1 = np.full_like(q0, np.nan)

    for i, T in enumerate(T_K):
        A, B, C = A0 + A1 / T, B0 + B1 / T, C0 + C1 / T
        K = KHi * np.exp(dh / (R * T))

        def theta(q):
            S = q.sum()
            return (0.5 * (A * S + (A * q).sum())
                    + (B * S**2 + 2 * S * (B * q).sum()) / 3.0
                    + 0.25 * (C * S**3 + 3 * S**2 * (C * q).sum()))

        u_prev = None
        for j, y in enumerate(y_grid):
            Pi = np.array([y, 1.0 - y]) * P_bar
            lnKP = np.log(K * Pi)
            f = lambda u: u + theta(np.exp(u)) - lnKP

            def stable(u, h=1e-6):
                J = np.column_stack([(f(u + h * e) - f(u - h * e)) / (2 * h) for e in np.eye(2)])
                return J[0, 0] > 0 and J[1, 1] > 0 and np.linalg.det(J) > 0
            guesses = ([u_prev] if u_prev is not None else []) + [np.log(np.clip(K * Pi, 1e-12, 5.0))]
            for c in guesses:
                sol, _, ier, _ = fsolve(f, c, full_output=True)
                res = np.max(np.abs(f(sol)))
                accepted = (ier == 1 and res < 1e-8) or (
                    res < 1e-8 and np.all(np.isfinite(sol))
                    and (u_prev is None or np.max(np.abs(sol - u_prev)) < 1.0))
                if accepted and stable(sol):
                    q0[i, j], q1[i, j] = np.exp(sol)
                    u_prev = sol
                    break
            else:
                u_prev = None
    return q0, q1


def build_virial_table(vp, P_Pa, T_min_C=20.0, T_max_C=220.0, n_T=201,
                            log_y_min=-8.0, n_y=None, y_axis="logit",
                            logit_y_max=6.0):
    """
    Table of `ln q*_CO2` and `ln q*_N2` on a `(T, y_CO2)` grid, from the exact Virial isotherm.

    Cells without a root are filled with the mean of their finite neighbors along `y`;
    `outside_virial_domain` marks the points that depend on them.

    Args:
        vp (VirialParams): Virial parameters.
        P_Pa (float | array_like): Total pressure [Pa]. A scalar gives a 2-D table
            `(T, y)`; an increasing, uniform sequence adds a pressure axis (3-D table).
        T_min_C (float): Lower end of the temperature axis [°C].
        T_max_C (float): Upper end of the temperature axis [°C].
        n_T (int): Number of temperature nodes.
        log_y_min (float): Lower end of the `y` axis, in `log10(y)` or `log10(y/(1 - y))`.
        n_y (int | None): Number of `y` nodes. None gives 421 for `logit` and 241 for `log`.
        y_axis (str): `logit`, uniform in `log10(y/(1 - y))` from `log_y_min` to
            `logit_y_max` and refined near both pure gases, or `log`, uniform in `log10(y)`
            from `log_y_min` to `y = 0.99977`.
        logit_y_max (float): Upper end of the `logit` axis.

    Returns:
        dict: `T_K` [K], the `y` axis (`logit_y` or `log_y`), `P_Pa` [Pa] (and `P_grid`
            with a pressure axis), `lq0` and `lq1` [ln(mol/kg)], `no_root` (1.0 where the
            isotherm has no root) and `n_filled` (number of cells without a root).

    Raises:
        ValueError: `y_axis` is unknown, or the pressure sequence has fewer than 2 values
            or is not increasing and uniform.
    """
    T_K   = jnp.linspace(273.15 + T_min_C, 273.15 + T_max_C, n_T)
    if y_axis == "log":
        n_y = 241 if n_y is None else n_y
        log_y = jnp.linspace(log_y_min, -1e-4, n_y)
        y_grid = np.array([10.0 ** ly for ly in np.array(log_y)])
        axis = {"log_y": log_y}
    elif y_axis == "logit":
        n_y = 421 if n_y is None else n_y
        logit_y = jnp.linspace(log_y_min, logit_y_max, n_y)
        r = 10.0 ** np.asarray(logit_y)
        y_grid = r / (1.0 + r)
        axis = {"logit_y": logit_y}
    else:
        raise ValueError(f"unknown y_axis: {y_axis!r}. Use 'logit' or 'log'.")
    P_bar = P_Pa / PA_PER_BAR

    def one(T, ly):
        y = 10.0 ** ly
        q = adsorption.virial_solve_loadings(jnp.array([y, 1.0 - y]) * P_bar, T, vp)
        return q[0], q[1]

    P_list = np.atleast_1d(np.asarray(P_Pa, dtype=np.float64))
    scalar = (np.ndim(P_Pa) == 0)
    if not scalar:
        if P_list.size < 2:
            raise ValueError("a pressure sequence needs at least 2 values; "
                             "for a single pressure, pass the scalar.")
        d = np.diff(P_list)
        if np.any(d <= 0) or np.max(np.abs(d - d[0])) > 1e-6 * abs(d[0]):
            raise ValueError("the pressure grid must be increasing and uniform "
                             "(the interpolation computes the index directly). "
                             f"Got: {P_list}")
    grids = [solve_virial_grid(vp, np.array(T_K), y_grid, P_i / PA_PER_BAR)
               for P_i in P_list]
    q0, q1 = jnp.asarray(grids[0][0]), jnp.asarray(grids[0][1])

    def fill_isolated(Q):
        bad = ~jnp.isfinite(Q)
        left = jnp.concatenate([Q[:, :1], Q[:, :-1]], axis=1)
        right = jnp.concatenate([Q[:, 1:], Q[:, -1:]], axis=1)
        neighbours = jnp.where(jnp.isfinite(left) & jnp.isfinite(right), (left + right) / 2,
                        jnp.where(jnp.isfinite(left), left, right))
        return jnp.where(bad, neighbours, Q)

    n_filled = int(jnp.sum(~jnp.isfinite(q0)) + jnp.sum(~jnp.isfinite(q1)))
    no_root = [(~jnp.isfinite(q0) | ~jnp.isfinite(q1)).astype(jnp.float64)]
    q0, q1 = fill_isolated(q0), fill_isolated(q1)

    if scalar:
        return {"T_K": T_K, **axis, "P_Pa": P_Pa, "n_filled": n_filled,
                "no_root": no_root[0],
                "lq0": jnp.log(jnp.maximum(q0, COEF_FLOOR)),
                "lq1": jnp.log(jnp.maximum(q1, COEF_FLOOR))}

    lq0, lq1 = [jnp.log(jnp.maximum(q0, COEF_FLOOR))], [jnp.log(jnp.maximum(q1, COEF_FLOOR))]
    for tab_a, tab_b in grids[1:]:
        tab_a, tab_b = jnp.asarray(tab_a), jnp.asarray(tab_b)
        n_filled += int(jnp.sum(~jnp.isfinite(tab_a)) + jnp.sum(~jnp.isfinite(tab_b)))
        no_root.append((~jnp.isfinite(tab_a) | ~jnp.isfinite(tab_b)).astype(jnp.float64))
        tab_a, tab_b = fill_isolated(tab_a), fill_isolated(tab_b)
        lq0.append(jnp.log(jnp.maximum(tab_a, COEF_FLOOR)))
        lq1.append(jnp.log(jnp.maximum(tab_b, COEF_FLOOR)))
    return {"T_K": T_K, **axis, "P_Pa": jnp.asarray(P_list),
            "P_grid": jnp.asarray(P_list), "n_filled": n_filled,
            "no_root": jnp.stack(no_root),
            "lq0": jnp.stack(lq0), "lq1": jnp.stack(lq1)}


@jax.jit
def virial_from_table(Ts, P_Pa, y_gas, tab):
    """
    Equilibrium loadings interpolated from a table of `build_virial_table` [mol/kg].

    The signature is that of `adsorption.virial_isotherms`. A 2-D table is interpolated
    bilinearly in `(T, y)` and `P_Pa` is ignored, since the table holds one pressure. A 3-D
    table is also linear in `P`. Outside the grid the values saturate at the edges.

    Args:
        Ts (float | jax.Array): Solid temperature [K].
        P_Pa (float | jax.Array): Total pressure [Pa].
        y_gas (jax.Array): Mole fractions `[y_CO2, y_N2]` [-].
        tab (dict): Table of `build_virial_table`.

    Returns:
        tuple: `(qe_0, qe_1)`, loadings of CO₂ and N₂ [mol/kg].
    """
    T_K = tab["T_K"]
    if "logit_y" in tab:
        log_y = tab["logit_y"]
        r_min, r_max = 10.0 ** log_y[0], 10.0 ** log_y[-1]
        y0 = jnp.clip(y_gas[0], r_min / (1.0 + r_min), r_max / (1.0 + r_max))
        ly = jnp.log10(y0 / (1.0 - y0))
    else:
        log_y = tab["log_y"]
        ly = jnp.log10(jnp.clip(y_gas[0], 10.0 ** log_y[0], 1.0))
    T  = jnp.clip(Ts, T_K[0], T_K[-1])

    dT   = T_K[1] - T_K[0]
    dly  = log_y[1] - log_y[0]
    fi   = jnp.clip((T - T_K[0]) / dT, 0.0, T_K.size - 1.0001)
    fj   = jnp.clip((ly - log_y[0]) / dly, 0.0, log_y.size - 1.0001)
    i, j = fi.astype(jnp.int32), fj.astype(jnp.int32)
    a, b = fi - i, fj - j

    if tab["lq0"].ndim == 2:
        def bilin(Q):
            return ((1 - a) * (1 - b) * Q[i, j] + (1 - a) * b * Q[i, j + 1]
                    + a * (1 - b) * Q[i + 1, j] + a * b * Q[i + 1, j + 1])

        return jnp.exp(bilin(tab["lq0"])), jnp.exp(bilin(tab["lq1"]))

    Pg = tab["P_grid"]
    dP = Pg[1] - Pg[0]
    fk = jnp.clip((jnp.clip(P_Pa, Pg[0], Pg[-1]) - Pg[0]) / dP, 0.0, Pg.size - 1.0001)
    k  = fk.astype(jnp.int32)
    c  = fk - k

    def trilin(Q):
        def bl(m):
            return ((1 - a) * (1 - b) * Q[m, i, j] + (1 - a) * b * Q[m, i, j + 1]
                    + a * (1 - b) * Q[m, i + 1, j] + a * b * Q[m, i + 1, j + 1])
        return (1 - c) * bl(k) + c * bl(k + 1)

    return jnp.exp(trilin(tab["lq0"])), jnp.exp(trilin(tab["lq1"]))


def outside_virial_domain(Ts, P_Pa, y_co2, tab):
    """
    Points outside the region where the Virial isotherm has a solution.

    A point is outside when its interpolation uses a cell without a root, or when `Ts` is
    outside the grid, where the table saturates at its edge. The test is conservative by up
    to one grid cell. The function runs in NumPy, for post-processing.

    Args:
        Ts (array_like): Solid temperature [K].
        P_Pa (float | array_like): Total pressure [Pa], used only with a 3-D table.
        y_co2 (float | array_like): CO₂ mole fraction [-].
        tab (dict): Table of `build_virial_table`.

    Returns:
        numpy.ndarray: True outside the domain, with the shape of `Ts`.
    """
    Ts = np.atleast_1d(np.asarray(Ts, dtype=np.float64))
    y  = np.broadcast_to(np.asarray(y_co2, dtype=np.float64), Ts.shape)
    T_K = np.asarray(tab["T_K"])
    if "logit_y" in tab:
        axis = np.asarray(tab["logit_y"])
        r0, r1 = 10.0 ** axis[0], 10.0 ** axis[-1]
        yc = np.clip(y, r0 / (1 + r0), r1 / (1 + r1))
        ly = np.log10(yc / (1.0 - yc))
    else:
        axis = np.asarray(tab["log_y"])
        ly = np.log10(np.clip(y, 10.0 ** axis[0], 1.0))
    T = np.clip(Ts, T_K[0], T_K[-1])
    i = np.clip((T - T_K[0]) / (T_K[1] - T_K[0]), 0, T_K.size - 1.0001).astype(int)
    j = np.clip((ly - axis[0]) / (axis[1] - axis[0]), 0, axis.size - 1.0001).astype(int)
    M = np.asarray(tab["no_root"]) > 0.5
    if M.ndim == 3:
        Pg = np.asarray(tab["P_grid"])
        k = np.clip((np.clip(P_Pa, Pg[0], Pg[-1]) - Pg[0]) / (Pg[1] - Pg[0]),
                    0, Pg.size - 1.0001).astype(int)
        M = M[k] | M[k + 1]
    bad = M[i, j] | M[i + 1, j] | M[i, j + 1] | M[i + 1, j + 1]
    return bad | (Ts < T_K[0]) | (Ts > T_K[-1])


def table_interpolation_error(vp, tab, n_samples=400, seed=0, T_min_K=None):
    """
    Maximum relative interpolation error of the table against the exact Virial isotherm [-].

    The error is sampled at random points over the table. A value above about 1e-3 calls
    for a finer grid.

    Args:
        vp (VirialParams): Virial parameters.
        tab (dict): Table of `build_virial_table`.
        n_samples (int): Number of random points.
        seed (int): Seed of the random generator.
        T_min_K (float | None): Lower temperature of the samples [K]. None uses the whole
            temperature axis.

    Returns:
        tuple: `(err_CO2, err_N2)` [-].
    """
    A0, A1 = np.array(vp.A0), np.array(vp.A1)
    B0, B1 = np.array(vp.B0), np.array(vp.B1)
    C0, C1 = np.array(vp.C0), np.array(vp.C1)
    KHi, dh = np.array(vp.KH_inf), np.array(vp.delh)

    rng = np.random.default_rng(seed)
    T_K = np.asarray(tab["T_K"])
    if "logit_y" in tab:
        axis = np.asarray(tab["logit_y"])
        x = rng.uniform(axis[0], axis[-1], n_samples)
        y = 10.0 ** x / (1.0 + 10.0 ** x)
    else:
        axis = np.asarray(tab["log_y"])
        y = 10.0 ** rng.uniform(axis[0], axis[-1], n_samples)
    T = rng.uniform(T_K[0] if T_min_K is None else max(T_K[0], T_min_K), T_K[-1], n_samples)
    if tab["lq0"].ndim == 3:
        Pg = np.asarray(tab["P_grid"])
        P = rng.uniform(Pg[0], Pg[-1], n_samples)
    else:
        P = np.full(n_samples, float(tab["P_Pa"]))

    rel = np.zeros((n_samples, 2))
    for k in range(n_samples):
        Tk = T[k]
        A, B, C = A0 + A1 / Tk, B0 + B1 / Tk, C0 + C1 / Tk
        K = KHi * np.exp(dh / (R * Tk))
        Pi = np.array([y[k], 1.0 - y[k]]) * P[k] / PA_PER_BAR

        def g(u):
            q = np.exp(u); S = q.sum()
            th = (0.5 * (A * S + (A * q).sum())
                  + (B * S**2 + 2 * S * (B * q).sum()) / 3.0
                  + 0.25 * (C * S**3 + 3 * S**2 * (C * q).sum()))
            return u + th - np.log(K * Pi)
        it = np.array(virial_from_table(jnp.array(Tk), jnp.array(P[k]),
                                      jnp.array([y[k], 1.0 - y[k]]), tab))
        sol, _, ier, _ = fsolve(g, np.log(it), full_output=True, xtol=1e-13)
        if ier == 1 and np.max(np.abs(g(sol))) < 1e-9:
            ex = np.exp(sol)
            rel[k] = np.abs(it - ex) / np.maximum(ex, 1e-30)
    return float(rel[:, 0].max()), float(rel[:, 1].max())
