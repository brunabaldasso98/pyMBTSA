# Debugging and common errors

When a run fails or gives an unexpected result, the tools below help find the cause, and the tables at the end list the errors and warnings that pyMBTSA raises most often.

<div class="grid cards" markdown>

-   :material-flask-outline:{ .lg .middle } **[Start small](#start-small)**

    ---

    Reproduce the problem on a short run of one zone.

-   :material-bug-outline:{ .lg .middle } **[Look inside the code](#debugging-jax-code)**

    ---

    JAX and Diffrax tools to see values, NaNs and failed steps.

-   :material-alert-circle-outline:{ .lg .middle } **[Errors and warnings](#common-errors)**

    ---

    What each message means and how to fix it.

</div>

## Start small

A failing case is easier to study on a short run of one zone, since a coarse mesh and a short time compile and run in seconds:

```python
from pyMBTSA import Pipeline, read_case, set_log_level

set_log_level("DEBUG")                       # INFO is the default

d = read_case("inputs/mondino2022_zeolite_13x.yaml")
d["numerics"]["N"]["adsorption"] = 50
d["numerics"]["t_final_over_t_res"] = 0.5
b, sol = Pipeline(d).run_zone("adsorption")
print(sol.result, int(sol.stats["num_steps"]))
```

At the `DEBUG` level, the log also shows the initial conditions of each zone, such as the gas composition in equilibrium with the solid that enters.

## Debugging JAX code

The equations of each zone are compiled by JAX with `jit` and integrated by Diffrax. Inside compiled code the arrays are abstract tracers, so a plain `print` shows their shape and type, not their values, and the tools below work around that:

| Need | Tool |
|---|---|
| Print values inside compiled code | `jax.debug.print("Tg = {x}", x=Tg)` |
| Run without compiling, to use `print` and `pdb` | `with jax.disable_jit(): ...` |
| Stop at the first operation that gives NaN | `jax.config.update("jax_debug_nans", True)` |
| Stop at the first operation that gives `inf` | `jax.config.update("jax_debug_infs", True)` |
| Check the precision | `jax.config.jax_enable_x64` must be `True` |
| Choose the device | `JAX_PLATFORMS=cpu` or `CUDA_VISIBLE_DEVICES=1` |

Without compilation and with `jax_debug_nans`, a run is many times slower, so these tools are meant for the short run above, not for a production run.

!!! warning "64-bit floats"

    Importing `pyMBTSA` turns on 64-bit floats in JAX, but arrays created before the import
    stay in 32 bits, which is not enough for the stiff zone equations. Import `pyMBTSA` first
    in a script or notebook.

!!! tip "Compilation time"

    The first solve of a zone compiles its equations, which can take longer than the
    integration itself. The compiled code is reused while the mesh, the zone layout and the
    solver stay the same, and a change of `N` or of the zone compiles again. With
    `numerics.timing_reps`, the compile time is recorded apart from the solve time, as shown
    in [CPU and GPU](../examples/cpu-gpu.md).

## Inspecting the Diffrax integration

The solution `sol` returned by `run_zone` is a Diffrax
[`Solution`](https://docs.kidger.site/diffrax/api/solution/), and the integration runs with
`throw=False`, so a failed solve returns what it reached instead of raising inside compiled
code:

| Need | Tool |
|---|---|
| Why the integration ended | `sol.result`: successful, steady state reached, `max_steps` reached or a failed implicit step |
| Cost of the solve | `sol.stats["num_steps"]`, `num_accepted_steps` and `num_rejected_steps`; many rejected steps point to a stiff front or an oscillation |
| Last state reached | `sol.ts` and `sol.ys`, to find the node and variable that went wrong |
| Stiff or not | Rerun the short case with `numerics.solver: Tsit5`; if the explicit solver needs far more steps, the zone is stiff and needs `Kvaerno5` |
| Error inside compiled Diffrax or Equinox code | `EQX_ON_ERROR=breakpoint` opens a debugger where the error is raised, as described in the [Equinox documentation](https://docs.kidger.site/equinox/api/errors/) |

## Common errors

These errors stop a run; each block opens with the cause and the fix.

??? failure "`CaseError: numerics: unknown keys ['…']`"

    **Cause:** A key with a typo, or in the wrong section.

    **Fix:** Check the name in the [input file reference](../reference/input-file.md).

??? failure "`CaseError: input file: missing ['…']`"

    **Cause:** A required section or key is absent.

    **Fix:** Add it, starting from one of the files in `inputs/`.

??? failure "`RuntimeError: <zone>: the solver stopped (…); last finite state at t = … s`"

    **Cause:** The integrator hit `max_steps`, or the state stopped being finite.

    **Fix:** Look at `t`: near 0, check the initial condition and `dt0`; later, rerun the short case with `jax_debug_nans`; then raise `max_steps` or refine the mesh.

??? failure "`VirialDomainError: <zone>: … nodes of the steady state are outside the Virial domain`"

    **Cause:** The solid temperature or the composition left the range of the tabulated isotherm.

    **Fix:** Widen `numerics.virial_table` (`T_min_C`, `T_max_C`), or check the operating conditions of the zone.

??? failure "`ValueError: … the loading passes q_sat and the modifier is floored at 0`"

    **Cause:** With a Sips fit with modifiers, a loading went above the saturation loading of the fit.

    **Fix:** The case is outside the fit of the isotherm; check the conditions of the zone.

??? failure "`ValueError: kldf_mode='lumped' needs the macropore radius`"

    **Cause:** The lumped LDF model needs `pore_radius_m` in the material.

    **Fix:** Add it to the `particle` block of the material, or use another `kldf_mode`.

??? failure "`NaN` in the results, with no error"

    **Cause:** A NaN appeared at a saved time after the last check.

    **Fix:** Run the short case with `jax_debug_nans`.

??? failure "Oscillations near a sharp front, or a result that changes with `N`"

    **Cause:** The mesh is too coarse for the front.

    **Fix:** Check the mesh as in the [mesh study](../examples/mesh-study.md); refine near the front with `numerics.mesh: nonuniform`, or use `numerics.scheme: vf` with a limiter, as in [Numerical method](../manual/numerical-method.md).

??? failure "`ModuleNotFoundError: No module named 'matplotlib'`"

    **Cause:** The plots are an optional extra.

    **Fix:** `pip install -e ".[plots]"`.

## Common warnings

These warnings do not stop a run, but they flag results that need care.

??? warning "`<zone>: T_s … leaves the range … of the isotherm <fit> (°C)`, or `(kPa)`"

    **Cause:** The state reached temperatures or pressures outside the range of the isotherm fit.

    **Fix:** The isotherm is extrapolated; keep it in mind when reading the results.

??? warning "`<zone>: T_s … leaves the range … of the kinetics (°C)`"

    **Cause:** The same for the LDF kinetic fit.

    **Fix:** The fit is extrapolated; keep it in mind when reading the results.

??? warning "`<zone>: T_f … leaves the range … of fluids.<name> (°C)`"

    **Cause:** The exchanger liquid left the range of its property data.

    **Fix:** Check the liquid temperatures of the case.

??? warning "`… above f_max = … of the fit`"

    **Cause:** A Sips modifier was used beyond the loadings of its fit.

    **Fix:** The fit is extrapolated; keep it in mind when reading the results.

??? warning "`cycle: not converged in … passes`"

    **Cause:** The streams between zones still change by more than `numerics.tear`.

    **Fix:** Raise `numerics.n_cycles`, or see [Cyclic steady state](../manual/cyclic-steady-state.md).

