"""
Time integration of the semi-discrete system dy/dt = f(t, y) with diffrax, up to
t_final or until the steady state is reached.
"""
from functools import lru_cache

import diffrax
import jax.numpy as jnp
import lineax as lx
import optimistix as optx


@lru_cache(maxsize=None)
def steady_state_condition(rtol, atol):
    """Event that stops the integration when |dy/dt| ≤ atol + rtol·|y|."""
    return diffrax.steady_state_event(rtol=rtol, atol=atol)


def integrate(vector_field, y0, args, t_final, solver="Kvaerno5", rtol=1e-6, atol=1e-6,
              step_atol=None, stop_at_steady_state=True, ss_rtol=1e-6, ss_atol=1e-8,
              dt0=1e-7, max_steps=5_000_000, n_save=2, progress=False):
    """
    Integrate from t = 0 to t_final with an adaptive step (PID controller).

    Args:
        vector_field (callable): f(t, y, args).
        y0 (jnp.ndarray): Initial state.
        args: Passed to `vector_field` (the zone parameters).
        t_final (float): Final time [s].
        solver (str): A diffrax solver name; "Kvaerno*" are implicit and use a Newton
            root finder with (rtol, atol).
        rtol (float): Relative tolerance of the step controller and the Newton solver.
        atol (float): Absolute tolerance of the Newton solver.
        step_atol (float | jnp.ndarray): Absolute tolerance of the step controller
            (scalar or per state); defaults to `atol`.
        stop_at_steady_state (bool): Stop when |dy/dt| ≤ ss_atol + ss_rtol·|y|; only the
            final state is saved.
        ss_rtol (float): Relative tolerance of the steady-state event.
        ss_atol (float): Absolute tolerance of the steady-state event.
        dt0 (float): Initial step [s].
        max_steps (int): Maximum number of steps.
        n_save (int): Number of equally spaced saved times when not stopping at steady
            state (≤ 2 saves only the final state).
        progress (bool): Show a diffrax progress meter.

    Returns:
        diffrax.Solution: The solution (`throw=False`: check `result` for failures).
    """
    if step_atol is None:
        step_atol = atol
    if solver.startswith("Kvaerno"):
        rf = optx.Newton(rtol=rtol, atol=atol, linear_solver=lx.AutoLinearSolver(well_posed=None))
        slv = getattr(diffrax, solver)(root_finder=rf)
    else:
        slv = getattr(diffrax, solver)()
    term = diffrax.ODETerm(vector_field)
    event = (diffrax.Event(cond_fn=steady_state_condition(ss_rtol, ss_atol))
             if stop_at_steady_state else None)
    saveat = diffrax.SaveAt(t1=True) if (stop_at_steady_state or n_save <= 2) else \
        diffrax.SaveAt(ts=jnp.linspace(0.0, t_final, n_save))
    return diffrax.diffeqsolve(
        term, slv, t0=jnp.asarray(0.0), t1=jnp.asarray(float(t_final)),
        dt0=jnp.asarray(float(dt0)), y0=y0, args=args,
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=step_atol, dtmin=1e-10),
        saveat=saveat, event=event, max_steps=max_steps, throw=False,
        progress_meter=diffrax.TextProgressMeter() if progress else diffrax.NoProgressMeter())
