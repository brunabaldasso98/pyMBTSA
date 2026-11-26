# Cyclic steady state

A run reaches steady state at two levels. Each zone is integrated until its profiles stop
changing, and the cycle is repeated until the streams between zones stop changing from one
pass to the next. Whether the cycle got there, and in how many passes, is part of the
result:

```python
from pyMBTSA import Pipeline

r = Pipeline("inputs/mondino2022_activated_carbon.yaml").run()
r.converged, r.passes
```

The fields `converged`, `passes` and `history` belong to the
[`CycleResult`](../reference/api/pipeline.md).

## Steady state of a zone

Each zone is integrated in time, with the solver and step control described in
[Numerical method](numerical-method.md#time-integration), until its profiles stop changing,
which is detected by the [`steady_state_event`](https://docs.kidger.site/diffrax/api/events/)
of Diffrax. The keys of `numerics` that control the stop are:

| Key of `numerics` | Type | Meaning |
|---|---|---|
| `steady_rtol` | float | Relative tolerance on the time derivative of the state; below it the zone stops |
| `steady_atol` | float | Absolute tolerance on the time derivative of the state; given together with `steady_rtol` |
| `t_final_over_t_res` | float | Longest integrated time, in solid residence times |
| `n_save` | int | Number of saved times, needed without `steady_rtol` and `steady_atol`; the zone then runs to the longest time |

## Passes of the cycle

One pass runs every zone once, in the order of the solid. The [tear streams](zones-and-coupling.md#coupled-cycle)
start from their guesses and are replaced, after each pass, by the values just computed.
The cycle has converged when no tear stream changed more than its tolerance in one pass.
The key `n_cycles` is required, and without `tear` all `n_cycles` passes run and
`converged` is `False`.

| Key of `numerics` | Type | Meaning |
|---|---|---|
| `n_cycles` | int | Largest number of passes |
| `tear` | dict | Tolerance of each kind of tear stream |

Each kind of tear stream has its own tolerance in `numerics.tear`:

| Key of `numerics.tear` | Unit | Applies to |
|---|---|---|
| `solid_T_K` | K | Temperature of the solid returning to the first zone |
| `solid_q_mol_kg` | mol/kg | Loadings of the solid returning to the first zone |
| `water_K` | K | Inlet temperature of a two-zone fluid circuit |
| `gas_mol_s` | mol/s | Flow of a gas tear |
| `gas_y` | – | Mole fractions of a gas tear and of a purge with `from` |
| `gas_T_K` | K | Temperature of a gas tear |

A complete `numerics` block with both levels reads:

```yaml
numerics:
  steady_rtol: 1.0e-9
  steady_atol: 1.0e-11
  t_final_over_t_res: 300.0
  n_cycles: 40
  tear: {water_K: 0.1, solid_T_K: 0.1, solid_q_mol_kg: 1.0e-4,
         gas_mol_s: 0.1, gas_y: 1.0e-4, gas_T_K: 0.1}
```

## Following the passes

After each pass, the log reports the tear streams and the largest change of a tear stream
over its tolerance, and the cycle stops when that ratio is at most 1:

```text
pass 2 (90 s): solid 18.89 °C, q 1.0026/0.2965; ... | largest change/tol: recycle 571
```

The same information is kept, pass by pass, in `r.history`:

| Field of `r.history[k]` | Meaning |
|---|---|
| `tears` | The tear streams after pass `k` |
| `changes` | Change of each tear over its tolerance |
| `metrics` | The metrics of pass `k` |
| `time_s` | Wall time of the pass |

!!! note
    The metrics of the cycle describe the unit only once the cycle has converged. Check
    `r.converged` before using them.
