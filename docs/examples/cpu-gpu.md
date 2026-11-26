# CPU and GPU

The same input file and the same code run on CPU or GPU. JAX chooses the device before
`pyMBTSA` is imported, and `pyMBTSA` sets double precision on import, so both devices run
in 64 bits. The table compares the two devices:

| | CPU | GPU |
|---|---|---|
| Installation | `pip install -e .` | `pip install -e ".[cuda]"`, NVIDIA with CUDA 12 |
| Default device | When no GPU is visible | The first visible GPU |
| Forcing the device | `JAX_PLATFORMS=cpu` | `JAX_PLATFORMS=cuda` |
| Settings | `XLA_FLAGS` sets the threads | `CUDA_VISIBLE_DEVICES` sets the GPU |
| Memory | Memory of the machine | 75 % of the GPU reserved by JAX at start |
| First pass | Compiles each zone | Compiles each zone |

<div class="grid cards" markdown>

-   :material-play-circle-outline:{ .lg .middle } **[Choose the device](#running)**

    ---

    Environment variables for CPU or for one GPU.

-   :material-timer-outline:{ .lg .middle } **[Time a zone](#timing)**

    ---

    Solve time apart from the compile time.

-   :material-grid:{ .lg .middle } **[In the convergence study](#study)**

    ---

    How the study spreads its runs over cores or GPUs.

</div>

## 1 · Choose the device { #running }

The device is chosen by environment variables when the script starts:

=== "CPU"

    On a machine with a GPU, the CPU is forced with `JAX_PLATFORMS`:

    ```bash
    JAX_PLATFORMS=cpu python run.py
    ```

    For a timed run, the process uses one thread, pinned to one core:

    ```bash
    JAX_PLATFORMS=cpu \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
    taskset -c 3 python run.py
    ```

=== "GPU"

    On a machine with several GPUs, the run is pointed to one of them:

    ```bash
    CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false python run.py
    ```

    | Variable | Meaning |
    |---|---|
    | `CUDA_VISIBLE_DEVICES` | Index of the GPU the run sees |
    | `XLA_PYTHON_CLIENT_PREALLOCATE=false` | JAX takes memory as it needs, so other runs fit on the same GPU |

!!! tip "Checking the device"

    `jax.devices()` lists the device in use: `[CudaDevice(id=0)]` on GPU and
    `[CpuDevice(id=0)]` on CPU.

## 2 · Time a zone { #timing }

The key `numerics.timing_reps` times each zone apart from its compilation. After the first
solve, which also compiles, each zone is solved once more for each repetition, and the
record is kept in `b.timing`:

=== "Setting"

    ```yaml
    numerics:
      timing_reps: 3
    ```

    ```python
    from pyMBTSA import Pipeline, read_case

    d = read_case("inputs/mondino2022_activated_carbon.yaml")
    d["numerics"]["timing_reps"] = 3
    b, sol = Pipeline(d).run_zone("adsorption")
    b.timing["device"], b.timing["solve_median_s"], b.timing["compile_s"]
    ```

    Without `timing_reps`, `b.timing` is `None`.

=== "Record"

    | Key of `b.timing` | Content |
    |---|---|
    | `device` | `cpu` or `gpu` |
    | `device_kind` | Name of the device |
    | `first_solve_s` | First solve, with compilation, in s |
    | `solve_median_s` | Median of the repetitions, in s |
    | `compile_s` | `first_solve_s - solve_median_s` |
    | `steps` | Steps of the integrator |
    | `ms_per_step` | Median time per step, in ms |
    | `cpu_threads` | Cores the process could use |
    | `xla_flags` | Value of `XLA_FLAGS` |

## 3 · In the convergence study { #study }

The [convergence study](../manual/verification.md) chooses the device of its runs with
three keys of the protocol, and sets the environment variables above for each run:

| Key of the protocol | Options | Runs |
|---|---|---|
| `measurement.device` | `cpu`, the default | One thread per run, each run pinned to the idlest core |
| | `gpu` | One GPU per run |
| `measurement.gpu` | `auto`, the default | The freest GPU at the start of each run |
| | `<index>` | The GPU with that index |
| `measurement.timing_reps` | Integer, `1` by default | Repetitions after the first solve |
