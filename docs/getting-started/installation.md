# Installation

## How to install

pyMBTSA is installed from its repository, in editable mode:

```bash
git clone https://github.com/brunabaldasso98/pyMBTSA.git
cd pyMBTSA
pip install -e .
```

For a run on an NVIDIA GPU, the extra `cuda` adds JAX with the CUDA runtime:

```bash
pip install -e ".[cuda]"
```

!!! info "Python requirements"
    Python 3.11 or later. Installed with the package:

    | Package | Version | Used for |
    |---|---|---|
    | JAX | 0.9 or later | Arrays, compilation and automatic differentiation |
    | Diffrax | 0.7 or later | Time integration of the zones |
    | Lineax, Optimistix | 0.0.8, 0.0.10 or later | Linear and nonlinear solvers of the integrators |
    | NumPy, SciPy, pandas | NumPy 1.26 to 2.x, SciPy 1.12, pandas 2.0 or later | Numerics and result tables |
    | PyYAML | 6.0 or later | Input and material files |
    | tqdm | 4.65 or later | Progress bar of the integration |

    A GPU run needs an NVIDIA GPU with CUDA 12.

## Optional extras

Other features are kept out of the base installation and come with extras, which can be
combined in a single command:

| Extra | Adds |
|---|---|
| `cuda` | JAX with the CUDA 12 runtime |
| `plots` | Figures and animations of the results, [`pyMBTSA.plots`](../reference/api/plots.md) |
| `clearml` | Runs followed in ClearML, [`ClearMLTracker`](../reference/api/tracking.md) |
| `docs` | This documentation site, built with `mkdocs serve` |
| `test` | The unit tests, run with `pytest` |

```bash
pip install -e ".[plots,clearml]"
```

## Tested environment

To reproduce the environment in which the library was tested, the file `requirements.txt`
pins the version of every dependency, and the package is then installed on top of it. The
file installs JAX with CUDA 12, so on a machine without a GPU its first line is replaced:

=== "GPU"

    ```bash
    pip install -r requirements.txt
    pip install -e . --no-deps
    ```

=== "CPU"

    ```bash
    sed 's/^jax\[cuda12\]==/jax==/' requirements.txt > requirements-cpu.txt
    pip install -r requirements-cpu.txt
    pip install -e . --no-deps
    ```

## Checking the installation

A short script confirms that the package imports and shows the device JAX will use:

```python
import jax
import pyMBTSA

print(jax.devices())
```

The output is `[CudaDevice(id=0)]` on a GPU and `[CpuDevice(id=0)]` on a CPU.

!!! tip "First run"
    JAX compiles each zone the first time it runs. The first pass of a cycle therefore
    takes longer than the following ones.

## Running the tests

The unit tests need the extra `test` and run with pytest from the root of the repository:

```bash
pip install -e ".[test]"
pytest
```

They compare the correlations, the isotherms and the mesh convergence index with reference
values and check that the input files are read correctly, in less than a minute on a CPU.
