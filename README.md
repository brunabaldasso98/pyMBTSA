# pyMBTSA

pyMBTSA models CO₂ capture by adsorption in a moving bed with thermal regeneration (MBTSA,
moving-bed temperature swing adsorption). The library is written in
[JAX](https://github.com/jax-ml/jax) and [Diffrax](https://github.com/patrick-kidger/diffrax).

Documentation: <https://brunabaldasso98.github.io/pyMBTSA/>

The zones of the unit are adsorption, preheating, desorption, precooling and cooling, each one
present or not in a case. Each zone is integrated in time until its profiles along the
height are steady, and the zones are chained through the moving solid. The integrated time
is a numerical relaxation, not the operating time of the unit.

Author: Bruna Baldasso. Supervision: Prof. Cíntia Soares. Co-supervision: Prof. Natan
Padoin, Prof. Thiago Fernandes de Aquino and George Bleyer. Logo: Ricardo Vogl. MIT License.

The author thanks LabMAC, SATC and Eneva for their support.

The documentation site, including its layout, formatting, figures and the revision of its
text, was prepared with the help of AI tools (Claude, by Anthropic).

## Installation

pyMBTSA requires Python 3.11 or later.

```bash
git clone https://github.com/brunabaldasso98/pyMBTSA.git
cd pyMBTSA
pip install -e .              # CPU
pip install -e ".[cuda]"      # GPU, CUDA 12
```

The file `requirements.txt` pins the versions of the tested environment, with Python 3.11
and CUDA 12 on an NVIDIA GPU. Without a GPU, replace its first line, `jax[cuda12]==0.9.0.1`,
with `jax==0.9.0.1`.

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

| Extra | Adds |
|---|---|
| `cuda` | JAX with the CUDA 12 runtime |
| `plots` | Figures and animations of the results |
| `clearml` | Runs followed in ClearML |
| `docs` | The documentation site |
| `test` | The unit tests |

## Running a cycle

A case is one input file, `inputs/<case>.yaml`, with the zones and their connections, the
operation, the model, the numerics, the material, the equipment and the exchanger fluids.
The class `Pipeline` checks the whole file before any zone runs.

```python
from pyMBTSA import Pipeline

p = Pipeline("inputs/mondino2022_activated_carbon.yaml")
r = p.run()

print(r.converged, r.passes)
print(r.metrics["cycle"]["CO2_purity_pct"])
print(r.metrics["desorption"]["T_fluid_out_C"])
```

The method `run` runs the zones in the order of the solid, each one with the streams of its
neighbors, and repeats the pass up to `numerics.n_cycles` times. With `numerics.tear`, the
cycle stops when no tear stream changes more than its tolerance in one pass.

| Field of the result | Content |
|---|---|
| `converged` | `True` when the cycle reached its cyclic steady state |
| `passes` | Number of passes run |
| `zones` | Solution and profiles of each zone in the last pass |
| `history` | Tear streams, changes and metrics of each pass |
| `metrics` | `metrics["cycle"]` for the cycle and `metrics[<zone>]` for each zone |
| `targets` | Model and target of each value of the `targets` block |
| `run_dir` | Results folder |

Each run writes a results folder in `numerics.output_dir`, or in `results/`, with the log,
the input as it ran, the CSV files of each zone at each pass, the summary of each pass and
the figures.

## Running one zone

The cycle and a single zone run the same code. The inlets not given in the call are taken
from the input file.

```python
build, sol = p.run_zone("adsorption")
build, sol = p.run_zone("adsorption",
                        solid_in={"T_K": 293.15, "q_CO2": 0.06, "q_N2": 0.40})
```

## Following a run

The method `run` accepts a tracker, called at the start, after each zone and each pass, and
at the end. The `ClearMLTracker` sends the input file, the metrics of each pass, the
figures and the results folder to ClearML.

```python
from pyMBTSA.tracking import ClearMLTracker

p.run(tracker=ClearMLTracker("MBTSA", "mondino2022_activated_carbon"))
```

## Mesh study

The function `mesh_study` runs one zone on three or more meshes and computes the grid
convergence index of each quantity of interest (Celik et al., 2008). The zone and the
meshes are given in `numerics.mesh_study`.

```python
from pyMBTSA import Pipeline, read_case, mesh_study

d = read_case("inputs/mondino2022_activated_carbon.yaml")
d["numerics"]["mesh_study"] = {"zone": "adsorption", "N": [50, 100, 200, 400]}
values, gcis = mesh_study(Pipeline(d))
```

The meshes of one study belong to one family. Only `N` changes, with the mesh type and
`beta` fixed.

## Layout

```
pyMBTSA/
├── cycle/              input reading and checks, Pipeline, results folder, export
├── models/             balances of each zone, boundary and initial conditions
├── equipment/          geometry and exchangers, assembled into the model parameters
├── correlations/       isotherms, heat transfer, mass transfer, pressure drop
├── properties/         gas, exchanger fluids and sorbents
├── transfer/           LDF, gas–solid, wall and exchanger coefficients
├── numerics/           mesh, finite differences, finite volumes, time integration
├── analysis/           metrics and balances
├── dimensionless/      dimensionless numbers
├── plots/              figures and animations of the results
├── tracking/           Tracker and ClearMLTracker
├── convergence_study/  numerical verification of a case
├── utils/              constants, logging, geometry and flow rates
├── materials/          sorbent files
├── inputs/             input files of the cases
├── tests/              unit tests (pytest)
└── docs/               documentation site
```

The repository holds the library and the example input files. Studies and figures that use
the library live outside it.

## Citing

If you use pyMBTSA, please cite it as described in
[Citing](https://brunabaldasso98.github.io/pyMBTSA/reference/citing/) or in
[`CITATION.cff`](CITATION.cff):

```bibtex
@software{baldasso2026pymbtsa,
  author  = {Baldasso, Bruna and Soares, C{\'i}ntia and Padoin, Natan and de Aquino, Thiago Fernandes and Bleyer, George},
  title   = {{pyMBTSA}: model of {CO2} capture by moving bed temperature
             swing adsorption},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/brunabaldasso98/pyMBTSA}
}
```
