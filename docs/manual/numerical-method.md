# Numerical method

Each zone is solved by the method of lines: the balances are discretized along the height,
and the resulting ordinary differential equations are integrated in time by
[Diffrax](https://docs.kidger.site/diffrax/) (Kidger, 2021) and compiled by
[JAX](https://github.com/jax-ml/jax) (Bradbury et al., 2018). The settings are in the
`numerics` block, and those of the mesh, scheme and time integration can also be given for
a single zone in `numerics.<zone>`:

```yaml
numerics:
  N: {adsorption: 200, preheating: 200, desorption: 200, precooling: 200, cooling: 200}
  scheme: vf
  limiter: vanleer
  mesh: uniform
  solver: Kvaerno5
  rtol: 1.0e-6
  atol: 1.0e-6
  atol_per_block: true
  dt0: 1.0e-7
  max_steps: 5000000
```

## Spatial discretization

| Key | Options | Meaning |
|---|---|---|
| `N` | int per zone | Number of nodes |
| `scheme` | `vf`, `df` | Finite volumes or first-order upwind finite differences |
| `limiter` | `vanleer`, `minmod`, `superbee`, `upwind1`, `central` | Face reconstruction with `vf`; `vanleer` follows van Leer (1974), and `central`, not TVD, can oscillate near fronts |

| Term of the balances | Discretization with `vf` |
|---|---|
| Convection of gas, solid and fluid | Upwind reconstruction with the chosen limiter |
| Axial dispersion and conduction | Central difference |
| Cells | One per node, with faces halfway between nodes and half cells at the ends |

## Mesh

| Key | Options | Meaning |
|---|---|---|
| `mesh` | `uniform`, `nonuniform` | Nodes evenly spaced, or concentrated near the ends where the fronts are sharpest |
| `beta` | float | Stretching factor, with `nonuniform` |
| `mesh_side` | `z0`, `zL`, `bi` | Refined end, with `nonuniform`. Without it, `z0` in the adsorption and in the cooling without gas, and `bi` in the other zones |

Each tab gives the position $z$ of node $i$, with $\xi = i/(N-1)$, and draws 25 nodes with
$\beta = 2.5$:

=== "Uniform"

    ```yaml
    mesh: uniform
    ```

    $$
    z = L\,\xi
    $$

    ![Node positions of the uniform mesh](../assets/mesh/uniform.svg)

=== "Refined at the bottom"

    ```yaml
    mesh: nonuniform
    mesh_side: z0
    beta: 2.5
    ```

    $$
    z = L\left(1 - \frac{\tanh(\beta(1-\xi))}{\tanh\beta}\right)
    $$

    ![Node positions of the mesh refined at the bottom](../assets/mesh/z0.svg)

=== "Refined at the top"

    ```yaml
    mesh: nonuniform
    mesh_side: zL
    beta: 2.5
    ```

    $$
    z = L\,\frac{\tanh(\beta\xi)}{\tanh\beta}
    $$

    ![Node positions of the mesh refined at the top](../assets/mesh/zL.svg)

=== "Refined at both ends"

    ```yaml
    mesh: nonuniform
    mesh_side: bi
    beta: 2.5
    ```

    $$
    z = \frac{L}{2}\left(1 + \frac{\tanh(\beta(2\xi-1))}{\tanh\beta}\right)
    $$

    ![Node positions of the mesh refined at both ends](../assets/mesh/bi.svg)

## Time integration

Each zone is integrated with an adaptive time step until its
[steady state](cyclic-steady-state.md):

| Key | Type | Meaning |
|---|---|---|
| `solver` | str | Diffrax solver, `Kvaerno5` or `Tsit5` |
| `rtol` | float | Relative tolerance of the local error of each step |
| `atol` | float | Absolute tolerance of the local error of each step |
| `atol_per_block` | bool | `atol*C_T` for the gas concentrations, `atol` for loadings and temperatures |
| `dt0` | float | First time step, in s |
| `max_steps` | int | Largest number of steps of one zone |
| Step-size controller | Fixed | [`PIDController`](https://docs.kidger.site/diffrax/api/stepsize_controller/) of Diffrax with its default coefficients, using `rtol` and `atol`, and a smallest step of 1e-10 s |

| Solver | Type | Use | Reference |
|---|---|---|---|
| `Kvaerno5` | Implicit Runge–Kutta, ESDIRK, 5th order | Stiff zones | Kværnø (2004) |
| `Tsit5` | Explicit Runge–Kutta, 5th order | Non-stiff zones | Tsitouras (2011) |

## Further reading

| Topic | Page |
|---|---|
| Integration call (`diffeqsolve`) | [Diffrax: diffeqsolve](https://docs.kidger.site/diffrax/api/diffeqsolve/) |
| `Tsit5`, `Kvaerno5` and other solvers | [Diffrax: ODE solvers](https://docs.kidger.site/diffrax/api/solvers/ode_solvers/) |
| Choosing between explicit and implicit solvers | [Diffrax: how to choose a solver](https://docs.kidger.site/diffrax/usage/how-to-choose-a-solver/) |
| PID step-size controller, `rtol`, `atol`, `dt0` | [Diffrax: step size controllers](https://docs.kidger.site/diffrax/api/stepsize_controller/) |
| Compilation of the right-hand side | [JAX: just-in-time compilation](https://docs.jax.dev/en/latest/jit-compilation.html) |

## References

- Bradbury, J. et al. (2018). JAX: composable transformations of Python+NumPy programs. <https://github.com/jax-ml/jax>
- Kidger, P. (2021). On Neural Differential Equations. PhD thesis, University of Oxford. <https://arxiv.org/abs/2202.02435>
- Kværnø, A. (2004). Singly diagonally implicit Runge–Kutta methods with an explicit first stage. BIT Numerical Mathematics 44, 489–502. <https://doi.org/10.1023/B:BITN.0000046811.70614.38>
- Tsitouras, Ch. (2011). Runge–Kutta pairs of order 5(4) satisfying only the first column simplifying assumption. Computers & Mathematics with Applications 62, 770–775. <https://doi.org/10.1016/j.camwa.2011.06.002>
- van Leer, B. (1974). Towards the ultimate conservative difference scheme. II. Monotonicity and conservation combined in a second-order scheme. Journal of Computational Physics 14, 361–370. <https://doi.org/10.1016/0021-9991(74)90019-9>
