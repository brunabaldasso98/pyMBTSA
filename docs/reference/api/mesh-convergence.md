# Mesh convergence

One zone is run on several meshes and each quantity of interest is judged by the grid convergence index (Celik et al., 2008).

```python
from pyMBTSA import mesh_study, gci_celik, is_converged, zone_qois
```

| Name | Description |
|---|---|
| [`mesh_study(...)`](generated/pyMBTSA.numerics.mesh_convergence.mesh_study.md) | Runs one zone alone on several meshes and judges each quantity of interest |
| [`gci_celik(...)`](generated/pyMBTSA.numerics.mesh_convergence.gci_celik.md) | Grid convergence index of the finest mesh (Celik et al., 2008) |
| [`is_converged(...)`](generated/pyMBTSA.numerics.mesh_convergence.is_converged.md) | True when a result of `gci_celik` passes the criteria of `gci_accepted` |
| [`gci_accepted(...)`](generated/pyMBTSA.numerics.mesh_convergence.gci_accepted.md) | Verdict of a result of `gci_celik` |
| [`judge_triplet(...)`](generated/pyMBTSA.numerics.mesh_convergence.judge_triplet.md) | Verdict of one quantity on three meshes |
| [`absolute_tol(...)`](generated/pyMBTSA.numerics.mesh_convergence.absolute_tol.md) | Absolute tolerance of a quantity, by the start of its name |
| [`zone_qois(...)`](generated/pyMBTSA.numerics.mesh_convergence.zone_qois.md) | Quantities of interest of the final profile of a zone |
