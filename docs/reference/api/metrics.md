# Metrics

Definitions of purity and recovery, shared by the simulation and the comparison with measurements.

```python
from pyMBTSA.analysis import metrics
```

| Name | Description |
|---|---|
| [`co2_mole_fraction(...)`](generated/pyMBTSA.analysis.metrics.co2_mole_fraction.md) | CO₂ mole fraction of a dry CO₂/N₂ stream [-] |
| [`co2_purity(...)`](generated/pyMBTSA.analysis.metrics.co2_purity.md) | CO₂ purity of the product [-] |
| [`co2_purity_from_composition(...)`](generated/pyMBTSA.analysis.metrics.co2_purity_from_composition.md) | CO₂ purity from the outlet compositions [-] |
| [`recovery_linear(...)`](generated/pyMBTSA.analysis.metrics.recovery_linear.md) | CO₂ capture of the adsorption, linearized for a dilute gas [-] |
| [`recovery_exact(...)`](generated/pyMBTSA.analysis.metrics.recovery_exact.md) | CO₂ capture of the adsorption, with N₂ as the inert basis [-] |
| [`lean_to_feed_flow_ratio(...)`](generated/pyMBTSA.analysis.metrics.lean_to_feed_flow_ratio.md) | Molar flow of the lean gas over that of the feed, from the compositions only [-] |
| [`recovery_from_compositions(...)`](generated/pyMBTSA.analysis.metrics.recovery_from_compositions.md) | CO₂ recovery on the product side, from the outlet compositions only [-] |
| [`recovery_product_side(...)`](generated/pyMBTSA.analysis.metrics.recovery_product_side.md) | CO₂ recovery on the product side, from the molar flows [-] |
