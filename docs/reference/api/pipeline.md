# Pipeline

A `Pipeline` reads and checks one input file, then runs the complete cycle or one zone.

```python
from pyMBTSA import Pipeline, CycleResult
```

| Name | Description |
|---|---|
| [`Pipeline`](generated/pyMBTSA.cycle.pipeline.Pipeline.md) | One case: an input file, checked as a whole before anything runs |
| [`Pipeline.run(...)`](generated/pyMBTSA.cycle.pipeline.Pipeline.run.md) | Runs the coupled cycle until the streams between zones stop changing |
| [`Pipeline.run_zone(...)`](generated/pyMBTSA.cycle.pipeline.Pipeline.run_zone.md) | Runs one zone until its profiles are steady |
| [`CycleResult`](generated/pyMBTSA.cycle.pipeline.CycleResult.md) | Result of `Pipeline.run` |
