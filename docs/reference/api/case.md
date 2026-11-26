# Reading a case

An input file is read into a dict, changed if needed, and checked when a `Pipeline` is built from it.

```python
from pyMBTSA import read_case, load_case, CaseError, set_log_level
```

| Name | Description |
|---|---|
| [`read_case(...)`](generated/pyMBTSA.cycle.case.read_case.md) | Reads an input file into a dict, without checking the case |
| [`load_case(...)`](generated/pyMBTSA.cycle.case.load_case.md) | Reads and checks an input file |
| [`CaseError`](generated/pyMBTSA.cycle.case.CaseError.md) | Error of an input file that does not describe a valid case |
| [`set_log_level(...)`](generated/pyMBTSA.utils.logs.set_log_level.md) | Sets the level of the pyMBTSA messages |
