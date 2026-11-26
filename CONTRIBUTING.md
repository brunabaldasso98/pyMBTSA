# Contributing

## Reporting a problem

Open an issue on GitHub with:

- the version of pyMBTSA (`pip show pyMBTSA`) and of JAX, and the device (CPU or GPU);
- the input file, or the smallest change to one of the files in `inputs/` that shows the
  problem;
- the full error message or log.

The page [Debugging and common errors](https://brunabaldasso98.github.io/pyMBTSA/getting-started/troubleshooting/)
covers the most frequent messages.

## Proposing a change

1. Fork the repository and create a branch.
2. Install the package with the test and documentation extras:

   ```bash
   pip install -e ".[test,docs]"
   ```

3. Make the change. New public functions get a Google-style docstring, in English, with
   the units of each argument.
4. Run the tests and build the documentation:

   ```bash
   pytest
   python docs/gen_api.py
   mkdocs build --strict
   ```

5. Open a pull request that says what changes and why. A change to the model equations
   should also say how the results of the cases in `inputs/` change.
