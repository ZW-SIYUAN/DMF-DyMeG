# Contributing

Start with a small, reproducible change. For an evaluation or generation
change, describe which paper protocol it affects, the inputs it needs and
the smallest example that demonstrates the behavior.

## Set up an isolated environment

Use Python 3.11–3.13 in a fresh virtual environment. From the repository root
run the following commands. An editable installation lets the tests import
the changes you make in `src/`.

```bash
python -m pip install -e ".[dev,plots]" -c constraints/paper-core.txt -c constraints/checks.txt
ruff check src tests scripts examples
python -m mypy
python -m pytest -q
python scripts/validate_release.py
python -m build --wheel
```

For the full CPU suite install the language-model dependencies too.

```bash
python -m pip install -e ".[llm]" -c constraints/paper-core.txt -c constraints/dymeg.txt
python -m pytest -q
```

Without Torch and the language-model dependencies, the optional adapter and
checkpoint tests can be skipped. CI runs with them on Windows and Ubuntu.
The tiny model is constructed locally. No benchmark data, external
checkouts, credentials or GPU are required by the tests.

The type check covers the public exports, table schema, DMF, model and plan,
reporting and run identity code. Keep the tool versions in
[checks.txt](constraints/checks.txt) together when upgrading CI. Run the full
matrix before changing the numerical pins. To inspect the built wheel, pass
its exact path to `python scripts/validate_release.py --wheel`.

## What to include

- For fixes, add a failing example first. Use generated test fixtures small
  enough to run on CPU. Check the numerical result and its status.
- Explain changes to seeds, input precision, clipping, prompts, sampling
  order, missingness or normalization pools. Preserve existing protocols
  when adding an alternative. Give the new protocol a distinct name.
- Keep upstream packages in independent environments. Test the adapter
  contract locally using small substitutes. Document any upstream revision
  or installation changes.
- Update the appropriate guide and include commands for reviewers.

Keep datasets, generated samples, experiment scores, checkpoints, worker
logs, credentials and local paths out of contributions. When reporting a
failure, include a minimal input you may share, the command, dependency
versions, expected behavior and a redacted error message.
