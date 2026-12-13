# Install the paper baselines

Create a Python environment for each baseline and install a compatible
PyTorch build in it. Python 3.12 is the recommended starting point. The
standalone pipeline uses the interpreter named in the runtime file to load
the corresponding first-party adapter with that environment's dependencies.

Clone each upstream checkout and check out the indicated revision. Leave
the tracked files clean so preflight can verify the source. The checkout
paths go in a local copy of the [runtime example](../../examples/runtimes.example.yaml).

Use a fresh environment for each runtime. For a worker named `great`, run
`python -m pip install . -c constraints/paper-core.txt -r constraints/great.txt`
from the project root with that environment's Python. Substitute `paft`, `grade`,
`tabsyn`, `tabddpm`, `tabdiff`, `tabddpm_env` or `radialgan` for the other workers.
The Table 1 TabDDPM and TabSyn workers can share the `tabsyn` runtime. GReaT-SEP
and GReaT-Pooled use `great`. Use `constraints/dymeg.txt` for the primary model.

The core file pins the numerical stack. The worker files pin direct dependencies
for the selected imports. These are installation recipes, not exhaustive
transitive locks. The historical CUDA build of PyTorch was a development
snapshot. The recipes use stable PyTorch 2.10.0 for portability. Install the
matching accelerator build first if needed. Keep the TabSyn stack separate
from TabDiff because their `zero` and `wandb` dependencies require incompatible
versions of `click`. Run `python -m pip check` in each environment. Pipeline
preflight checks executable paths, required source files and revisions.
An actual training run also needs the upstream packages and model cache.

| Runtime | Upstream checkout | Revision |
| --- | --- | --- |
| `great` | [GReaT](https://github.com/tabularis-ai/be_great) | `468329e6ef34a5908ad639cf4df1ff654a27799e` |
| `paft` | [PAFT](https://github.com/ShengzheXu/Permutation-aided-Fine-tuning) | `a7fdd037a97b143022f168f1efda27181b005833` |
| `grade` | [GraDe and its HyFD implementation](https://github.com/oooranz/GraDe) | `688bf4e1d0962cd5fb1184ad67c111619b6812dd` |
| `tabsyn` | [TabSyn and its TabDDPM integration](https://github.com/amazon-science/tabsyn) | `cb5ac0f74ec36ee88e7a974a393dfbef50d42da7` |
| `tabdiff` | [TabDiff](https://github.com/MinkaiXu/TabDiff) | `5ecdb3356261aea72716cc9a779f31d7ad083bf4` |
| `tabddpm_env` | [Native TabDDPM](https://github.com/yandex-research/tab-ddpm) | `b476257dd460b778ba09eb97f7a51d6490fa17f8` |
| `radialgan` | [Synthcity](https://github.com/vanderschaarlab/synthcity) | `23f322fe381326ed01c41b13d469a06e38cce545` |

For example, create the GReaT environment and checkout from the DMF/DyMeG
project root. Substitute the appropriate interpreter name for your operating
system when filling in the runtime file.

```bash
python -m venv .venv/great
git clone https://github.com/tabularis-ai/be_great ../be_great
git -C ../be_great checkout --detach 468329e6ef34a5908ad639cf4df1ff654a27799e
.venv/great/bin/python -m pip install . -c constraints/paper-core.txt -r constraints/great.txt
```

- **GReaT, PAFT and GraDe.** Use the same language-model dependencies as in
  the example. Put the GraDe checkout in PAFT's `fd_checkout` as well. PAFT
  uses its own trainer and functional-dependency order. GraDe retains its
  trainable graph module. The paper uses numeric, field-by-field guided
  decoding for all three. A failed HyFD search in the formal protocols
  uses empty dependencies and is reported in the unit's metadata.
- **TabSyn, TabDDPM and TabDiff.** Use the corresponding worker files above.
  For TabSyn and the Table 1 TabDDPM row, use the
  same TabSyn checkout. The pipeline converts the training set into the
  upstream format in a temporary directory, applies the paper budgets, and
  runs the upstream trainer and sampler. The executed TabSyn sampler used
  50 diffusion steps. TabDiff disables experiment tracking.
- **TabDDPM-E.** Install `.` and PyTorch into its environment and register the
  standalone TabDDPM checkout. The environment ID is supplied to its class
  conditioning input. Verify per-environment counts in the generated CSV.
- **RadialGAN.** Install `.`, PyTorch, and
  `pydantic>=2`, `optuna`, `loguru`, `cloudpickle`, `opacus`, and `tqdm`.
  The adapter imports the pinned Synthcity core, including its original
  encoder, MLP, and domain sampler. The rest of the Synthcity plugin registry
  is unnecessary for this entry point. See the
  [upstream license](https://github.com/vanderschaarlab/synthcity/blob/23f322fe381326ed01c41b13d469a06e38cce545/LICENSE).

## Numeric clipping

Main GReaT, PAFT and GraDe decode each field within the training range
expanded by 25% of the span on each side (minimum span `1e-6`).
The four additional methods in `06_direct_adaptation/cms.yaml` use
`clip_mode: train_minmax`. GReaT-Pooled uses all training rows and
GReaT-SEP uses the current environment's training rows. Each clips before
appending a field to the next prompt. The final merged table, TabDDPM-E
and RadialGAN use the global training minima and maxima. Environment
labels are never clipped.

## Cache and preflight

The language-model protocols use GPT-2-medium at a fixed revision. Populate
the Hugging Face cache before running the baseline or timed protocols.

```bash
hf download openai-community/gpt2-medium --revision 6dcaa7a952f72f9298047fd5137cd6e4f05f41da
```

Run an individual case and method before starting a complete matrix.

```bash
dmf-dymeg run experiments/paper/02_generation_benchmark/cms.yaml \
  --case pos_sc2_er_coefficient_roots_s11 --method great \
  --runtimes runtimes.local.yaml --dry-run
```

The separate [native GReaT example](../../examples/native_comparison.yaml)
exercises the upstream full-row sampler. For an independently developed
adapter, register `command` in the runtime file and select adapter
`external` in a custom protocol. The command receives a version 1 request
JSON path with the training CSV path, expected output path, conditioning
mode, seed and per-environment quota. Its output must use the original
columns and environment labels. The paper protocols select the bundled
worker adapters through `python` entries.

## Upstream files and compatibility

The pinned PAFT revision includes a root
[Apache License 2.0 file](https://github.com/ShengzheXu/Permutation-aided-Fine-tuning/blob/a7fdd037a97b143022f168f1efda27181b005833/LICENSE).
The pinned GraDe checkout has no root `LICENSE` file. Its
[TANE subdirectory](https://github.com/oooranz/GraDe/blob/688bf4e1d0962cd5fb1184ad67c111619b6812dd/fd_extraction/tane/LICENSE)
contains a GPL v3 file. That file alone does not establish the terms for
all of GraDe or the separate HyFD implementation. Check the relevant upstream
terms before redistributing third-party code. This project supplies the
adapters and expects separately installed checkouts.

The appendix TabDDPM-E sampler retains the original EMA weights and inverse
quantile transform. Values can accumulate near the training bounds. When
investigating a saturated column, inspect its distribution and environment
counts before interpreting the score. Changing the sampler would define a
separate comparison.
