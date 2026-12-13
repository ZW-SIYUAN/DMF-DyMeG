# DMF-DyMeG

**Dynamic Mechanism Fidelity for Nonstationary Tabular Data: Evaluation and Mechanism-Guided Generation**

Zhili Wang, Chen Zhao and Yi He · AAAI 2027

[Paper (PDF)](paper/DMF-DyMeG.pdf) · [Overview figure](paper/figures/fig_dymeg_overview.pdf) · [Experiments](experiments/paper/README.md) · [Metrics](docs/metrics.md) · [Citation](#citation)

Suppose a sensor is recalibrated at one site. A synthetic table can preserve
the overall distribution while putting that change at the wrong site. **DMF**
checks relationships within each environment, where mechanisms shift, and
how the strength of those shifts compares across columns. **DyMeG** learns
which predictors to include for each column and when to switch from a shared
language-model adapter to one for shifted mechanisms.

[![DyMeG learns contexts and routing gates from training rows, then selects a shared or shifted adapter for each generated field.](paper/figures/fig_dymeg_overview.png)](paper/figures/fig_dymeg_overview.pdf)

| I want to… | Start here |
| --- | --- |
| Try the evaluator on CPU | [Run the demo](#start-on-cpu) |
| Evaluate a generator I already have | [CSV and Python inputs](docs/evaluation.md) and [score interpretation](docs/metrics.md) |
| Train, save and reload DyMeG | [Generation examples](#train-and-restore-dymeg) |
| Add a dataset or a separate baseline | [Runnable tutorial](docs/protocols.md) and [data layout](docs/data.md) |
| Run the paper experiments | [RQ1–RQ8 and the appendices](experiments/paper/README.md), [baseline setup](docs/baselines/README.md) and [audit guide](docs/appendix-audits.md) |

## Start on CPU

Use Python 3.11, 3.12 or 3.13 in a fresh environment. The core install
needs no model weights or GPU. If you already have the repository, start
with the install command from its root.

```bash
git clone https://github.com/ZW-SIYUAN/DMF-DyMeG.git
cd DMF-DyMeG
python -m pip install . -c constraints/paper-core.txt
dmf-dymeg demo
```

The demo draws two 400-row tables from the same controlled structural
causal model (SCM). Its JSON contains six raw scores. Read each `status`
before using `value`. Start with P-EF for predictive utility within
environments, P-BS for the locations of shifts and P-PC for their ranking.
The three O- scores use the known SCM. Sampling variation can keep even
two independent draws from matching perfectly.

### Try a complete local comparison

This example creates sensor readings with a known change in one environment.
It runs a resampling control and a separate Python program through the same
pipeline. There are no downloads. Run setup once in a fresh checkout.

```bash
python examples/custom/setup_example.py
dmf-dymeg run examples/custom/external.yaml --data-root outputs/custom --runtimes outputs/custom/runtimes.local.yaml --output outputs/sensors
```

Open `outputs/sensors/raw-metrics.csv` for the three practical scores per
method and `raw-diagnostics.csv` for recall and specificity. Repeating the
second command should report `"reused": 2`. [The tutorial](docs/protocols.md)
explains partial runs, seed precedence and how to replace the sample worker.

## Evaluate your own tables

Include an environment column `E`. Give the tables the same column names
and set of environment labels. For P-EF, set aside a real holdout **before**
training the generator. It must share no rows with the generator's training
data. Without `--holdout`, the evaluator tests on part of the reference table.
Copying training rows can then inflate P-EF.

```bash
dmf-dymeg evaluate --reference train.csv --synthetic synthetic.csv --holdout holdout.csv
```

- **Strict validation is the default.** Empty cells, unseen categories,
  invalid numbers and duplicate CSV headers stop scoring. Use
  `--categorical code` to keep labels like `001` distinct from `1`.
- **Compatibility is explicit.** Use `--input-policy legacy` for historical
  scalar coding. Unseen categories can become code 0 and missing numbers
  can become the training median. This choice can change scores.
- **Undefined P-BS scores** stay missing under the default `preserve`
  policy. Only defined scores contribute to the mean.
  See [evaluation options](docs/evaluation.md).

Ordinary CSVs have no SCM truth. Expect the three oracle scores to be
`not_applicable`. Raw P-EF can exceed one. See [how to read DMF and
case-wise ADTM](docs/metrics.md) before comparing methods.

## Train and restore DyMeG

Install the language-model extra. This first example constructs a tiny
random GPT-2 locally, fits both routes for one step each, saves a checkpoint
and verifies that reloading it reproduces a seeded sample on CPU.

```bash
python -m pip install ".[llm]" -c constraints/paper-core.txt -c constraints/dymeg.txt
python examples/tiny_model.py
```

The [tiny example](examples/tiny_model.py) tests the workflow. Its generated
values have no benchmark interpretation. It creates `outputs/tiny-model`
and refuses to overwrite it.

For a full model on a suitable CUDA device, use your own training CSV.
The default model can fetch the [pinned GPT-2-medium weights](https://huggingface.co/openai-community/gpt2-medium/commit/6dcaa7a952f72f9298047fd5137cd6e4f05f41da).
Pass `offline=True` when the model is available locally.

```python
import pandas as pd
from dmf_dymeg import DyMeG

train = pd.read_csv("train.csv", float_precision="round_trip")
model = DyMeG().fit(train, seed=11)
model.save("artifacts/local-model")
restored = DyMeG.load("artifacts/local-model")
result = restored.sample(rows_per_env=100, seed=12)
print(result.stats["parse_failure_rate"])
result.table.to_csv("synthetic.csv", index=False)
```

`DyMeGConfig.paper("cms")`, `DyMeGConfig.paper("srt")` and
`DyMeGConfig.paper("rme", dataset="SpeedDating-waveblock")` provide model
settings. The `run` command also manages splits, seeds and the sampling
random stream. Checkpoints contain bounds and fallback values derived
from training rows. Apply the same access controls as for the source data.

## Run the paper experiments

The runner supports controlled multi-environment SCMs (CMS), real
multi-environment data (RME) and stationary real tables (SRT). Preview
the matrix, then try a CPU gate audit on one controlled case.

```bash
dmf-dymeg run experiments/paper/02_generation_benchmark/cms.yaml --dry-run
dmf-dymeg run experiments/paper/07_gate_audit/cms.yaml --case pos_sc2_er_coefficient_roots_s11 --output outputs/gates
```

A preview lists missing runtimes and data. Add `--require-ready` to make
an unready preview exit with code 1. Install external methods separately
and register them in a local copy of [the runtime file](examples/runtimes.example.yaml).
Use `--case` and `--method` for small runs. Omitting both selects the full
protocol. The language-model and diffusion protocols target CUDA. Paired
runtime measurements require CUDA.

After a complete [Table 1 run](experiments/paper/01_metric_validation/table1.yaml),
one command builds the ADTM table, RQ1 agreement, the aggregation comparison
and RQ2 utility correlations.

```bash
dmf-dymeg report outputs/table1 --table rq1
```

For Table 2, use the five-method protocols for
[CMS](experiments/paper/02_generation_benchmark/cms_table.yaml) and
[RME](experiments/paper/02_generation_benchmark/rme_table.yaml).
The [experiment index](experiments/paper/README.md) lists the prerequisite
runs, report files, local plotting commands and numerical replay limits.
Use a new output directory if the code, numerical environment, inputs or
recipe change. Older outputs without implementation metadata remain readable
but cannot be resumed safely.

## Repository guide

| Location | Contents |
| --- | --- |
| [src/dmf_dymeg](src/dmf_dymeg) | DMF, DyMeG, baseline adapters, data preparation, audits and the shared pipeline |
| [experiments/paper](experiments/paper) | Protocols organized by paper question |
| [constraints](constraints) | Numerical, model, baseline and development dependency pins |
| [examples](examples) and [docs](docs) | Local examples and detailed guides |
| [tests](tests) and [scripts](scripts) | Regression checks, release validation and local plots |
| [paper](paper/README.md) | [Conference paper](paper/DMF-DyMeG.pdf) and [static figures](paper/figures) |

The implementation follows the executed experiments, including the
generation order, parser and scalar categorical codes. Category order can
affect scores. Training data, generated tables, per-case results and model
weights are excluded. See [contributing](CONTRIBUTING.md) for local checks.

## Citation

If you use DMF or DyMeG, please cite the [AAAI 2027 paper](paper/DMF-DyMeG.pdf).
To identify the software used in an experiment, also record the
[repository](https://github.com/ZW-SIYUAN/DMF-DyMeG) and version (`v1.0.0`).

```bibtex
@inproceedings{wang2027dmf,
  title     = {Dynamic Mechanism Fidelity for Nonstationary Tabular Data: Evaluation and Mechanism-Guided Generation},
  author    = {Wang, Zhili and Zhao, Chen and He, Yi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

[CITATION.cff](CITATION.cff) provides machine-readable citation metadata.
The [MIT License](LICENSE) covers the first-party code. The paper, figures,
external methods and datasets retain their respective terms.
