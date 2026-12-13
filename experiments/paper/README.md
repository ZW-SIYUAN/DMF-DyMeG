# Paper experiment index

All protocols use `dmf-dymeg run <protocol.yaml>`. Run the commands from the
repository root or pass an absolute path to the protocol. Use `--dry-run`
to inspect the matrix and `--case` or `--method` to select smaller runs.

| Paper question | Protocol | Full matrix |
| --- | --- | --- |
| RQ1–2, metric validation | [Table 1](01_metric_validation/table1.yaml) | 153 CMS cases × 14 variants, including eight SCM diagnostics and six published generators |
| RQ3, controlled generation | [Table 2, CMS](02_generation_benchmark/cms_table.yaml), [generators only](02_generation_benchmark/cms.yaml) | 153 cases × Holdout and four generators, with 144 positive cases in Table 2 |
| RQ4, real multi-environment generation | [Table 2, RME](02_generation_benchmark/rme_table.yaml), [generators only](02_generation_benchmark/rme.yaml) | 15 dataset-seed cases × Holdout and four generators |
| RQ5, copying audit | [CMS](05_privacy/cms.yaml), [RME](05_privacy/rme.yaml), [SRT](05_privacy/srt.yaml) | DCR Score and Authenticity with Train (the training rows) and Holdout controls |
| RQ6, stationary generation | [Six-row SRT comparison](05_privacy/srt.yaml), [generators only](02_generation_benchmark/srt.yaml) | 21 dataset-seed cases × four generators, plus Train and Holdout for the figure |
| RQ7, contexts and routes | [Ablation](03_ablation/configurations.yaml) | (144 positive CMS cases + 15 RME splits) × five configurations |
| RQ8, controlled runtime | [Comparison](04_runtime/comparison.yaml) | 84 fits, each sampled at batches 16 and 32 |
| Runtime appendix, prompt locality | [Locality](04_runtime/locality.yaml) | 42 fits, each sampled at batches 16 and 32 |
| Appendix, direct adaptation | [CMS subset](06_direct_adaptation/cms.yaml) | 30 cases × eight methods |
| Appendix, learned-gate localization | [CMS](07_gate_audit/cms.yaml) | 153 reconstructed plans, 32 non-reference decisions each |
| Appendix, independent practical evaluator | [CMS](08_evaluator_robustness/cms.yaml), [RME](08_evaluator_robustness/rme.yaml) | 153 × 15 CMS candidates and 15 × 4 RME candidates, rescored on CPU |
| Appendix, gate sensitivity | [Hyperparameters](09_gate_stability/hyperparameters.yaml), [seeds](09_gate_stability/seeds.yaml) | 153 CMS cases × 11 or 13 configurations, including the default |
| Appendix, residual coding | [Categorical targets](09_gate_stability/categorical.yaml) | Four RME datasets × three seeds, with scalar and probability controls |

See the [appendix audit guide](../../docs/appendix-audits.md).
The gate audit can run from the SCM specification alone. The evaluator
reads previous generation outputs. Use `--pool` to select a comparison
or `--method` to score one candidate at a time. Each audit records coverage
in `audit.json` and writes separate raw reports.

The five ablation configurations use the same DyMeG generator and fit
budget. Empty contexts drops the projected inputs, All shared closes every
route, All shifted opens every non-reference route, and Random routing
samples non-reference routes at the learned density in expectation.
The ablation summary averages across metrics within CMS and RME, then
weights the two regimes equally.

The runtime comparison fits each model once per workload and seed, warms
up the decoder, and resets the sampling seed before each timed batch.
It synchronizes CUDA around the measured phases. Data loading and score
computation happen outside those phases. `timings.csv` records setup,
fit and decode time, observed maximum batch size and token counts. The pipeline
keeps the requested batch cap and records any infeasible batch as a failure.
`paired-timings.csv` summarizes matched workload-seed ratios, with case
bootstrap intervals when multiple workloads are available. Runtime values
and Torch memory readings describe the caller's installation and hardware.
`generated_tokens` counts generated positions whose ID differs from the
padding ID. With GPT-2 using EOS for padding, this also excludes EOS.

Each successful generation unit saves its generated CSV and
`metrics.json`. The output directory also contains `raw-metrics.csv`
and, for quality comparisons, within-case `adtm.csv` and its summary.
`adtm-coverage.csv` records which methods have contributed to each pool.
The `*` marker means that no metric rows for that regime are available yet.
`raw-diagnostics.csv` contains the practical support components and, for
CMS, oracle components. See the [score guide](../../docs/metrics.md).
ADTM is computed for complete comparison pools. A single-method run
returns its raw scores and can be resumed with the remaining methods.

See the [baseline setup guide](../../docs/baselines/README.md) and the
[real-data guide](../../docs/data.md) before launching a full matrix.

## Build the paper tables and RQ1–RQ2 correlations

### Table 1 · Metric validation (RQ1–RQ2)

The eight SCM diagnostics use the original structural forest settings.
The six published generators retain their separate evaluation budget.
Shift-specific metrics use only positive-shift cases.

```bash
dmf-dymeg run experiments/paper/01_metric_validation/table1.yaml --runtimes runtimes.local.yaml --output outputs/table1
dmf-dymeg report outputs/table1 --table rq1
```

### Table 2 · Generation comparison (RQ3–RQ4)

Both protocols compare Holdout, GReaT, PAFT, GraDe and DyMeG and preserve
undefined P-BS scores. The four-generator protocols remain available for
generation and the evaluator audit.

```bash
dmf-dymeg run experiments/paper/02_generation_benchmark/cms_table.yaml --runtimes runtimes.local.yaml --output outputs/cms-table
dmf-dymeg report outputs/cms-table --table rq3
dmf-dymeg run experiments/paper/02_generation_benchmark/rme_table.yaml --runtimes runtimes.local.yaml --data-root data --output outputs/rme-table
dmf-dymeg report outputs/rme-table --table rq4
```

Already have the four generators for the same inputs? Produce only the
matching reference rows in a fresh directory. The RME equivalent uses
`rme_table.yaml`, the same `--data-root` and `--table rq4`.

```bash
dmf-dymeg run experiments/paper/02_generation_benchmark/cms_table.yaml --method holdout --output outputs/cms-holdout
dmf-dymeg report outputs/cms --table rq3 --holdout outputs/cms-holdout
```

The command accepts a run directory or its `raw-metrics.csv`. The CSV
alone cannot verify the original training split. Use the same inputs and
settings for separately generated controls. Results go to `reports/`
or `--output DIR`. The display CSV uses mean ± sample standard deviation.
The statistics CSV retains full precision and the count of defined case
scores for each cell. Use `--allow-partial` for a smaller complete set
of cases. Partial reports have a `-partial` suffix. A missing method,
duplicate score or missing metric prevents normalization.

### What the RQ1 command writes

| File under `reports/` | Interpretation |
| --- | --- |
| `rq1.csv` and `rq1-statistics.csv` | Display matrix and full-precision ADTM means, sample deviations and counts |
| `rq1-alignment.csv` | O-EF vs P-EF, O-BS vs P-BS, O-PC vs P-PC, PMSR vs Recall, and oracle vs practical specificity |
| `rq1-aggregation.csv` | Spearman and Pearson correlations across all 14 variants using raw means and ADTM means |
| `rq2-alignment.csv` | Global Utility against each of O-EF, O-BS and O-PC |

The two alignment files include Spearman, Pearson, Kendall tau-b, agreement
counts and the fraction of strictly ordered method pairs that agree.
The RQ1 file uses all 14 variants, the eight procedural regimes, and the
six baselines. First normalize over all 14 within each case. Only then
select a subset of methods. The input to correlation is the vector of
method means, never the rounded display cells.

The report reads `raw-diagnostics.csv` next to `raw-metrics.csv` if present.
For a differently named file, pass `--diagnostics PATH`. Both files must
describe the same cases and methods. Without component data, the report
returns `support_components: false` and computes the nine main alignment
rows and three main aggregation rows. With components, it computes 15 and
five respectively. RQ2 always has three rows. A missing or constant input
can leave a coefficient undefined. The `reason` column explains why.

### Case selection

* RQ1 uses the 14 Table 1 variants, including the eight diagnostics.
  Shape, Trend, Global Utility and both EF axes use all 153 cases.
  The four BS and PC axes exclude the nine no-shift controls. Both
  specificities use 153 cases. PMSR and Recall use the 144 positive cases.
* RQ3 uses 144 positive CMS cases. RQ4 uses all 15 RME dataset-seed
  combinations. Both normalize over Holdout, GReaT, PAFT, GraDe and DyMeG
  within each case and metric. The CMS reference builder uses an independent
  draw at the SCM seed plus 1,000,031 and the standalone 40/30/60 forest
  budgets. RME uses the original test split in recorded order.
* The full table uses the case-wise minimum and maximum before averaging.
  Zero spans stay undefined. A four-generator summary and a summary
  including a training control use different denominators.

## Visualize local runs for RQ5–RQ8

Install `python -m pip install ".[plots]"`. From the repository root, point
the script at the output directory of a completed run. Replace the paths
below with your own. Each invocation writes a PDF and a 300 dpi PNG under
`plots/` in that directory, or under `--output DIR`.

```bash
python scripts/plot_run.py privacy outputs/privacy-cms
python scripts/plot_run.py privacy outputs/privacy-rme
python scripts/plot_run.py privacy outputs/privacy-srt
python scripts/plot_run.py stationary outputs/privacy-srt
python scripts/plot_run.py ablation outputs/ablation
python scripts/plot_run.py runtime outputs/runtime
python scripts/plot_run.py runtime outputs/runtime --regime cms
```

| View | Local source | Interpretation |
| --- | --- | --- |
| `privacy` | `05_privacy` runs, `adtm-summary.csv` | DCR Score and Authenticity with Train (the training rows) and Holdout controls |
| `stationary` | SRT `adtm-summary.csv` | Shape, Trend, Global Utility and TSTR. Use `05_privacy/srt.yaml` for the six-row comparison. `02_generation_benchmark/srt.yaml` has four rows and a different normalization pool. |
| `ablation` | `03_ablation`, `regime-adtm.csv` and `equal-regime-adtm.csv` | CMS, RME and the equally weighted mean |
| `runtime` | `04_runtime/comparison.yaml`, `paired-timings.csv` | Method time divided by reference time. Values above one mean the method took longer. The intervals resample workloads. |

Inspect `adtm-coverage.csv` and the displayed sample counts before drawing
conclusions. The script visualizes the rows available locally and does not
certify a complete paper matrix. The published layouts are available as
[static figures](../../paper/figures).

## Scope of numerical replay

Given identical input rows, order, parameters, numerical libraries and
random streams, the CPU checks cover the six raw scores on procedural SCM
fixtures and the order and gate locations. The paper constraints fix the
core package versions. Cross-platform floating-point and forest differences
remain possible. The tests use absolute tolerances for numeric scores.
Neither GPU generation nor individual historical scores have a bitwise guarantee.

### Copying and stationary controls

For RQ5 use the six-method pool on 144 positive CMS cases, 15 RME splits
and 21 SRT splits. Run `--method train` or `--method holdout` to check a
single control. The full ADTM comparison needs all six methods. Train
returns every training row in order, including repetitions, independently
of the generation quota. CMS and RME inherit the Holdout settings of their
main tables. Use the same six SRT rows for RQ6.

For SRT, the paper used a Holdout as large as Train. With `--download-data`
and no local splits, the loader draws from unused rows of the original
training partition with seed `50000 + split seed`, before filling missing
values. With local splits, supply `holdout.csv` next to `train.csv`,
`valid.csv` and `test.csv` when selecting this control. Match the training
columns and row count, omit `E` and verify disjoint source row IDs against
all three splits. CSV values alone cannot establish that disjointness.
The ordinary three splits suffice for the generators and Train.

DCR regenerates a seeded random reference from the training rows per
environment (once for pooled SRT). CMS draws a single uniform matrix.
Real tables use the column types inferred after CSV readback, including
integer-coded class labels.

### CMS Holdout

The reference builder numbers the 144 **positive** cases from one, skipping
the nine controls that follow positive case 72 in the YAML. Its structural
seed is `11 + 100003 * positive_index + 1009 * 2 + 41`. The signature job
uses the original sorted positive identifiers and chunks of nine cases,
with Holdout first in each two-row pair. Its candidate offset is
`20000 + 2 * (sorted_position % 9)`, using a zero-based position. The
reference offset is 10000. A filtered command keeps those same indices.

For positive CMS Holdout, the structural metrics O-EF, O-BS and P-EF use
the original in-memory numbers. The signature path for P-BS, P-PC and O-PC
uses a CSV round trip through the historical pandas default parser for
both tables. This distinction matters because even a last-bit change can
alter a forest split. Generate new Holdout rows in a fresh directory if
you have outputs from an earlier implementation.

### CSV precision and generator schedules

Use `float_precision="round_trip"` with pandas when loading saved numbers
without an intervening change in precision. Strict `evaluate`, user adapter
output, the main worker exchange, prepared real splits and report inputs
use this parser. Archived scoring conventions remain explicit exceptions.
Table 1 procedural diagnostics score in memory. RME scoring, the upstream
diffusion readback and selected appendix audit inputs retain their original
pandas parsing. A generic CSV call cannot reconstruct missing evaluator
settings, random streams or the original data split.

The CMS main comparison assigns the candidate signature offset as
`20000 + sorted_case_position * len(signature_order) + method_position`,
using zero-based positions in the declared protocol before command-line
selection. The historical scoring jobs counted rows inside separate chunks.
This can change P-BS, P-PC and O-PC even on an identical saved table.
O-EF, O-BS and P-EF do not use that signature offset. The Table 1
diagnostics and standalone reference controls have separate seed schedules.
There is no archived per-method offset map in this release.

DyMeG and the guided CMS language baselines keep generator order once
quotas are met. The historical pilot also sampled within each environment
without replacement at equal quotas. Its control, guided baseline and
DyMeG branches used method-seed offsets 17, 23 and 29 respectively.
Reordering changes cross-fitting folds and forest subsamples, potentially
affecting all six axes. The diffusion adapters have their own quota step.
Preserve the row order of already saved tables when rescoring.

For the oracle balanced support score (O-BS), the main text's generated
shift call is the controlled-SCM decision defined in the appendix. Its
score is the harmonic mean of pairwise mechanism-shift recall and
specificity against injected shifts. P-BS compares the practical BH-FDR
signatures of the reference and candidate.
