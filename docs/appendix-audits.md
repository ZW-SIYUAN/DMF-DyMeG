# Appendix audits

Run the commands below from the checkout with the base package installed
(`python -m pip install . -c constraints/paper-core.txt`). All audits run
on CPU without fitting a generator. They reuse the case lists and seeds of the
generation experiments, so changing the working directory is safe when
you pass absolute paths.

## Check a gate against known shifts

```bash
dmf-dymeg run experiments/paper/07_gate_audit/cms.yaml --case pos_sc2_er_coefficient_roots_s11 --case noshift_scalefree_s11 --output outputs/gates
```

Open `aggregate-metrics.csv` and select `method=learned_mmd`,
`aggregation=micro`. The positive pool measures localization. Inspect
false positives and FPR in the no-shift pool. The example selects two
cases. Remove both `--case` options to cover the full protocol.

The audit rebuilds the projected graph, effective generation order and
prefix residual-MMD gates using the SCM training table. Only after fitting
does the audit compare the gates with the injected environment–target
labels. The reference environment is excluded. The full matrix contains
144 positive cases and nine controls with four non-reference environments
and eight variables each.

To check a saved DyMeG run as well, use a separate output directory.

```bash
dmf-dymeg run experiments/paper/07_gate_audit/cms.yaml --case pos_sc2_er_coefficient_roots_s11 --source cms=outputs/cms --output outputs/gates-verified
```

The `verification` column in `reconstruction.csv` records what was checked.

| Value | Evidence |
| --- | --- |
| `reconstructed` | Fresh estimate from training rows with the declared recipe |
| `density` | Also matches the saved gate density from an older run with no route hash |
| `order_and_gates` | Also matches the saved SHA-256 of the effective order and gate matrix |

A density match alone cannot verify the individual locations. A mismatch
fails the case and excludes it from the report.

| Output | Interpretation |
| --- | --- |
| `gate-slots.csv` | One decision for each non-reference environment, variable and control. Includes the actual injected count, the requested `shift_count` and the variable's role in the true graph. |
| `case-metrics.csv` | Confusion counts, precision, recall, F1, specificity, FPR, accuracy, balanced accuracy, MCC and densities |
| `aggregate-metrics.csv` | Pooled counts and case means. The 95% intervals resample whole cases 5,000 times. Undefined fractions stay blank. Single-case groups have no interval. |
| `subgroup-metrics.csv` | Breakdowns by shift type, graph family, variable role, requested targets and actual eligible changes |
| `random-replicates.csv`, `random-summary.csv` | Exact-count null draws, their quantiles and one-sided add-one empirical p-values |

The controls include all-open, all-closed and a representative random draw.
For the null distribution, each of 1,000 draws moves the exact learned
number of open gates within **each case**. Subgroups are selected after
randomization. The end-to-end random-routing ablation samples each gate
independently and only matches the count in expectation.

## Rescore a saved candidate with an independent evaluator

This self-contained CMS example uses one deterministic candidate. It needs no
model download or baseline installation. The first command creates the source
unit. Skip it if that unit already exists under the same protocol.

```bash
dmf-dymeg run experiments/paper/01_metric_validation/table1.yaml --case pos_sc2_er_coefficient_roots_s11 --method oracle --output outputs/table1
dmf-dymeg run experiments/paper/08_evaluator_robustness/cms.yaml --case pos_sc2_er_coefficient_roots_s11 --method oracle --source table1=outputs/table1 --output outputs/judge-cms
```

Inspect `case-metrics.csv`. It includes the saved canonical scores, their
validity states and three new raw scores. A single candidate suffices for
this example. Ranks require a complete comparison pool.

| Canonical axis | Alternative column | What is measured |
| --- | --- | --- |
| P-EF | `alt_ec_gu` | Within-environment predictive utility under gradient boosting |
| P-BS | `alt_bps` | Harmonic mean of recall and specificity on common valid shift tests |
| P-PC | `alt_profile` | Spearman agreement of shift evidence across those tests |

### Sources for larger comparisons

Point each `--source NAME=DIR` to a generation output root containing
`protocol.json` and `<case>/<method>/{synthetic.csv,metrics.json}`.
An audit reads the selected files and never writes into the source.

| Source | Generation protocol | Required candidates |
| --- | --- | --- |
| `table1` | [Table 1](../experiments/paper/01_metric_validation/table1.yaml) | Eight diagnostics and six published generators |
| `cms` | [CMS](../experiments/paper/02_generation_benchmark/cms.yaml) | DyMeG |
| `rme` | [RME](../experiments/paper/02_generation_benchmark/rme.yaml) | DyMeG, GReaT, PAFT and GraDe |

```bash
dmf-dymeg run experiments/paper/08_evaluator_robustness/cms.yaml --source table1=outputs/table1 --source cms=outputs/cms --output outputs/judge-cms
dmf-dymeg run experiments/paper/08_evaluator_robustness/rme.yaml --source rme=outputs/rme --data-root data --output outputs/judge-rme
```

For RME, supply the [same splits](data.md) as generation. If generation
used the download cache, use the same `--data-root` and `--download-data`.
To process a single real dataset, add `--case Electricity-timeblock`.
To process one seed, use `--case Electricity-timeblock_seed11`.

Use `--pool` to select a group without requiring the other sources.
For example, `--pool diagnostic_8 --source table1=outputs/table1` selects
the procedural diagnostics. The other CMS pools are `all_14`,
`published_6` and `rq2_4` (the four main methods). The last group uses
the three published language-model candidates from Table 1 and DyMeG
from CMS. The RME pool is `five_datasets_three_seeds`.

### Statistical protocol

- The reference fixes the feature types, class levels and predictor
  contexts. The evaluator excludes the environment and the target from
  the predictor set. It ranks candidates by permutation importance using
  histogram gradient boosting.
- Each target and unordered pair of environments receives up to five
  environment-stratified folds. Continuous residuals are scalar.
  Categorical residuals subtract aligned class probabilities from one-hot
  labels. This applies only to the alternative evaluator. The generation
  pipeline keeps the paper's integer category encoding.
- Each group contributes at most 256 residuals to the Energy test.
  There are 99 label permutations and one Benjamini–Hochberg correction
  at 0.10 over the valid tests of each table. Invalid tests retain their
  reason and are excluded from paired scoring. A missing positive or
  negative reference class gives the corresponding recall or specificity
  a value of one. No valid pairs or a constant profile leave the affected
  score undefined.
- All methods share the same candidate randomization and reference
  65/35 split within an environment. Classification uses the ratio of
  synthetic to real balanced accuracy. Regression uses the inverse RMSE
  ratio. Ratios are clipped to [0, 2].
- CMS uses the generation reference for the alternative tests, including
  the eight diagnostics. The saved canonical diagnostic scores retain their
  original diagnostic reference. Rankings compare **method means of raw
  scores** on positive CMS cases or on RME. No-shift controls have their own
  false-positive summary. Alternative scores never enter the canonical ADTM pool.

| Output | Interpretation |
| --- | --- |
| `pool-coverage.csv`, `method-ranks.csv` | Matched cases, per-method means, valid counts and average ranks for ties |
| `ranking-agreement.csv` | Spearman and Kendall tau-b against canonical practical scores and, on CMS, oracle scores. The 1,000 bootstrap draws resample cases for CMS and whole datasets with their seeds for RME. |
| `validity.csv`, `support.csv` | Invalid and unseen-class tests, empty or full reference signatures, support summaries and no-shift FPR |
| `largest-rank-changes.csv` | Up to ten within-case changes per axis across complete candidate sets |
| `<case>/<method>/` | Reference importance ranks, reference and candidate tests, utility by target and environment, raw scores and artifact checksums |

Correlations need three paired method means with variation on both axes.
Intervals need at least three independent clusters. Blank cells signal
undefined values. RME has no known mechanism labels.

## Preflight and resume

Add `--dry-run` to inspect the case selection and missing source files.
The run verifies recipe, method, seed, data and candidate checksums before
scoring. Keep generation and audit directories separate. Outputs from
different protocol revisions, including older Table 1 diagnostic budgets,
must be kept in separate directories.

Rerun the same command after an interruption. Completed units are reused
only after checking input and output hashes. Case-level fitting or scoring
errors are recorded under `<case>/failures/` and result in a nonzero exit.
Use `inputs.csv` for source fingerprints and `audit.json` for the effective
settings, software versions and coverage of the **entire** protocol.
A successful subset run can have `complete_matrix=false`. Reports combine
completed units in that audit directory. Only cases containing every
method in a given pool enter its ranking.

## Check the stability of the gate

Each command reconstructs one training split at a time. Use `--dry-run`
to inspect coverage or remove `--case` for the full sweep. A case is a
single resumable unit containing a matched set of configurations. These
protocols do not take `--source`. Keep the output directories separate.

```bash
dmf-dymeg run experiments/paper/09_gate_stability/hyperparameters.yaml --case pos_sc2_er_coefficient_roots_s11 --output outputs/gate-grid
dmf-dymeg run experiments/paper/09_gate_stability/seeds.yaml --case pos_sc2_er_coefficient_roots_s11 --output outputs/gate-seeds
dmf-dymeg run experiments/paper/09_gate_stability/categorical.yaml --case BankMarketing-season_seed11 --data-root data --output outputs/gate-categorical
```

The two CMS runs use 153 cases. The first varies one parameter at a
time around the default. Context size affects the order, while the
gate still conditions on the full prefix. A bandwidth factor `b` divides
the RBF gamma by `b²`. The second changes the context seed, the MMD
seed or both for nominal seeds 22, 33, 44 and 55, compared with 11.
Both exclude the reference environment and use injected shifts only
after fitting. Read `aggregate-metrics.csv` for pooled counts, F1,
false-positive rate and case-bootstrap intervals. The positive, no-shift
and combined pools have separate rows. `case-stability.csv` records
flips and Jaccard agreement against the default. Empty unions score one.

The RME run uses BankMarketing, BikeSharing, Electricity and SpeedDating
with three splits each. Supply [local splits](data.md) or add
`--download-data`. It holds the order and MMD row samples fixed, tests
up to 20 distinct nonidentity recodings per categorical target and per
schema, and compares two probability-residual controls. The controls
use integer-coded or one-hot categorical predictors. `dataset-summary.csv`
averages target recodings over permutations before averaging targets
and split seeds. The dataset macro gives each represented dataset equal
weight. These are agreement measures without SCM truth. They do not
change the scalar codes used in the generation protocols.

All three runs write `gate-slots.csv`, `reconstruction.csv` and `audit.json`.
Check `complete_matrix` before interpreting any report as a full sweep.
