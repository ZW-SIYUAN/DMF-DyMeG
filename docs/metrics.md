# Reading DMF scores

A table can preserve the relationship between two columns within every site
but put a change at the wrong site. It can also find the right locations
and reverse which changes are strongest. Read the three questions separately.

**EF** asks whether relationships hold within an environment. **BS** asks
which mechanisms change. **PC** asks how well the ordering of shift strengths
agrees. The prefix **O** requires the known structural causal model (SCM).
The prefix **P** uses observed rows. Higher values indicate stronger evidence
of agreement or higher predictive utility on each axis.

| Score | What it measures | Raw range | What you need |
| --- | --- | --- | --- |
| O-EF | Fraction of the SCM's local independence and dependence tests that the generated rows pass, with equal weight for the two test families | 0 to 1 | Graph and generated rows by environment |
| P-EF | Relative predictive utility averaged over valid environment and target combinations | 0 to 2 | Real and generated rows, optional real holdout |
| O-BS | Harmonic mean of recall and specificity for detected mechanism shifts against injected shifts | 0 to 1 | SCM graph, interventions and generated rows |
| P-BS | Harmonic mean of recall and specificity of the generated shift set against the reference shift set | 0 to 1 | Two observed tables |
| O-PC | Spearman correlation between generated shift evidence and the SCM's mechanism distances | −1 to 1 | SCM mechanisms and both tables |
| P-PC | Spearman correlation between generated and reference shift evidence | −1 to 1 | Two observed tables |

## Read the CPU demo

`dmf-dymeg demo` draws two independent samples from one SCM. Each JSON
metric has a `value`, `status` and `reason`. The demo has access to all
six axes. A real CSV supplied to `evaluate` normally has three usable axes.

- **P-EF near 1** means predictors fitted on synthetic data perform about
  as well as their real-trained counterparts on the same real test rows.
  The score is a ratio and can exceed 1. Use a real holdout disjoint from
  the generator's training data. Without it, copying training rows can
  inflate P-EF because some of those rows become test examples. See the
  [holdout guide](evaluation.md#reserve-the-p-ef-test-rows-before-training)
  and the [RQ5 copying diagnostics](../experiments/paper/README.md).
- **High P-BS and low P-PC** can occur when two tables agree about which
  shifts cross the decision threshold but disagree on the relative strengths
  of shifts. Inspect recall and specificity to distinguish missed shifts from
  extra ones.
- **PC near 1** indicates a similar rank order. A value near 0 signals little
  rank agreement. A negative value indicates opposing tendencies. The same
  ordering can occur at different magnitudes.
- **Oracle and practical scores can disagree.** A shift can be hard to
  detect from finite samples even when the mechanism is known to differ.
  Treat each score as an estimate at the specified sample size and settings.

## What the evaluator computes

### Relationships within environments

O-EF tests whether each variable is independent of non-parent
non-descendants given its parents, and dependent on each parent given the
other parents. It averages the two pass rates within each environment and
then averages over environments. An empty test family has pass rate 1 by
convention. See [structural scoring](../src/dmf_dymeg/dmf/structural.py).

P-EF holds out 35% of the real rows per environment unless the caller
supplies a separate holdout. For each target, the other feature columns
serve as predictors. The mixed-table evaluator uses balanced accuracy
(synthetic-trained divided by real-trained) for classification and RMSE
(real-trained divided by synthetic-trained) for regression. Each ratio is
clipped to [0, 2] before averaging. The controlled SCM path uses regression
on the encoded numerical columns. Small groups or unusable targets can
leave no valid comparisons. See [mixed-table utility](../src/dmf_dymeg/dmf/utility.py).

### Locations and strength of change

A practical **slot** is a target column and an unordered pair of environments.
The evaluator learns predictive contexts from the real training rows and
freezes them for the candidate. Cross-fitted residuals supply evidence for
location, scale and distribution changes. A permutation test produces a
p-value per slot. Benjamini–Hochberg correction selects the shift set.
`−log10(p + ε)` gives the continuous profile used by PC. The public defaults
use 99 permutations and a false discovery rate level of 0.10. Protocols
and the small demo may override them. See the [signature implementation](../src/dmf_dymeg/dmf/signature.py).

O-BS compares each non-reference environment to environment zero using the
known graph and injected shift targets. It pools the decision counts across
environments. O-PC uses continuous mechanism distances for all unordered
environment pairs. See [oracle profiles](../src/dmf_dymeg/dmf/oracle.py).

For either balanced score, recall is the fraction of true changes recovered.
Specificity is the fraction of unchanged entries left unchanged. The
harmonic mean is `2 × recall × specificity / (recall + specificity + ε)`.
For example, finding three of four changes while leaving five of six stable
entries alone gives recall 0.75, specificity about 0.83 and BS about 0.79.

Use `evaluate_dmf(..., diagnostics=components)` with an empty dictionary to
collect `Recall` and `Practical Specificity`, plus `PMSR` (oracle recall) and
`Oracle Specificity` when SCM truth is supplied. Generation protocols write
these values separately in `metrics.json` under `diagnostics` by batch and in
`raw-diagnostics.csv`. They do not enlarge the six-axis score dictionary.

## Missingness and eligibility

| Status | Interpretation |
| --- | --- |
| `ok` | A finite score is available. Zero is a real value. |
| `not_applicable` | The question does not apply, for example an oracle score without SCM truth or a shift score with one environment. |
| `undefined` | The question applies but the estimate cannot be computed, for example a constant profile or an empty reference shift set. |
| `imputed` | The selected policy substituted a value for an undefined P-BS. The reason is retained. |

For an empty reference shift set, practical recall is undefined while
specificity can still be measured. When every reference slot shifts,
specificity is undefined. P-BS needs both components.

The default `preserve` policy follows the [metric definition](../paper/DMF-DyMeG.pdf)
on page 4. Undefined P-BS scores stay missing during normalization and
are excluded from the mean. A measured zero counts toward the mean.
Each diagnostic component retains its own status. See [evaluation options](evaluation.md).

## Comparing methods

**Global Utility** asks whether other columns predict each target after
pooling environments. In the controlled validation experiment it averages
the same clipped regression ratios as P-EF without conditioning on `E`.
The SRT protocol evaluates up to 12 sampled targets on the real test split
with task-specific ratios. Both versions range from 0 to 2, with higher
values indicating better relative utility. Pooling can conceal a change
that matters in only one environment.

**ADTM** rescales each metric within a case and a declared method pool.
For a higher-is-better score `x` it is `(x − minimum) / (maximum − minimum)`.
The best defined method receives 1 and the worst 0. For example, raw scores
of 0.2, 0.5 and 0.8 become 0, 0.5 and 1. Changing the pool can change all
three normalized scores. The Python `adtm` helper also accepts a list of
lower-is-better metrics and reverses their direction before scaling.

- A **missing row** indicates an incomplete comparison. The runner lists
  gaps in `adtm-coverage.csv` and skips incomplete pools. A paper report
  requires the entire method pool for every included case and metric.
- An **undefined value** keeps its row and contributes no number to the
  mean. A span of at most `1e-12` leaves the whole comparison undefined.
  The report records the number of defined cases and the sample standard
  deviation (denominator `n − 1`). One defined case has no sample deviation.
- **Alignment** is a correlation across full-precision method means, after
  case-wise normalization. Subsets keep the original 14-method scaling.
  Concordance counts method pairs ordered the same way by both scores and
  excludes ties on either score. The denominator can therefore differ
  between rows. Constant or insufficient inputs leave a reason and no
  fabricated coefficient.

The [experiment index](../experiments/paper/README.md) defines case masks
and output filenames. The [report code](../src/dmf_dymeg/pipeline/report.py)
and [alignment code](../src/dmf_dymeg/pipeline/alignment.py) implement them.

## Other reported measures

Shape compares marginals with a Kolmogorov–Smirnov or total variation
distance. Trend compares pairwise Spearman relationships. Both report
similarities on [0, 1]. TSTR trains on synthetic rows and tests on real
rows, using balanced accuracy for classification and R² for regression.
R² can be negative. Higher values are better for these measures.

DCR Score compares the median distance to the nearest training row with a
random reference, capped at 1. Authenticity uses a nearest-neighbor spacing
test and requires matching group sizes. Higher values on these two [0, 1]
diagnostics suggest less direct copying. They cannot establish a privacy
guarantee. See [regime-specific metrics](../src/dmf_dymeg/pipeline/metrics.py).
