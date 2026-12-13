# Evaluate a synthetic table

Use `dmf-dymeg evaluate` or `evaluate_dmf` to score an existing table. Provide
the real training rows as the reference. All tables must contain the same columns and cover the
same environments. The CLI expects the environment column to be named `E`.
See [the score guide](metrics.md) for ranges, examples and the comparison pool.

## Reserve the P-EF test rows before training

Split the real data before fitting the generator or its preprocessing steps.
The holdout must be disjoint from the generator's training data. Pass it with
`--holdout` or `reference_holdout=` and use the same holdout for all methods.
Keep every environment represented in both splits.

Without a holdout, P-EF tests predictors on 35% of each environment's
reference rows. The real-trained predictor sees only the remaining rows.
If the generator saw the entire reference table, copying training rows can
give the synthetic-trained predictor access to test examples and inflate
P-EF. In that case the score cannot establish performance on unseen data.
The evaluator cannot infer which rows a generator saw during fitting.

## Choose how to handle input cells

| Input | `strict` (default) | `legacy` (opt in) |
| --- | --- | --- |
| Missing or blank category | Stop before scoring | Apply the original string conversion and lookup described below |
| Category absent from training | Stop and identify the column | Map to code 0 in the scalar encoding |
| Missing or unparseable number in a numeric column | Stop and identify the column | Use the training median in the scalar encoding |
| Infinity in a numeric column | Stop before scoring | Still rejected if non-finite after encoding |
| Missing, unknown or omitted environment | Stop | Stop |

Strict mode checks the reference, synthetic and optional holdout tables.
It counts empty strings, whitespace-only strings and pandas nulls as missing.
Categories are checked against the full training column across all environments.
A supplied training schema also constrains allowed labels. Numeric features
can take new finite values, including values outside the training range.

For example, if the training cities are `London` and `Paris`, a synthetic row
with `Rome` fails the check. Legacy scalar coding instead gives `Rome` the
code of `London`, the first label in sorted order. That can affect P-BS and
P-PC. A missing category in legacy mode goes through string conversion first.
It may match a literal label such as `nan` or fall back to code 0. The
mixed-table P-EF calculation uses the original tables with its own predictor
imputation and target filtering. Legacy mode provides compatibility with
previous scores and does not produce a cleaned CSV.

## Command line

```bash
dmf-dymeg evaluate --reference train.csv --synthetic synthetic.csv --holdout holdout.csv
dmf-dymeg evaluate --reference train.csv --synthetic synthetic.csv --categorical code
dmf-dymeg evaluate --reference train.csv --synthetic synthetic.csv --holdout holdout.csv --input-policy legacy
```

The default command exits with code 2 on invalid input, writes diagnostics
to standard error and leaves standard output empty. For example, two rows
with new city labels and one blank age would produce the following message.

```text
Strict input validation failed. Check these cells before scoring.
synthetic['city']: unseen category (count=2)
synthetic['age']: missing or blank (count=1)
```

Check spelling, column types and any missing-value conventions before
retrying. If you impute values yourself, learn any fill values on the
training rows only and record that decision with the results.

In strict mode every CSV must have a UTF-8 header with unique, nonempty
names. Quoted header fields and a leading byte order mark are supported.
The CLI checks the original names before pandas can rename duplicates.
`age` and `age.1` are distinct, valid names. Each row needs the same field
count as the header. When using Python, check duplicates before parsing if
your CSV reader automatically renames them.

The strict CSV reader preserves literal text such as `NA` and `NULL`,
recognizes empty fields as missing and reads floats with round-trip precision.
It infers types from the training CSV and keeps text columns as text in the other
files. A training column mixing numbers and words can be inferred as text.
Check the training types when a column should be numeric.
Legacy mode uses the original pandas CSV defaults, including its built-in
missing-value tokens. For numeric-looking category labels such as `001`, use
`--categorical code`. Repeat the flag or list comma-separated feature names.
The setting applies to all input files in either mode. Names must be distinct
features in the reference. For names containing a comma, use Python's `dtype`.

## Python

The following example assumes a categorical column named `code`. For tables
without that column, omit the `dtype` argument or name your own categorical
columns. Validation errors raise `ValueError`.

```python
import pandas as pd
from dmf_dymeg import evaluate_dmf

def read_table(path):
    return pd.read_csv(
        path, dtype={"code": str}, keep_default_na=False,
        na_values=[""], float_precision="round_trip",
    )

train = read_table("train.csv")
sample = read_table("synthetic.csv")
holdout = read_table("holdout.csv")
components = {}
scores = evaluate_dmf(train, sample, reference_holdout=holdout, diagnostics=components)
print(scores["P-BS"].value, scores["P-BS"].status)
print(components["Recall"], components["Practical Specificity"])
```

Pass `input_policy="legacy"` to `evaluate_dmf` for the earlier behavior on
your DataFrames. The Python function works with values already parsed by
the caller. For another environment column, fit
`TableSchema.fit(train, environment="site")` from `dmf_dymeg` and pass the
result as `schema=...`.

## Undefined scores and paper experiments

`evaluate` and `evaluate_dmf` default to `preserve`. If P-BS is undefined,
the result includes a missing value and the reason. This can happen even
with complete inputs when the reference detector finds no shifts.

`--missing-policy` (Python `missing_policy`) applies after input validation.
The compatibility option `legacy_zero_fill` records an undefined P-BS as
zero with status `imputed`.

The [paper protocols](../experiments/paper/README.md) use `dmf-dymeg run`.
CMS keeps the original input handling. RME and SRT retain their dedicated
data preparation and scoring paths. Use those protocols for paper comparisons.
