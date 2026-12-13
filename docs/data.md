# Real-data inputs

This guide covers `dmf-dymeg run`. For an existing synthetic CSV, see
[evaluation inputs and compatibility](evaluation.md).

The RME protocols use five predeclared environment definitions. SRT uses
seven stationary tables. The dataset IDs, task types, and environment
definitions are listed in the [dataset registry](../src/dmf_dymeg/data/datasets.yaml).
CMS cases are generated procedurally by the pipeline.

## Prepare data from the upstream sources

Pass `--download-data` to fetch OpenML or California Housing through
scikit-learn when prepared splits are absent. The upstream downloads are
cached under `<data-root>/cache`. Use `--data-root` to keep source data outside
your checkout. The runner applies the paper's split seeds and row caps.

- **RME.** The environment labels come from time blocks, seasons, wave
  blocks, or wilderness areas. The columns used to define environment
  membership are removed from the modeled payload. The pipeline caps and
  balances the train, validation, and test splits within each environment.
  Electricity is split chronologically within each block. The other four
  tables are split by seeded sampling within environment.
- **SRT.** The runner uses an 80/10/10 split with stratification for
  classification targets and random splitting for regression targets.
  Missing-value fills for the applicable tables are fitted on the training
  split. SRT exports contain the original payload columns.

## Supply local splits

For each selected dataset and seed, provide three CSV files under
`<data-root>/splits/<rme|srt>/<dataset>/<seed>/`. For example, the RME
BankMarketing data for seed 11 is read from
`<data-root>/splits/rme/BankMarketing-season/11/train.csv`, with `valid.csv`
and `test.csv` in the same directory.

Keep the payload columns in the same order in all three files. Use `target`
for the modeled target and `class` for Electricity. In RME, include integer
`E` labels starting at 0, with the same labels and equal counts within each
split. SRT input has only the payload columns. Prepare missing values before
supplying files. Protocols can declare `dtypes` for categorical columns whose
values look numeric. The runner fits its scalar codebook on the supplied
training table.

Automatic preprocessing reads the full source table, including Covertype.
Previously prepared splits save that preprocessing on repeated runs.
Check the dataset provider's terms when obtaining data and store the
resulting tables and model outputs under your own data-access rules.
