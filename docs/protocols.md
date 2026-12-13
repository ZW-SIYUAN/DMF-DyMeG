# Run a custom experiment

These two examples run on CPU from the repository root after `python -m pip install .`.
They do not download data or models. The first creates three disjoint sets of
observations. The second calls a separate program through the same pipeline.
One sensor reading moves by five units in environment 1. Ambient conditions
and pressure have the same generating distribution in both environments.
This gives the shift detector both changed and stable features to examine.

## 1. Add a dataset

```bash
python examples/custom/setup_example.py
dmf-dymeg run examples/custom/dataset.yaml --data-root outputs/custom --dry-run
dmf-dymeg run examples/custom/dataset.yaml --data-root outputs/custom --output outputs/sensor
```

[Setup](../examples/custom/setup_example.py) writes the following files once
and refuses to overwrite existing inputs. To use your own data, supply the three
files yourself and change the [dataset protocol](../examples/custom/dataset.yaml).
Keep each split separate before fitting imputers or deriving features.

```text
outputs/custom/
  splits/rme/Sensor/11/
    train.csv
    valid.csv
    test.csv
  runtimes.local.yaml
```

`rme` denotes real multi-environment evaluation. Specify `task: regression` or
`task: classification`, the name of the target column, and `n_envs`. Each CSV
has a header and the same columns in the same order. Include `E` with balanced
counts for integer labels `0` through `n_envs - 1` in each split. Counts may
differ across splits. Environment zero is the reference. Use `dtypes: {code: str}`
to keep string labels such as `001`. Training determines the scalar codes and
numeric fills. The target stays in the feature table. For stationary data set
`dataset: srt`, use `splits/srt/NAME/SEED` and omit `E` from the files.
The pipeline adds a single internal environment for generation.

The example uses `Sensor_seed11` as the expanded ID. Inspect
`outputs/sensor/Sensor_seed11/resample/metrics.json` and
`outputs/sensor/raw-metrics.csv`. Use `--case Sensor` for every seed of this
dataset or `--case Sensor_seed11` for one. A `--dry-run` checks paths and required
runtimes. Confirm `ready` in its JSON output. A successful preview can have
`ready=false` and still exit with code 0. For automation use
`--dry-run --require-ready` to return 1 when something is missing. Invalid
arguments or a missing runtime file produce an error with code 2.
Actual execution validates the data.
Only built-in datasets support `--download-data`. The bundled `datasets.yaml`
is a catalogue. Adding an entry there does not implement a downloader.

## 2. Call an independent baseline

```bash
dmf-dymeg run examples/custom/external.yaml --data-root outputs/custom --runtimes outputs/custom/runtimes.local.yaml --dry-run
dmf-dymeg run examples/custom/external.yaml --data-root outputs/custom --runtimes outputs/custom/runtimes.local.yaml --output outputs/sensor-comparison
```

[The comparison](../examples/custom/external.yaml) inherits the dataset and
adds [a working adapter](../examples/custom/sample.py). The adapter resamples
within each environment and adds seeded noise to one feature. This is an
interface example. It offers no privacy guarantee. Repeating the last command
should report two reused units. Change the output directory when changing the
inputs, runtime, recipe or adapter implementation.

To see a partial run, start in an empty output directory with `--method noisy`.
`raw-metrics.csv` contains one row per practical axis. `adtm-coverage.csv`
names the missing method for each comparison. `adtm.csv` stays empty until
the full pool is present. Repeat the command without `--method` to complete
the comparison. A complete pool can still have blank ADTM scores if every
defined score is identical. Inspect raw scores and their statuses first.

In this small example the noisy adapter can score higher on P-EF and P-PC
while scoring lower on P-BS. With only 64 training rows per environment,
predictive utility and the ranking of four shift strengths can fluctuate.
Check `raw-diagnostics.csv` alongside `raw-metrics.csv`. Both methods can
detect the change in `reading` (recall 1), yet the noisy method can also
flag two of the three stable features (specificity 1/3), bringing P-BS
down to 0.5. Read all three axes together before judging the methods.

The setup script writes the current interpreter and worker paths. To replace the
worker, install the baseline in its own environment and change this mapping in
the local runtime file. Use an argument list and an absolute path for the script.
The process runs inside a disposable directory. Each path occupies one element,
including paths containing spaces.

```yaml
sensor:
  command: ["/opt/sensor/bin/python", "/opt/sensor/sample.py"]
```

The pipeline appends one argument, the absolute request JSON path. Read
`version` (1), `training` (CSV path), `synthetic` (output CSV path), `method`,
`mode`, `environment` (`E`), `rows_per_env`, `seed`, and `options` (the method's
`config`). The adapter receives only the training table. The mode is one of
`pooled`, `E_as_column`, `per_env_separate` and `native_conditional`.
Write a complete CSV using the original feature names, environment labels
and requested quota per environment. Numeric features must be finite. Exit
nonzero on failure. Inspect the case's `failures` directory and rerun after
repair. The bundled [paper adapters](baselines/README.md) use a `python`
entry and upstream checkout instead of a custom `command`.

## Protocol reference

The public [evaluation input policy](evaluation.md) belongs to `evaluate`
and `evaluate_dmf`. The `run` pipeline keeps each protocol's preprocessing.
For new protocols, set `evaluation.missing_policy` to `preserve`.
This setting applies only to undefined P-BS scores.

| Field | Effect |
| --- | --- |
| `name`, `format: paper` | Name a run and select the unified pipeline. Identifiers start with a letter or digit and may use letters, digits, underscores and hyphens. |
| `extends` | A path or ordered list of paths relative to this YAML file. Later mappings override recursively. Lists replace earlier lists. Cycles are rejected. |
| `dataset`, `case_defaults`, `cases` | Set the regime and a shallow set of case defaults. Explicit case keys win. Every case needs a unique `case_id`. Real cases use `dataset_name` and the fields above. |
| `execution_seeds`, `case_subset`, `include_cases` | Repeat cases per seed, restrict by expanded IDs, or concatenate expanded cases from other protocols. For a custom real dataset use execution seeds without an additional fixed case `seed`. |
| `controlled_scm` | As the `dataset` value, selects generated data. Supply graph and mechanism families, `n_vars`, `n_envs`, `shift_type`, `shift_count`, `shift_target_kind`, `seed`, `samples_per_env` and `generation_samples_per_env`. See [CMS](../experiments/paper/02_generation_benchmark/cms.yaml). |
| `methods`, `method_pool` | Declare method recipes and an ordered comparison group. `--method` selects one member for execution. Complete pools are needed for ADTM. |
| `adapter`, `runtime`, `conditioning`, `config`, `timeout` | Select the implementation, runtime key, data policy, worker parameters and optional time limit in seconds. Local adapters include `dymeg`, `train`, `train_resample`, `holdout` and `scm_regime`. |
| `with_replacement` | Applies only to `train_resample`. The default `true` samples the quota per environment with replacement using the method seed plus the environment ID. With `false` sampling uses replacement only where the quota exceeds the available rows. The paper's `train` adapter always copies the full training table in order. |
| `positive_cases_only` | When true at protocol level, omit CMS cases with zero shifts before expanding the method pool. The copying and ablation figures use the 144 shifted cases. |
| `paper_reference` | On `holdout`, use the paper's independent CMS draw, ordered RME test split or independent equal-size SRT split. See [control inputs and seeds](../experiments/paper/README.md#copying-and-stationary-controls). |
| `extends_method`, `profile`, `regime_profiles`, `method_overrides` | A method can inherit another base method. The runner then merges the regime profile and case overrides, applying the profile name before the exact method name. |
| `seed_policy` | Reserved formulas `official_cms` and `appendix` implement the paper schedules. Omit this key for a custom method. See [seed selection](#seed-selection). |
| `evaluation` | Configure `seed`, `alpha`, `runtime` (structural forests), `practical` (signature detector), `missing_policy`, `signature_order`, `shape_trend`, `privacy` and `pooled_utility`. A case can override these. `enabled: false` disables scoring. |
| `timing`, `audit` | Specialized paired CUDA measurements and CPU audits have separate schemas. Start from the [experiment index](../experiments/paper/README.md) and [audit guide](appendix-audits.md). |

## Seed selection

The expanded plan records data and method seeds separately. Selection with
`--case` or `--method` leaves their positions in the full schedule intact.

1. The **data seed** is the case's `seed`, then `execution_seed`, then 11.
   Repeating a fixed split with different execution seeds keeps its rows fixed.
2. A method with `seed_policy: official_cms` uses
   `11 + 1000003 * formal_case_index + 1009 * seed_method_index`.
   The method index defaults to 1. The appendix policy derives the seed from
   a frozen SHA-256 input containing the case and the original method label.
3. For other methods, an explicit method `seed` is final. Otherwise choose the
   first available value from `execution_seed`, case `seed`, protocol `seed` and 11,
   then add `seed_offset` (default 0). With case seed 11, execution seed 22
   and offset 7, the data seed is 11 and the method seed is 29.
4. Evaluation has its own seed and permutation offsets. See
   [numerical replay](../experiments/paper/README.md#scope-of-numerical-replay).

## Safe restarts

Use one writer per output directory, even for different cases or methods.
Concurrent runs need separate `--output` paths. A second writer exits with
a message while the first holds the directory lock. The operating system
releases the lock when the process ends. Leave the lock file in place.
After a successful retry or verified reuse, the runner clears the corresponding
failure record and log.

Keep one output directory per recipe. The runner records package version,
a digest of Python sources and the dataset registry, Python and core numerical
versions, the effective recipe and split identity. It records hashes of
local executables, supported script arguments and selected upstream entry
files. Relative scripts resolve from the runtime YAML. A changed script at
the same path blocks reuse even if that method was left out of the new command.

A successful unit publishes its results together. On retry, selected units
also need matching output hashes. A failed unit can be rerun after its
dependencies are fixed. Check the case's `failures` directory. For older
results without implementation metadata or any reported mismatch, keep
the old folder for inspection and choose a fresh `--output`. Do not copy
old units into it.

A forced stop can leave a hidden `.attempt-*` directory under a case.
It may contain private training rows, a worker request or partial output.
The runner ignores these leftovers on resume. Stop the writer and any child
workers, verify that the specific directory belongs to the interrupted run,
and keep any diagnostics you need before removing that directory manually.
Do not delete directories by prefix alone or share them as bug reports.

The checks cannot see every imported dependency in an external interpreter,
a remote service or an environment variable used by a worker. Record the
worker environment and model revision separately, and switch directories
when they change. A standalone CSV has no authenticated run identity.
