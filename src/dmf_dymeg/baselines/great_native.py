"""First-party worker for an independently installed native GReaT comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    import pandas as pd
    from be_great import GReaT
    from transformers import set_seed

    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if request["version"] != 1:
        raise ValueError("Unsupported generation request.")
    train = pd.read_csv(request["training"], float_precision="round_trip")
    environment = request["environment"]
    mode = request["mode"]
    native_options = dict(request["options"])
    sample_options = dict(native_options.pop("sample", {}))
    attempts = int(native_options.pop("sample_attempts", 4))
    multiplier = int(native_options.pop("sample_multiplier", 2))
    if attempts < 1 or multiplier < 1:
        raise ValueError("Sample attempts and proposal multiplier must be positive.")
    rows, seed = request["rows_per_env"], request["seed"]
    labels = sorted(train[environment].unique())
    features = [column for column in train if column != environment]

    def fit(table, index: int, conditional: str | None):
        set_seed(seed + index)
        options = {**native_options, "seed": seed + index,
                   "experiment_dir": str(Path(request["synthetic"]).parent / f"trainer-{index}")}
        model = GReaT(**options)
        model.fit(table, conditional_col=conditional, random_conditional_col=False)
        return model

    def sample(model, label, *, condition=None, expected_label=None):
        accepted = []
        count = 0
        for _ in range(attempts):
            batch = model.sample((rows - count) * multiplier, **sample_options, **(condition or {}))
            if expected_label is not None:
                batch = batch.loc[batch[environment].eq(expected_label)]
            numeric = batch[features].apply(pd.to_numeric, errors="coerce")
            numeric = numeric.replace([float("inf"), -float("inf")], float("nan")).dropna()
            accepted.append(numeric.head(rows - count))
            count += len(accepted[-1])
            if count == rows:
                return pd.concat(accepted, ignore_index=True).assign(**{environment: label})
        raise RuntimeError(f"GReaT yielded {count}/{rows} valid rows for environment {label!r}.")

    if mode == "E_as_column":
        if sample_options.get("guided_sampling"):
            # Treat the environment as categorical for native exact-value
            # constraints, which discretize numeric columns.
            codes = {label: f"env_{index}" for index, label in enumerate(labels)}
            model = fit(train.assign(**{environment: train[environment].map(codes)}), 0, environment)
            generated = [
                sample(model, label, condition={"conditions": {environment: f"== {codes[label]}"}},
                       expected_label=codes[label])
                for label in labels
            ]
        else:
            model = fit(train, 0, environment)
            generated = [
                sample(model, label, condition={"start_col": environment, "start_col_dist": {label: 1.0}},
                       expected_label=label)
                for label in labels
            ]
    elif mode == "pooled":
        model = fit(train.drop(columns=environment), 0, None)
        generated = [sample(model, label) for label in labels]
    elif mode == "per_env_separate":
        generated = []
        for index, label in enumerate(labels):
            model = fit(train.loc[train[environment] == label].drop(columns=environment), index, None)
            generated.append(sample(model, label))
    else:
        raise ValueError(f"Unsupported GReaT conditioning mode: {mode!r}")
    pd.concat(generated, ignore_index=True)[list(train.columns)].to_csv(request["synthetic"], index=False)


if __name__ == "__main__":
    main()
