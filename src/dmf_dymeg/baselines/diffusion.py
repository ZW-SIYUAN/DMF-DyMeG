"""Run the paper's budget-capped diffusion baselines in disposable directories."""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
from contextlib import chdir
from functools import partial, wraps
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from dmf_dymeg.dymeg.language_model import set_seed
from dmf_dymeg.pipeline.timing import device_for

DIFFUSION = {"tabddpm", "tabsyn", "tabdiff"}


def resample_by_environment(frame: pd.DataFrame, rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    indices = [
        rng.choice(block.index.to_numpy(), rows, replace=len(block) < rows)
        for _, block in frame.groupby("E", sort=True)
    ]
    return frame.loc[np.concatenate(indices)].reset_index(drop=True)


def _scratch(checkout: Path, work: Path, method: str) -> None:
    def source_only(directory, names):
        excluded = {".git", "__pycache__", "ckpt", "result", "synthetic", "report_runs", "data"}
        return [
            name for name in names
            if name in excluded or ((Path(directory) / name).is_file() and Path(name).suffix not in {".py", ".toml"})
        ]

    work.mkdir()
    for path in checkout.glob("*.py"):
        shutil.copy2(path, work / path.name)
    subdirectories = {
        "tabddpm": ("baselines/tabddpm", "src"),
        "tabsyn": ("tabsyn", "src"),
        "tabdiff": ("tabdiff", "src", "eval"),
    }[method]
    for name in subdirectories:
        shutil.copytree(checkout / name, work / name, ignore=source_only)


def _input(reference: pd.DataFrame) -> None:
    data = Path("data/paper_case")
    data.mkdir(parents=True)
    info = Path("data/Info")
    info.mkdir()
    reference.to_csv(data / "table.csv", index=False)
    payload = {
        "name": "paper_case", "task_type": "regression", "header": "infer",
        "column_names": reference.columns.tolist(), "num_col_idx": list(range(reference.shape[1] - 2)),
        "cat_col_idx": [reference.shape[1] - 1], "target_col_idx": [reference.shape[1] - 2],
        "file_type": "csv", "data_path": str(data / "table.csv"), "val_path": None, "test_path": None,
    }
    (info / "paper_case.json").write_text(json.dumps(payload), encoding="utf-8")
    subprocess.run([sys.executable, "process_dataset.py", "--dataname", "paper_case"], check=True)


def _scheduler(factory):
    @wraps(factory)
    def build(*args, **kwargs):
        kwargs.pop("verbose", None)
        return factory(*args, **kwargs)

    return build


def _dataloader(factory):
    @wraps(factory)
    def build(*args, **kwargs):
        kwargs["num_workers"] = 0
        return factory(*args, **kwargs)

    return build


def _tabsyn(options: dict, device, destination: Path) -> None:
    def capped_range(cap: int):
        def epochs(*args: int):
            return range(min(args[0], cap)) if len(args) == 1 else range(*args)

        return epochs

    args = SimpleNamespace(
        dataname="paper_case", device=str(device), gpu=device.index or 0, save_path=str(destination),
        max_beta=1e-2, min_beta=1e-5, lambd=0.7, steps=options.get("sample_steps", 50),
    )
    for name, cap in (("tabsyn.vae.main", "vae_epoch_cap"), ("tabsyn.main", "diffusion_epoch_cap")):
        module = importlib.import_module(name)
        module.range = capped_range(options.get(cap, 64))
        module.ReduceLROnPlateau = _scheduler(module.ReduceLROnPlateau)
        module.DataLoader = _dataloader(module.DataLoader)
        module.main(args)
    sampler = importlib.import_module("tabsyn.sample")
    sampler.sample = partial(sampler.sample, num_steps=args.steps, device=args.device)
    sampler.main(args)


def _tabddpm(options: dict, device, destination: Path, variables: int, size: int) -> None:
    from baselines.tabddpm import main_sample, main_train

    config = f"""parent_dir = "configs/paper_case"
model_save_path = "ckpt/paper_case"
sample_save_path = "sampled/paper_case"
real_data_path = "data/paper_case"
num_numerical_features = {variables}
task_type = "regression"
model_type = "mlp"
seed = 0

[model_params]
num_classes = 2
is_y_cond = false

[model_params.rtdl_params]
d_layers = {json.dumps(options.get("hidden_layers", [128, 128]))}
dropout = 0.0

[diffusion_params]
num_timesteps = {int(options.get("diffusion_timesteps", 8))}
gaussian_loss_type = "mse"

[train.main]
steps = {int(options.get("train_steps", 32))}
lr = 0.001
weight_decay = 0.0
batch_size = {int(options.get("batch_size", 4096))}

[train.T]
seed = 0
normalization = "quantile"
num_nan_policy = "mean"
cat_nan_policy = "__none__"
cat_min_frequency = "__none__"
cat_encoding = "__none__"
y_policy = "default"

[sample]
num_samples = {size}
batch_size = {int(options.get("sampling_batch_size", 10000))}
seed = 0
"""
    configs = Path("baselines/tabddpm/configs")
    configs.mkdir(exist_ok=True)
    (configs / "paper_case.toml").write_text(config, encoding="utf-8")
    args = SimpleNamespace(
        dataname="paper_case", device=str(device), gpu=device.index or 0, save_path=str(destination),
        steps=options.get("sample_steps", 8), ddim=options.get("ddim", False),
    )
    main_train.main(args)
    main_sample.main(args)


def _tabdiff(options: dict, device, destination: Path) -> None:
    from tabdiff import main, trainer

    import src

    trainer.ReduceLROnPlateau = _scheduler(trainer.ReduceLROnPlateau)
    main.DataLoader = _dataloader(main.DataLoader)
    load_base = src.load_config
    steps = options.get("train_steps", 8)

    def load_config(path):
        config = load_base(path)
        config["train"]["main"].update(
            steps=steps, check_val_every=steps, batch_size=options.get("batch_size", 4096)
        )
        config["diffusion_params"]["num_timesteps"] = options.get("diffusion_timesteps", 8)
        config["sample"]["batch_size"] = options.get("sampling_batch_size", 10000)
        return config

    src.load_config = load_config
    args = SimpleNamespace(
        dataname="paper_case", mode="train", method="tabdiff", gpu=device.index or 0,
        debug=False, no_wandb=True, exp_name="paper_run", deterministic=False, y_only=False,
        non_learnable_schedule=False, num_samples_to_generate=None, ckpt_path=None,
        report=False, num_runs=1, impute=False, trial_start=0, trial_size=1, resample_rounds=1,
        impute_condition="x_t", y_only_model_path=None, w_num=0.6, w_cat=0.6, device=str(device),
    )
    if options.get("disable_density_plots", True):
        evaluate = trainer.Trainer.evaluate_generation

        def evaluate_without_plotting(self, *args, **kwargs):
            kwargs["plot_density"] = False
            return evaluate(self, *args, **kwargs)

        trainer.Trainer.evaluate_generation = evaluate_without_plotting
    main.main(args)
    path = Path("tabdiff/result/paper_case/paper_run") / str(steps)
    candidates = [path / "samples.csv", path / "ema/samples.csv"]
    source = next((item for item in candidates if item.is_file()), None)
    if source is None:
        raise RuntimeError("TabDiff did not write routine evaluation samples.")
    shutil.copyfile(source, destination)


def run(
    method: str, checkout: Path, reference: pd.DataFrame, options: dict, work: Path, *,
    rows: int, seed: int, regime: str, case_seed: int,
) -> tuple[pd.DataFrame, dict]:
    set_seed(seed)
    device = device_for(options.get("device", "cuda"))
    start = perf_counter()
    scratch = work / "upstream"
    destination = work / "raw-synthetic.csv"
    _scratch(checkout, scratch, method)
    sys.path.insert(0, str(scratch))
    with chdir(scratch):
        _input(reference)
        if method == "tabddpm":
            _tabddpm(options, device, destination, reference.shape[1] - 1, len(reference))
        elif method == "tabsyn":
            _tabsyn(options, device, destination)
        else:
            _tabdiff(options, device, destination)
    # Retain the paper's CSV readback at the upstream diffusion boundary.
    synthetic = pd.read_csv(destination)[reference.columns].apply(pd.to_numeric, errors="coerce")
    labels = sorted(reference["E"].unique().tolist())
    synthetic["E"] = synthetic["E"].round()
    valid = np.isfinite(synthetic).all(axis=1) & synthetic["E"].isin(labels)
    invalid_rows = int((~valid).sum())
    table = synthetic.loc[valid].copy()
    table["E"] = table["E"].astype(int)
    counts = table["E"].value_counts().to_dict()
    if set(counts) != set(labels):
        raise RuntimeError(f"The native diffusion sample misses one or more environments. Counts were {counts}.")
    if regime != "rme":
        table = resample_by_environment(table, rows, case_seed + 701 if regime == "cms" else seed + 19)
    return table.reset_index(drop=True), {
        "wall_sec": perf_counter() - start, "native_rows": len(synthetic),
        "native_environment_counts": {str(key): value for key, value in counts.items()},
        "invalid_row_rate": invalid_rows / len(synthetic),
    }
