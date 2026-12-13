"""Paper adapters for the upstream GReaT, PAFT and GraDe trainers."""

from __future__ import annotations

import gc
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from functools import partial, wraps
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd

from dmf_dymeg.baselines.dependencies import discover, orders
from dmf_dymeg.baselines.numeric import finalize_numeric
from dmf_dymeg.dymeg.decoding import ReferencePools, batched_generate_numbers
from dmf_dymeg.dymeg.language_model import set_seed
from dmf_dymeg.dymeg.numbers import extract_first_number, format_value
from dmf_dymeg.dymeg.plan import GPT2_MEDIUM, GPT2_MEDIUM_REVISION
from dmf_dymeg.pipeline.timing import (
    audit_trainable,
    device_for,
    measure_batch,
    synchronize,
)

METHODS = {"official_great", "official_paft", "official_grade"}
SEED_OFFSETS = {"official_great": 17, "official_paft": 23, "official_grade": 31}


def extract_number(continuation: str) -> float | None:
    clause = re.split(r"[,;\n]+", continuation.strip(), maxsplit=1)[0]
    return None if re.search(r"\b(?:X\d+|E)\b", clause) else extract_first_number(clause)


def _wrapper(method: str, checkout: Path | None):
    if method == "official_grade":
        package = ModuleType("GraDe")
        package.__path__ = [str(checkout)]
        sys.modules[package.__name__] = package
        from GraDe.grade.grade import GraDe

        return GraDe
    if method == "official_paft":
        import peft

        sys.path.insert(0, str(checkout / "baselines" / "be_great_pafted"))
        if not hasattr(peft, "prepare_model_for_int8_training"):
            peft.prepare_model_for_int8_training = peft.prepare_model_for_kbit_training
    elif checkout is not None:
        sys.path.insert(0, str(checkout))
    from be_great.great import GReaT

    return GReaT


def _compat_forward(module) -> None:
    original = module.forward

    @wraps(original)
    def forward(*args, **kwargs):
        kwargs.pop("cache_position", None)
        kwargs.pop("num_items_in_batch", None)
        return original(*args, **kwargs)

    module.forward = forward


@dataclass
class Fitted:
    wrapper: Any
    device: Any
    order: list[str] | None
    stats: dict


def fit(
    method: str, reference: pd.DataFrame, options: dict, work: Path, *, seed: int,
    checkout: Path | None, fd_checkout: Path | None, timed: bool, conditional: bool = True,
) -> Fitted:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work.mkdir(parents=True, exist_ok=True)
    device = device_for(options.get("generation", {}).get("device", "cuda"))
    set_seed(seed)
    if options.get("local_files_only", True):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if timed:
        synchronize(device)
    start = perf_counter()
    precision = options.get("float_precision", 4)
    train = reference.drop(columns="E").round(precision)
    if conditional:
        train["E"] = reference["E"].astype(int).astype(str)
    order, grade_fds, fd_stats = None, [], {}
    if method in {"official_paft", "official_grade"}:
        try:
            order, grade_fds, fd_stats = discover(train, fd_checkout, work / "hyfd", options.get("fd_timeout", 120))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError) as exc:
            if options.get("fd_on_failure") != "empty":
                raise
            order, grade_fds = orders([], train.columns.tolist())
            fd_stats = {"hyfd_status": "failed", "hyfd_error": str(exc), "fd_pair_count": 0, "fd_rhs_count": 0}
        if method == "official_paft":
            train = train[order]
        else:
            order = None

    lora = {
        "r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": ["c_attn", "c_proj", "c_fc"],
        "bias": "none", "task_type": "CAUSAL_LM", **options.get("peft", {}),
    }
    train_args = {
        "max_steps": options.get("max_steps", 30), "learning_rate": options.get("lr", 5e-5),
        "weight_decay": options.get("weight_decay", 0.01), "bf16": options.get("bf16", True),
        "save_strategy": "no", "logging_steps": 10, "report_to": [],
        "disable_tqdm": True, "remove_unused_columns": False, **options.get("train_args", {}),
    }
    train_args["use_cpu"] = device.type == "cpu"
    model_id = options.get("model_name", GPT2_MEDIUM)
    revision = options.get("revision", GPT2_MEDIUM_REVISION if model_id in {"gpt2-medium", GPT2_MEDIUM} else None)
    pretrained = {"local_files_only": options.get("local_files_only", True)}
    if revision is not None:
        pretrained["revision"] = revision
    kwargs = {
        "llm": model_id, "experiment_dir": str(work / "trainer"),
        "epochs": options.get("epochs", 1), "batch_size": options.get("batch_size", 2), **train_args,
    }
    fit_args = {"conditional_col": "E" if conditional else None}
    if method == "official_great":
        kwargs.update(efficient_finetuning="lora", lora_config=lora, float_precision=precision)
        fit_args.update(random_conditional_col=False)
    elif method == "official_paft":
        kwargs.update(efficient_finetuning="lora")
        fit_args.update(having_order=True)
    else:
        kwargs.update(
            sparsity_lambda=0.001, use_dynamic_graph=True, num_head_groups=4, fd_lambda=0.1,
            fd_alpha=0.5, fd_list=grade_fds, only_update_graph=False,
        )
        fit_args.update(fd_list=grade_fds)
    cls = _wrapper(method, checkout)
    with (
        patch.object(AutoTokenizer, "from_pretrained", partial(AutoTokenizer.from_pretrained, **pretrained)),
        patch.object(AutoModelForCausalLM, "from_pretrained", partial(AutoModelForCausalLM.from_pretrained, **pretrained)),
    ):
        wrapper = cls(**kwargs)
    if method == "official_grade":
        wrapper.model = get_peft_model(wrapper.model, LoraConfig(**lora))
        for name, parameter in wrapper.model.named_parameters():
            if "graph_generator" in name:
                parameter.requires_grad_(True)
        for module in (wrapper.model, wrapper.model.base_model, wrapper.model.base_model.model):
            _compat_forward(module)
        wrapper.model.config.use_cache = False
        wrapper.model.generation_config.use_cache = False
    if timed:
        synchronize(device)
    setup_sec = perf_counter() - start
    start = perf_counter()
    trainer = wrapper.fit(train, **fit_args)
    if timed:
        synchronize(device)
    fit_sec = perf_counter() - start
    parameters = {name: int(param.numel()) for name, param in wrapper.model.named_parameters() if param.requires_grad}
    if timed and method != "official_grade":
        wrapper.model.config.use_cache = True
    stats = {
        **fd_stats, "setup_sec": setup_sec, "fit_sec": fit_sec, "optimizer_steps": int(trainer.state.global_step),
        "trainable_parameters": sum(parameters.values()), "torch_version": str(torch.__version__),
    }
    if timed:
        stats["parameter_audit"] = audit_trainable(
            parameters, lora["target_modules"], graph=method == "official_grade"
        )
    if order is not None:
        stats["paft_order"] = order
    return Fitted(wrapper, device, order, stats)


def sample(
    fitted: Fitted, reference: pd.DataFrame, rows: int, options: dict, *, seed: int,
    conditioned: bool = True, environments: list[int] | None = None, observer=None,
) -> tuple[pd.DataFrame, dict]:
    model, tokenizer = fitted.wrapper.model, fitted.wrapper.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(fitted.device)
    model.eval()
    generation = options.get("generation", {})
    pools = ReferencePools.fit(
        reference, mode=generation.get("fallback_mode", "pooled"),
        clip_mode=options.get("clip_mode", "reference_margin"),
    )
    rng = np.random.default_rng(seed)
    states = []
    for env in environments or pools.environments:
        for _ in range(rows):
            if fitted.order is None:
                order_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
                order = order_rng.permutation(pools.columns).tolist()
            else:
                order = [col for col in fitted.order if col != "E"]
            states.append((env, order, [f"E is {env}"] if conditioned else [], {"E": env}))
    failed = 0
    for position in range(len(pools.columns)):
        columns = [order[position] for _, order, _, _ in states]
        prompts = [", ".join([*pieces, f"{col} is"]) for (_, _, pieces, _), col in zip(states, columns, strict=True)]
        values, _ = batched_generate_numbers(
            model, tokenizer, fitted.device, prompts, generation,
            extract_number=extract_number, attention_mask_compat=True, batch_observer=observer,
        )
        for (env, _, pieces, result), col, value in zip(states, columns, values, strict=True):
            if value is None:
                failed += 1
                value = pools.fallback(env, col, rng)
            value = float(np.clip(value, *pools.bounds[col]))
            result[col] = value
            pieces.append(f"{col} is {format_value(value, precision=options.get('float_precision', 4))}")
    fields = len(states) * len(pools.columns)
    return pd.DataFrame([result for _, _, _, result in states], columns=[*pools.columns, "E"]), {
        "parse_failure_rate": failed / fields, "parse_failures": failed, "generated_fields": fields,
        "decode_mode": "guided_adapter",
    }


def run(
    method: str, reference: pd.DataFrame, rows: int, options: dict, work: Path, *, seed: int,
    checkout: Path | None, fd_checkout: Path | None, mode: str, batches: list[int],
) -> tuple[dict[int, pd.DataFrame], dict]:
    if mode in {"pooled", "per_env_separate"}:
        if batches or method != "official_great":
            raise ValueError("The pooled and separate guided adapters are GReaT quality protocols.")
        pieces, records = [], []
        fitted = None
        for env, block in reference.groupby("E", sort=True):
            env_seed = seed + 10007 * (int(env) + 1)
            training = block if mode == "per_env_separate" else reference
            if fitted is None:
                fitted = fit(
                    method, training, options, work / f"env-{env}", seed=env_seed if mode == "per_env_separate" else seed,
                    checkout=checkout, fd_checkout=fd_checkout, timed=False, conditional=False,
                )
            decode_seed = env_seed + 17 if mode == "per_env_separate" else env_seed
            set_seed(decode_seed)
            table, stats = sample(
                fitted, training, rows, options, seed=decode_seed, conditioned=False, environments=[int(env)],
            )
            pieces.append(table)
            records.append({**fitted.stats, **stats, "environment": int(env)})
            if mode == "per_env_separate":
                fitted = None
                gc.collect()
        result = finalize_numeric(pd.concat(pieces, ignore_index=True), reference, options)
        return {0: result}, {
            "variants": records, "fits": 1 if mode == "pooled" else len(pieces),
        }

    fitted = fit(
        method, reference, options, work, seed=seed, checkout=checkout, fd_checkout=fd_checkout, timed=bool(batches),
    )
    if not batches:
        table, stats = sample(fitted, reference, rows, options, seed=seed + SEED_OFFSETS[method])
        return {0: table}, {**fitted.stats, **stats}

    generation = options.get("generation", {})
    set_seed(seed + 70_001)
    model, tokenizer = fitted.wrapper.model, fitted.wrapper.tokenizer
    model.to(fitted.device).eval()
    batched_generate_numbers(
        model, tokenizer, fitted.device, ["E is 0, X0 is"] * 2,
        {**generation, "max_new_tokens": 1, "batch_size": 2}, attention_mask_compat=True,
    )
    results, timings = {}, {}
    for batch in batches:
        set_seed(seed + 91_003)
        config = {**options, "generation": {**generation, "batch_size": batch}}
        results[batch], timings[str(batch)] = measure_batch(
            lambda observer, config=config: sample(fitted, reference, rows, config, seed=seed + 91_003, observer=observer),
            batch=batch, device=fitted.device, fit_stats=fitted.stats,
        )
    return results, {**fitted.stats, "batches": timings}
