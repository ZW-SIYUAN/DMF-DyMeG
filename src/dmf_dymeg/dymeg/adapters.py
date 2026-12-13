"""Shared/shifted LoRA training with explicit instrumentation callbacks.

The shifted adapter is initialized by copying the trained shared adapter.
Seeds, optimizer steps and routing follow the paper's generation protocol.
Optional torch/transformers/peft dependencies are loaded at call time.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .language_model import TextDataset, make_collate, set_seed


def train_active_adapter(
    model,
    tokenizer,
    texts: list[str],
    config: dict[str, Any],
    *,
    seed: int,
    adapter_name: str,
    max_steps: int,
    seed_fn=set_seed,
    dataset_type=TextDataset,
    collate_factory=make_collate,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    if not texts or int(max_steps) <= 0:
        return {
            f"{adapter_name}_steps": 0,
            f"{adapter_name}_loss_first": math.nan,
            f"{adapter_name}_loss_last": math.nan,
            f"{adapter_name}_wall_sec": 0.0,
        }
    seed_fn(seed)
    model.set_adapter(adapter_name)
    device = next(model.parameters()).device
    dataset = dataset_type(texts, tokenizer, max_length=int(config.get("max_length", 160)))
    loader = DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 2)),
        shuffle=True,
        collate_fn=collate_factory(tokenizer),
    )
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config.get("lr", 0.0002)),
        weight_decay=float(config.get("weight_decay", 0.01)),
    )
    precision = str(config.get("precision", "bf16"))
    use_amp = device.type == "cuda" and precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    grad_accum = max(1, int(config.get("gradient_accumulation_steps", 1)))
    clip = float(config.get("clip_grad_norm", 1.0))
    losses: list[float] = []
    step = 0
    micro = 0
    started = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    while step < int(max_steps):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite {adapter_name} loss: {loss.item()}")
            (loss / grad_accum).backward()
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach().cpu().item()))
                step += 1
                if step >= int(max_steps):
                    break
    return {
        f"{adapter_name}_steps": int(step),
        f"{adapter_name}_micro_steps": int(micro),
        f"{adapter_name}_loss_first": float(losses[0]) if losses else math.nan,
        f"{adapter_name}_loss_last": float(losses[-1]) if losses else math.nan,
        f"{adapter_name}_loss_min": float(min(losses)) if losses else math.nan,
        f"{adapter_name}_wall_sec": float(time.time() - started),
    }


def copy_adapter_weights(model, *, src: str, dst: str) -> None:
    state = model.state_dict()
    pairs = []
    for key in list(state.keys()):
        marker = f".{src}."
        if marker in key:
            dst_key = key.replace(marker, f".{dst}.")
            if dst_key in state and state[key].shape == state[dst_key].shape:
                pairs.append((key, dst_key))
    with np.errstate(all="ignore"):
        for src_key, dst_key in pairs:
            state[dst_key].copy_(state[src_key])


def train_adapter_routed_lm(
    shared_texts: list[str],
    shifted_texts: list[str],
    config: dict[str, Any],
    route_config: dict[str, Any],
    *,
    seed: int,
    seed_fn=set_seed,
    trainer=train_active_adapter,
    copy_weights=copy_adapter_weights,
):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed_fn(seed)
    torch.set_float32_matmul_precision("high")
    model_name = str(config["model_name"])
    fetch = {"local_files_only": bool(config.get("local_files_only", False))}
    if config.get("revision") is not None:
        fetch["revision"] = config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, **fetch)
    model = AutoModelForCausalLM.from_pretrained(model_name, **fetch)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    peft_cfg = config.get("peft", {}) or {}
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(peft_cfg.get("r", 8)),
        lora_alpha=int(peft_cfg.get("lora_alpha", 16)),
        lora_dropout=float(peft_cfg.get("lora_dropout", 0.05)),
        target_modules=list(peft_cfg.get("target_modules", ["c_attn", "c_proj", "c_fc"])),
        bias=str(peft_cfg.get("bias", "none")),
    )
    model = get_peft_model(model, lora_config, adapter_name="shared")
    model.add_adapter("shifted", lora_config)
    if bool(config.get("gradient_checkpointing", False)):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    device = torch.device(
        "cuda" if torch.cuda.is_available() and bool(config.get("use_cuda", True)) else "cpu"
    )
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    shared_stats = trainer(
        model,
        tokenizer,
        shared_texts,
        config,
        seed=seed + 1,
        adapter_name="shared",
        max_steps=int(
            route_config.get("shared_max_steps", max(1, int(config.get("max_steps", 30)) // 2))
        ),
    )
    copy_weights(model, src="shared", dst="shifted")
    shifted_stats = trainer(
        model,
        tokenizer,
        shifted_texts,
        config,
        seed=seed + 2,
        adapter_name="shifted",
        max_steps=int(
            route_config.get("shifted_max_steps", max(1, int(config.get("max_steps", 30)) // 2))
        ),
    )
    model.config.use_cache = True
    total_param_count = int(sum(param.numel() for param in model.parameters()))
    trainable_param_count = int(
        sum(param.numel() for param in model.parameters() if param.requires_grad)
    )
    peak_memory_gb = math.nan
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_memory_gb = float(torch.cuda.max_memory_allocated(device) / 1024**3)
    stats = {
        **shared_stats,
        **shifted_stats,
        "train_steps": int(
            shared_stats.get("shared_steps", 0) + shifted_stats.get("shifted_steps", 0)
        ),
        "train_micro_steps": int(
            shared_stats.get("shared_micro_steps", 0) + shifted_stats.get("shifted_micro_steps", 0)
        ),
        "gradient_accumulation_steps": int(config.get("gradient_accumulation_steps", 1)),
        "train_wall_sec": float(
            shared_stats.get("shared_wall_sec", 0.0) + shifted_stats.get("shifted_wall_sec", 0.0)
        ),
        "train_loss_first": float(shared_stats.get("shared_loss_first", math.nan)),
        "train_loss_last": float(
            shifted_stats.get("shifted_loss_last", shared_stats.get("shared_loss_last", math.nan))
        ),
        "train_loss_min": float(
            np.nanmin(
                [
                    shared_stats.get("shared_loss_min", math.nan),
                    shifted_stats.get("shifted_loss_min", math.nan),
                ]
            )
        ),
        "lora_enabled": True,
        "adapter_routed": True,
        "shared_train_examples": int(len(shared_texts)),
        "shifted_train_examples": int(len(shifted_texts)),
        "trainable_params": trainable_param_count,
        "total_params": total_param_count,
        "trainable_param_fraction": (
            float(trainable_param_count / total_param_count) if total_param_count else math.nan
        ),
        "peak_train_memory_gb": peak_memory_gb,
        "device": str(device),
    }
    return (model, tokenizer, device, stats)
