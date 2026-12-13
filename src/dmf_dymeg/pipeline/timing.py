"""Synchronized decode measurements shared by the local and external workers."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter


def device_for(name: str):
    import torch

    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this protocol. Use a CUDA runtime or a CPU smoke protocol.")
    return device


def synchronize(device) -> None:
    if device.type == "cuda":
        import torch

        torch.cuda.synchronize(device)


@dataclass
class Batches:
    launches: int = 0
    largest: int = 0
    fields: int = 0
    prompt_tokens: int = 0
    padded_prompt_tokens: int = 0
    generated_tokens: int = 0

    def __call__(self, inputs, output, tokenizer) -> None:
        rows, width = inputs["input_ids"].shape
        self.launches += 1
        self.largest = max(self.largest, rows)
        self.fields += rows
        mask = inputs.get("attention_mask")
        self.prompt_tokens += rows * width if mask is None else int(mask.sum().item())
        self.padded_prompt_tokens += rows * width
        self.generated_tokens += int((output[:, width:] != tokenizer.pad_token_id).sum().item())


def measure_batch(sample, *, batch: int, device, fit_stats: dict):
    """Time the guided sampler and capture observed batch and token counts."""
    import torch

    observer = Batches()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    table, generation = sample(observer)
    synchronize(device)
    wall = perf_counter() - start
    if not 0 < observer.largest <= batch or observer.fields != generation["generated_fields"]:
        raise RuntimeError("Observed generation batches or field count differ from the recorded run.")
    return table, {
        **generation, "device": str(device), "requested_batch": batch,
        "generation_launches": observer.launches, "max_effective_batch": observer.largest,
        "prompt_tokens": observer.prompt_tokens, "padded_prompt_tokens": observer.padded_prompt_tokens,
        "generated_tokens": observer.generated_tokens,
        "setup_sec": fit_stats["setup_sec"], "fit_sec": fit_stats["fit_sec"], "generation_sec": wall,
        "pipeline_sec": fit_stats["setup_sec"] + fit_stats["fit_sec"] + wall,
        "generated_rows": len(table), "generation_sec_per_1k": wall * 1000 / len(table),
        "rows_per_sec": len(table) / wall, "fields_per_sec": observer.fields / wall,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }


def audit_trainable(parameters: dict[str, int], targets: list[str], *, graph: bool = False) -> dict:
    lora = {name: size for name, size in parameters.items() if "lora_" in name}
    graph_parameters = {name: size for name, size in parameters.items() if "graph_generator" in name}
    if not lora or (graph and not graph_parameters):
        raise RuntimeError("Missing expected trainable LoRA or dynamic-graph parameters.")
    if any(not any(target in name.split(".") for target in targets) for name in lora):
        raise RuntimeError(f"Trainable LoRA parameters do not match targets {targets}.")
    unexpected = set(parameters) - lora.keys() - (graph_parameters.keys() if graph else set())
    if unexpected:
        raise RuntimeError(f"Unexpected trainable parameters {sorted(unexpected)}.")
    return {"tensors": parameters, "lora_parameters": sum(lora.values()), "graph_parameters": sum(graph_parameters.values())}
