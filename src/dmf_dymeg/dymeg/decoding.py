"""Guided numeric decoding, reference clipping bounds and parse fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from dmf_dymeg.common.tabular import feature_columns

from .numbers import extract_first_number


def reference_bounds(
    reference: pd.DataFrame, *, clip_mode: str = "reference_margin",
) -> dict[str, tuple[float, float]]:
    """Use the main generator's 25% margin or the direct-adaptation training range."""
    if clip_mode not in {"reference_margin", "train_minmax"}:
        raise ValueError(f"Unknown clip_mode {clip_mode!r}.")
    bounds: dict[str, tuple[float, float]] = {}
    for col in feature_columns(reference):
        values = reference[col].to_numpy(dtype=float)
        lo = float(np.min(values))
        hi = float(np.max(values))
        margin = 0.25 * max(hi - lo, 1e-06) if clip_mode == "reference_margin" else 0.0
        bounds[col] = (lo - margin, hi + margin)
    return bounds


@dataclass
class ReferencePools:
    """Reference bounds and column values needed by the executed sampler."""

    columns: list[str]
    environments: list[int]
    bounds: dict[str, tuple[float, float]]
    pooled: dict[str, list[float]]
    by_environment: dict[str, dict[str, list[float]]]
    mode: str

    @classmethod
    def fit(
        cls, reference: pd.DataFrame, *, mode: str, clip_mode: str = "reference_margin",
    ) -> ReferencePools:
        if mode not in {"pooled", "env"}:
            raise ValueError("fallback_mode must be pooled or env.")
        columns = feature_columns(reference)
        per_env = (
            {
                str(int(env)): {col: block[col].to_numpy(dtype=float).tolist() for col in columns}
                for env, block in reference.groupby("E", sort=True)
            }
            if mode == "env"
            else {}
        )
        return cls(
            columns,
            sorted(int(env) for env in reference["E"].unique()),
            reference_bounds(reference, clip_mode=clip_mode),
            {col: reference[col].to_numpy(dtype=float).tolist() for col in columns},
            per_env,
            mode,
        )

    def fallback(self, env: int, column: str, rng: np.random.Generator) -> float:
        candidates = self.by_environment.get(str(env), {}).get(column) or self.pooled[column]
        return float(rng.choice(candidates))


def extract_generated_number(continuation: str) -> float | None:
    first_clause = (
        continuation.strip()
        .split(",", maxsplit=1)[0]
        .split(";", maxsplit=1)[0]
        .split("\n", maxsplit=1)[0]
    )
    if "X" in first_clause or "E is" in first_clause or "gate" in first_clause:
        return None
    return extract_first_number(first_clause)


def batched_generate_numbers(
    model,
    tokenizer,
    device,
    prompts: list[str],
    gen_config: dict[str, Any],
    *,
    extract_number=extract_generated_number,
    attention_mask_compat: bool = False,
    batch_observer=None,
) -> tuple[list[float | None], list[str]]:
    import torch

    tokenizer.padding_side = "left"
    batch_size = int(gen_config.get("batch_size", 16))
    values: list[float | None] = []
    continuations: list[str] = []
    for start in range(0, len(prompts), batch_size):
        prompt_batch = prompts[start : start + batch_size]
        encoded = tokenizer(
            prompt_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=int(gen_config.get("max_prompt_length", 192)),
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            do_sample = bool(gen_config.get("do_sample", True))
            generate_kwargs = {
                "max_new_tokens": int(gen_config.get("max_new_tokens", 10)),
                "do_sample": do_sample,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if do_sample:
                generate_kwargs.update(
                    {
                        "temperature": float(gen_config.get("temperature", 0.85)),
                        "top_p": float(gen_config.get("top_p", 0.95)),
                    }
                )
            try:
                output = model.generate(**encoded, **generate_kwargs)
            except ValueError as exc:
                if not attention_mask_compat or "attention_mask" not in str(exc):
                    raise
                output = model.generate(
                    **{key: val for key, val in encoded.items() if key != "attention_mask"},
                    **generate_kwargs,
                )
        if batch_observer is not None:
            batch_observer(encoded, output, tokenizer)
        prompt_width = int(encoded["input_ids"].shape[1])
        for row in output:
            continuation = tokenizer.decode(row[prompt_width:], skip_special_tokens=True)
            continuations.append(continuation)
            values.append(extract_number(continuation))
    return (values, continuations)
