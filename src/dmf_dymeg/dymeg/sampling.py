"""Autoregressive numeric sampling with explicit route and decoder hooks.

The callbacks keep runtime observers and controlled ablations attached to the
actual operations after extraction from the experiment runner.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from .config import DyMeGVariant
from .decoding import ReferencePools, batched_generate_numbers
from .prompts import local_prompt
from .routing import route_for


def batched_generate_with_routes(
    model,
    tokenizer,
    device,
    prompts: list[str],
    routes: list[str],
    gen_config: dict[str, Any],
    *,
    generate_numbers=batched_generate_numbers,
) -> tuple[list[float | None], list[str]]:
    values: list[float | None] = [None] * len(prompts)
    continuations: list[str] = [""] * len(prompts)
    for route in ["shared", "shifted"]:
        idx = [i for i, candidate in enumerate(routes) if candidate == route]
        if not idx:
            continue
        model.set_adapter(route)
        route_prompts = [prompts[i] for i in idx]
        route_values, route_continuations = generate_numbers(
            model, tokenizer, device, route_prompts, gen_config
        )
        for i, value, continuation in zip(idx, route_values, route_continuations, strict=True):
            values[i] = value
            continuations[i] = continuation
    return (values, continuations)


def sample_mechanism_local_table(
    model,
    tokenizer,
    device,
    reference: ReferencePools,
    *,
    adjacency: np.ndarray,
    variant: DyMeGVariant,
    order: list[int],
    gates: np.ndarray | None,
    rows_per_env: int,
    seed: int,
    generation_config: dict[str, Any],
    precision: int,
    generate_numbers=batched_generate_numbers,
    route_generator=None,
    prompt_builder=local_prompt,
    route_selector=route_for,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if route_generator is None:
        route_generator = partial(batched_generate_with_routes, generate_numbers=generate_numbers)
    rng = np.random.default_rng(int(seed))
    states: list[dict[str, Any]] = []
    for env in reference.environments:
        for _ in range(int(rows_per_env)):
            states.append({"env": env, "values": {}})
    model.eval()
    parse_failures = 0
    total_fields = 0
    clipped_fields = 0
    route_counts = {"shared": 0, "shifted": 0}
    raw_examples: list[dict[str, Any]] = []
    for node in order:
        prompts: list[str] = []
        routes: list[str] = []
        col = f"X{int(node)}"
        for state in states:
            env = int(state["env"])
            route = (
                route_selector(gates, env=env, node=int(node))
                if variant.interface == "adapter_routed"
                else "shared"
            )
            conditioning = variant.conditioning
            if variant.interface == "adapter_routed":
                conditioning = "adapter_shifted" if route == "shifted" else "pooled"
            prompt = prompt_builder(
                state["values"],
                adjacency=adjacency,
                node=int(node),
                env=env,
                conditioning=conditioning,
                gates=gates,
                precision=precision,
                include_value=False,
            )
            prompts.append(prompt)
            routes.append(route)
            route_counts[route] = route_counts.get(route, 0) + 1
        if variant.interface == "adapter_routed":
            values, continuations = route_generator(
                model, tokenizer, device, prompts, routes, generation_config
            )
        else:
            values, continuations = generate_numbers(
                model, tokenizer, device, prompts, generation_config
            )
        for state, value, continuation in zip(states, values, continuations, strict=True):
            total_fields += 1
            env = int(state["env"])
            if value is None:
                parse_failures += 1
                value = reference.fallback(env, col, rng)
                if len(raw_examples) < 10:
                    raw_examples.append(
                        {"prompt_col": col, "continuation": continuation, "fallback": True}
                    )
            lo, hi = reference.bounds[col]
            clipped = float(np.clip(float(value), lo, hi))
            clipped_fields += int(abs(clipped - float(value)) > 1e-12)
            state["values"][col] = clipped
    cols = reference.columns
    rows = []
    for state in states:
        row = {col: float(state["values"][col]) for col in cols}
        row["E"] = int(state["env"])
        rows.append(row)
    synthetic = pd.DataFrame(rows, columns=[*cols, "E"])
    return (
        synthetic,
        {
            "parse_failure_rate": (
                float(parse_failures / total_fields) if total_fields else math.nan
            ),
            "parse_failures": int(parse_failures),
            "generated_fields": int(total_fields),
            "clip_rate": float(clipped_fields / total_fields) if total_fields else math.nan,
            "clipped_fields": int(clipped_fields),
            "raw_parse_examples": raw_examples,
            "decode_mode": f"{variant.interface}_guided_numeric",
            "route_shared_fraction": float(
                route_counts["shared"] / max(sum(route_counts.values()), 1)
            ),
            "route_shifted_fraction": float(
                route_counts["shifted"] / max(sum(route_counts.values()), 1)
            ),
        },
    )
