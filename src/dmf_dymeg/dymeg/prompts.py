"""Mechanism-local serialization and shared/shifted training streams."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dmf_dymeg.common.tabular import feature_columns

from .config import DyMeGVariant
from .numbers import format_value
from .routing import context_parents, gate_is_open, route_for


def parent_piece(
    values: dict[str, float], *, adjacency: np.ndarray, node: int, precision: int
) -> str:
    parent_nodes = context_parents(adjacency, int(node))
    if not parent_nodes:
        return "parents none"
    parts = []
    for parent in parent_nodes:
        col = f"X{parent}"
        parts.append(f"{col} is {format_value(float(values[col]), precision=int(precision))}")
    return "parents " + "; ".join(parts)


def local_prompt(
    values: dict[str, float],
    *,
    adjacency: np.ndarray,
    node: int,
    env: int,
    conditioning: str,
    gates: np.ndarray | None,
    precision: int,
    include_value: bool,
) -> str:
    pieces: list[str] = []
    if conditioning in {"dense_env", "adapter_shifted"}:
        pieces.append(f"E is {int(env)}")
    elif conditioning == "mechanism_gate":
        if gate_is_open(gates, env=env, node=node):
            pieces.append(f"E is {int(env)}")
            pieces.append(f"gate X{int(node)} shifted")
        else:
            pieces.append(f"gate X{int(node)} shared")
    elif conditioning == "pooled":
        pass
    else:
        raise ValueError(f"Unknown conditioning={conditioning!r}")
    pieces.append(f"target X{int(node)}")
    pieces.append(
        parent_piece(values, adjacency=adjacency, node=int(node), precision=int(precision))
    )
    prompt = ", ".join(pieces) + ", value ="
    if include_value:
        prompt += f" {format_value(float(values[f'X{int(node)}']), precision=int(precision))}"
    return prompt


def mechanism_local_texts(
    reference: pd.DataFrame,
    *,
    adjacency: np.ndarray,
    variant: DyMeGVariant,
    gates: np.ndarray | None,
    precision: int,
) -> list[str]:
    texts: list[str] = []
    cols = feature_columns(reference)
    for _, row in reference.iterrows():
        values = {col: float(row[col]) for col in cols}
        env = int(row["E"])
        for node in range(len(cols)):
            texts.append(
                local_prompt(
                    values,
                    adjacency=adjacency,
                    node=node,
                    env=env,
                    conditioning=variant.conditioning,
                    gates=gates,
                    precision=precision,
                    include_value=True,
                )
            )
    return texts


def adapter_route_texts(
    reference: pd.DataFrame, *, adjacency: np.ndarray, gates: np.ndarray, precision: int
) -> tuple[list[str], list[str]]:
    shared: list[str] = []
    shifted: list[str] = []
    cols = feature_columns(reference)
    for _, row in reference.iterrows():
        values = {col: float(row[col]) for col in cols}
        env = int(row["E"])
        for node in range(len(cols)):
            route = route_for(gates, env=env, node=node)
            if route == "shifted":
                shifted.append(
                    local_prompt(
                        values,
                        adjacency=adjacency,
                        node=node,
                        env=env,
                        conditioning="adapter_shifted",
                        gates=gates,
                        precision=precision,
                        include_value=True,
                    )
                )
            else:
                shared.append(
                    local_prompt(
                        values,
                        adjacency=adjacency,
                        node=node,
                        env=env,
                        conditioning="pooled",
                        gates=None,
                        precision=precision,
                        include_value=True,
                    )
                )
    if not shared:
        shared = shifted[:]
    return (shared, shifted)
