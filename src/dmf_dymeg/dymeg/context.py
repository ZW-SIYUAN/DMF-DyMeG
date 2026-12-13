"""Train-only contexts and the two deterministic orders used in the paper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from dmf_dymeg.common.tabular import feature_columns


@dataclass(frozen=True)
class ContextLearnerConfig:
    max_context_size: int = 3
    candidate_pool_size: int = 5
    n_estimators: int = 60
    max_depth: int = 7
    min_samples_leaf: int = 8
    n_jobs: int = -1
    alpha: float = 0.01
    lambda_size: float = 0.03
    lambda_shift: float = 0.08
    lambda_dense: float = 0.0
    test_size: float = 0.3


def _regressor(config: ContextLearnerConfig, seed: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=int(config.n_estimators),
        max_depth=int(config.max_depth),
        min_samples_leaf=int(config.min_samples_leaf),
        n_jobs=int(config.n_jobs),
        random_state=int(seed),
    )


def _contexts_to_adj(contexts: list[list[int]], d: int) -> np.ndarray:
    adj = np.zeros((d, d), dtype=int)
    for target, parents in enumerate(contexts):
        for parent in parents:
            if int(parent) != int(target):
                adj[int(parent), int(target)] = 1
    return adj


def _candidate_importance_order(
    x: np.ndarray,
    y: np.ndarray,
    candidates: list[int],
    config: ContextLearnerConfig,
    seed: int,
) -> list[int]:
    if not candidates:
        return []
    model = _regressor(config, seed)
    model.fit(x[:, candidates], y)
    order = np.argsort(model.feature_importances_)[::-1]
    return [int(candidates[int(i)]) for i in order]


def _static_predictive_context(df: pd.DataFrame, config: ContextLearnerConfig, *, seed: int) -> np.ndarray:
    cols = feature_columns(df)
    x = df[cols].to_numpy(dtype=float)
    contexts: list[list[int]] = []
    for target, col in enumerate(cols):
        candidates = [i for i in range(len(cols)) if i != target]
        y = df[col].to_numpy(dtype=float)
        ordered = _candidate_importance_order(x, y, candidates, config, seed + 101 * (target + 1))
        contexts.append(sorted(ordered[: int(config.max_context_size)]))
    return _contexts_to_adj(contexts, len(cols))


def topological_order_with_cycle_break(adjacency: np.ndarray) -> list[int]:
    arr = np.asarray(adjacency, dtype=int)
    remaining = set(range(arr.shape[0]))
    order: list[int] = []
    while remaining:
        ready = [node for node in sorted(remaining) if not any(arr[parent, node] for parent in remaining)]
        if not ready:
            ready = [min(remaining)]
        node = int(ready[0])
        order.append(node)
        remaining.remove(node)
    return order


def project_adjacency_to_order(adjacency: np.ndarray, order: list[int]) -> np.ndarray:
    arr = np.asarray(adjacency, dtype=int).copy()
    np.fill_diagonal(arr, 0)
    position = {int(node): idx for idx, node in enumerate(order)}
    projected = np.zeros_like(arr, dtype=int)
    for parent in range(arr.shape[0]):
        for child in range(arr.shape[1]):
            if int(arr[parent, child]) and position.get(int(parent), 10**9) < position.get(int(child), -1):
                projected[parent, child] = 1
    return projected

def prepare_contexts(
    reference: pd.DataFrame,
    config: ContextLearnerConfig,
    *,
    seed: int,
    use_contexts: bool = True,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Return the projected graph, its projection order and its effective order."""
    size = len(feature_columns(reference))
    raw = (
        _static_predictive_context(reference, config, seed=seed)
        if use_contexts
        else np.zeros((size, size), dtype=int)
    )
    projection_order = topological_order_with_cycle_break(raw)
    projected = project_adjacency_to_order(raw, projection_order)
    return projected, projection_order, topological_order_with_cycle_break(projected)
