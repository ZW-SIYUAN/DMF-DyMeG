"""Binary shared/shifted routing and context-mask parent lookup.

A gate opens at >= 0.5. Missing gates and out-of-range cells remain shared.
Context-mask parents use nonzero entries, unlike binary SCM parents_of.
"""

from __future__ import annotations

import numpy as np


def context_parents(adjacency: np.ndarray, node: int) -> list[int]:
    arr = np.asarray(adjacency).astype(int)
    return [int(i) for i in np.flatnonzero(arr[:, int(node)])]


def gate_is_open(gates: np.ndarray | None, *, env: int, node: int) -> bool:
    if gates is None:
        return False
    env_i = int(env)
    node_i = int(node)
    arr = np.asarray(gates, dtype=float)
    if env_i < 0 or env_i >= arr.shape[0] or node_i < 0 or (node_i >= arr.shape[1]):
        return False
    return float(arr[env_i, node_i]) >= 0.5


def route_for(gates: np.ndarray | None, *, env: int, node: int) -> str:
    return "shifted" if gate_is_open(gates, env=env, node=node) else "shared"
