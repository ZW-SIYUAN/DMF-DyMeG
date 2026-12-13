"""Shared tabular conventions; E is the environment, all other columns are features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Preserve input column order and exclude only the environment column."""
    return [c for c in df.columns if c != "E"]


def parents_of(adjacency: np.ndarray, node: int) -> list[int]:
    """Parents in a binary SCM adjacency (row parent, column child)."""
    return [int(i) for i in np.where(adjacency[:, node] == 1)[0]]
