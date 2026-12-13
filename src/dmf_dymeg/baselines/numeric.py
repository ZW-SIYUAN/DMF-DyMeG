"""Shared finalization for the direct-adaptation adapters."""

import numpy as np
import pandas as pd

from dmf_dymeg.dymeg.decoding import reference_bounds


def finalize_numeric(table: pd.DataFrame, train: pd.DataFrame, options: dict) -> pd.DataFrame:
    """Reject nonfinite outputs before clipping features and restoring environment order."""
    if not table.columns.is_unique or set(table) != set(train):
        raise ValueError("The generated columns must match the training schema.")
    result = table[train.columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite direct-adaptation output.")
    bounds = reference_bounds(train, clip_mode=options.get("clip_mode", "reference_margin"))
    for column, (low, high) in bounds.items():
        result[column] = result[column].astype(float).clip(low, high)
    return result.sort_values("E", kind="stable").reset_index(drop=True)
