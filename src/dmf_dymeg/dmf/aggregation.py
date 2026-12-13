"""Case-wise distance to the minimum over a declared comparison pool."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def adtm(
    results: pd.DataFrame, *, pool: Iterable[str], lower_is_better: Iterable[str] = ()
) -> pd.DataFrame:
    """Return long-form cells with normalized values, leaving undefined cells missing.

    Each case and metric in the selected surface must contain a row for every
    pool member. An undefined metric is represented by a row with a missing value.
    """
    members = tuple(pool)
    if not members or len(set(members)) != len(members):
        raise ValueError("The comparison pool must contain distinct methods.")
    columns = ["case", "method", "metric", "value"]
    missing = set(columns) - set(results.columns)
    if missing:
        raise ValueError(f"Missing ADTM input columns: {sorted(missing)}")
    cells = results.loc[results["method"].isin(members), columns].copy()
    if cells.empty or cells[["case", "method", "metric"]].isna().any().any():
        raise ValueError("The comparison pool has no cells or has missing identifiers.")
    if cells.duplicated(["case", "method", "metric"]).any():
        raise ValueError("Each case, method and metric must identify a unique row.")
    sizes = cells.groupby(["case", "metric"], sort=False, observed=True)["method"].size()
    if not sizes.eq(len(members)).all():
        case, metric = sizes[~sizes.eq(len(members))].index[0]
        raise ValueError(f"Incomplete comparison pool for case {case!r}, metric {metric!r}.")

    oriented = pd.to_numeric(cells["value"], errors="raise").replace([np.inf, -np.inf], np.nan)
    oriented = oriented.mask(cells["metric"].isin(lower_is_better), -oriented)
    grouped = oriented.groupby([cells["case"], cells["metric"]], sort=False, observed=True)
    low = grouped.transform("min")
    span = grouped.transform("max") - low
    cells["adtm"] = (oriented - low) / span.where(span.gt(1e-12))
    return cells
