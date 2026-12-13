"""Build the paper's case-wise ADTM tables from local long-form metrics."""

from pathlib import Path

import numpy as np
import pandas as pd

from dmf_dymeg.dmf.aggregation import adtm

from .alignment import COMPONENTS, alignment_tables
from .experiments import _write_table

DIAGNOSTICS = (
    "oracle", "local_only_preserving", "marginal_matching", "pooled_average",
    "pooled_row_mixing", "wrong_parent_conditional", "env_label_rotation", "dense_shift_corruption",
)
LLMS = ("great", "paft", "grade")
MAIN = ("holdout", *LLMS, "dymeg")
AXES = ("O-EF", "P-EF", "O-BS", "P-BS", "O-PC", "P-PC")
TABLES = {
    "rq1": ("cms", (*DIAGNOSTICS, *LLMS, "tabddpm", "tabsyn", "tabdiff"),
            ("Shape", "Trend", "Global Utility", *AXES), 153),
    "rq3": ("cms", MAIN, AXES, 144),
    "rq4": ("rme", MAIN, ("P-EF", "P-BS", "P-PC"), 15),
}
LABELS = dict(zip(DIAGNOSTICS, (
    "Oracle", "Local-only", "Marginal", "Pooled avg.", "Row mixing", "Wrong parent",
    "Env rotation", "Dense corrupt.",
), strict=True))
LABELS.update(holdout="Holdout", great="GReaT", paft="PAFT", grade="GraDe", dymeg="DyMeG",
              tabddpm="TabDDPM", tabsyn="TabSyn", tabdiff="TabDiff")


def _read(path: Path) -> pd.DataFrame:
    source = path / "raw-metrics.csv" if path.is_dir() else path
    data = pd.read_csv(source, float_precision="round_trip")
    missing = {"case", "method", "metric", "regime", "batch", "value", "status"} - set(data)
    if missing:
        raise ValueError(f"Missing raw metric columns {sorted(missing)}.")
    return data


def _normalize(data: pd.DataFrame, table: str, allow_partial: bool, *, components: bool = False):
    """Require all cells, including undefined ones, before computing case-wise ADTM."""
    regime, pool, metrics, expected = TABLES[table]
    if components:
        metrics = COMPONENTS
    if not data.regime.eq(regime).all() or not data.batch.eq(0).all():
        raise ValueError(f"{table} requires untimed {regime} metrics.")
    if data["case"].isna().any():
        raise ValueError("Missing case identifier.")
    if regime == "cms":
        if not data["case"].str.startswith(("pos_", "noshift_")).all():
            raise ValueError("CMS reports require the protocol's positive and no-shift identifiers.")
        if table == "rq3":
            data = data[data["case"].str.startswith("pos_")]
    cases = data["case"].unique()
    if not len(cases) or len(cases) > expected or (len(cases) != expected and not allow_partial):
        raise ValueError(f"Found {len(cases)} of {expected} {table} cases. Use --allow-partial for a subset.")
    if table == "rq1":
        positives = sum(case.startswith("pos_") for case in cases)
        if positives > 144 or len(cases) - positives > 9:
            raise ValueError("RQ1 expects 144 positive cases and nine no-shift controls.")
    cells = data[data.metric.isin(metrics) & data.method.isin(pool)].copy()
    keys = ["case", "method", "metric"]
    if cells.duplicated(keys).any():
        raise ValueError("Duplicate raw metric cell.")
    index = pd.MultiIndex.from_product([cases, pool, metrics], names=keys)
    missing = index.difference(cells.set_index(keys).index)
    if len(missing):
        raise ValueError(f"Incomplete {table} pool. First missing case, method and metric {missing[0]}.")
    cells["value"] = pd.to_numeric(cells.value, errors="raise")
    valid = cells.status.isin(["ok", "imputed"])
    if (not cells.status.isin(["ok", "imputed", "undefined", "not_applicable"]).all()
            or not np.isfinite(cells.value).eq(valid).all() or np.isinf(cells.value).any()):
        raise ValueError("Inconsistent metric status and value.")
    if table == "rq1":
        positive_only = (*AXES[2:], "PMSR", "Recall")
        cells.loc[cells["case"].str.startswith("noshift_") & cells.metric.isin(positive_only), "value"] = np.nan
        if (cells.status.eq("imputed") & ~cells.metric.eq("P-BS")).any():
            raise ValueError("Only Table 1 P-BS allows imputation.")
        if (cells.metric.eq("P-BS") & cells["case"].str.startswith("pos_") & cells.value.isna()).any():
            raise ValueError("RQ1 requires the Table 1 legacy_zero_fill scores.")
    elif cells.status.eq("imputed").any():
        raise ValueError("Main comparisons require preserve scores.")
    return adtm(cells, pool=pool)


def _summarize(normalized: pd.DataFrame, table: str):
    _, pool, metrics, _ = TABLES[table]
    summary = normalized.groupby(["method", "metric"])["adtm"].agg(["mean", "std", "count"])
    summary = summary.reindex(pd.MultiIndex.from_product([pool, metrics], names=["method", "metric"]))
    display = summary.apply(
        lambda row: "—" if not row["count"] else f"{row['mean']:.2f} ± " + (
            f"{row['std']:.2f}" if row["count"] > 1 else "—"
        ), axis=1,
    ).unstack().reindex(index=pool, columns=metrics).rename(index=LABELS)
    if table != "rq1":
        display = display.T
    display.index.name = "Method" if table == "rq1" else "Metric"
    return summary.reset_index(), display, normalized["case"].nunique()


def build_table(data: pd.DataFrame, table: str, *, allow_partial: bool = False):
    """Build a paper table and its full-precision statistics from raw metrics."""
    return _summarize(_normalize(data, table, allow_partial), table)


def report(path: Path, table: str, output: Path | None, holdout: Path | None, *, allow_partial: bool,
           diagnostics: Path | None = None):
    """Write counts and full-precision means alongside a paper-oriented display matrix."""
    data = _read(path)
    if holdout is not None:
        if table == "rq1":
            raise ValueError("RQ1 does not use Holdout.")
        reference = _read(holdout)
        data = pd.concat([data, reference[reference.method == "holdout"]], ignore_index=True)
    normalized = _normalize(data, table, allow_partial)
    summary, display, count = _summarize(normalized, table)
    extras = {}
    if table == "rq1":
        if diagnostics is None and (path.is_dir() or path.name == "raw-metrics.csv"):
            sibling = (path if path.is_dir() else path.parent) / "raw-diagnostics.csv"
            if sibling.is_file():
                diagnostics = sibling
        if diagnostics is not None:
            components = _normalize(_read(diagnostics), table, allow_partial, components=True)
            if set(components["case"]) != set(normalized["case"]):
                raise ValueError("Diagnostic cases must match the raw metrics.")
            normalized = pd.concat([normalized, components], ignore_index=True)
        extras = alignment_tables(normalized, DIAGNOSTICS)
    elif diagnostics is not None:
        raise ValueError("--diagnostics is only used for RQ1.")
    folder = output or ((path if path.is_dir() else path.parent) / "reports")
    folder.mkdir(exist_ok=True, parents=True)
    partial = count != TABLES[table][-1]
    suffix = "-partial" if partial else ""
    name = table + suffix
    _write_table(summary, folder, f"{name}-statistics.csv")
    _write_table(display.reset_index(), folder, f"{name}.csv")
    result = {"table": table, "cases": count, "partial": partial, "output": str(folder / f"{name}.csv")}
    if extras:
        result["support_components"] = diagnostics is not None
        for key, frame in extras.items():
            filename = f"{key}{suffix}.csv"
            _write_table(frame, folder, filename)
            result[key] = str(folder / filename)
    return result
