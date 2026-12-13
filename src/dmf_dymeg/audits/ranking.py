"""Method ranks and cluster uncertainty for the independent evaluator."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .energy import stable_seed

# The first score is available exclusively on controlled SCMs.
AXES = {
    "environment_wise": ("O-EF", "P-EF", "alt_ec_gu"),
    "shift_support": ("O-BS", "P-BS", "alt_bps"),
    "shift_profile": ("O-PC", "P-PC", "alt_profile"),
}
AGREEMENT = [
    "domain",
    "pool",
    "axis",
    "comparison_kind",
    "target_metric",
    "alternative_metric",
    "rank_statistic",
    "estimate",
    "ci_low",
    "ci_high",
    "n_variants",
    "n_cases",
    "cluster_unit",
    "n_clusters",
    "bootstrap_valid",
]
RANKS = [
    "domain",
    "pool",
    "axis",
    "metric_family",
    "metric",
    "method",
    "mean",
    "rank",
    "n_cases",
    "valid_cases",
]
CHANGES = [
    "domain",
    "axis",
    "case_id",
    "method",
    "canonical_value",
    "alternative_value",
    "canonical_rank",
    "alternative_rank",
    "absolute_rank_change",
]


def _correlations(means: np.ndarray, statistic: str) -> np.ndarray:
    """Row-wise Spearman or Kendall tau-b on paired method means, including ties."""
    common = np.isfinite(means).all(axis=-1)
    paired = np.where(common[..., None], means, np.nan)
    if statistic == "spearman":
        ranks = rankdata(paired, axis=1, method="average", nan_policy="omit")
        centered = ranks - (1 + common.sum(axis=1))[:, None, None] / 2
    elif statistic == "kendall":
        left, right = np.triu_indices(means.shape[1], 1)
        centered = np.sign(paired[:, left] - paired[:, right])
    else:
        raise ValueError(f"Unsupported rank statistic {statistic!r}.")
    x, y = np.nan_to_num(centered).transpose(2, 0, 1)
    norm = np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))
    return np.divide(
        (x * y).sum(axis=1),
        norm,
        out=np.full(len(means), np.nan),
        where=(norm > 0) & (common.sum(axis=1) >= 3),
    )


def _agreement(
    part: pd.DataFrame,
    *,
    cluster: str,
    metrics: list[str],
    seed: int,
    repeats: int,
    statistic: str,
) -> dict:
    """Sample whole cases or datasets, keeping their seeds and methods together."""
    pairs = part.groupby([cluster, "method"], sort=True)[metrics]
    variants = part.method.nunique()
    totals = pairs.sum().to_numpy().reshape(-1, variants, 2)
    counts = pairs.count().to_numpy().reshape(-1, variants, 2)
    n = len(totals)
    # Identical cluster draws to sampling the sorted cluster labels with replacement.
    weights = np.ones((1 + (repeats if n >= 3 else 0), n), dtype=int)
    if n >= 3:
        indices = np.random.default_rng(seed).integers(n, size=(repeats, n))
        weights[1:] = 0
        np.add.at(weights[1:], (np.arange(repeats)[:, None], indices), 1)
    sums = np.einsum("bc,cmi->bmi", weights, totals)
    sizes = np.einsum("bc,cmi->bmi", weights, counts)
    means = np.divide(sums, sizes, out=np.full_like(sums, np.nan, dtype=float), where=sizes > 0)
    results = _correlations(means, statistic)
    draws = results[1:][np.isfinite(results[1:])]
    low, high = np.quantile(draws, [0.025, 0.975]) if len(draws) else (math.nan, math.nan)
    return {
        "estimate": results[0],
        "ci_low": low,
        "ci_high": high,
        "bootstrap_valid": len(draws),
        "n_variants": int(np.isfinite(means[0]).all(axis=1).sum()),
        "n_cases": part.case_id.nunique(),
        "cluster_unit": cluster,
        "n_clusters": n,
    }


def _pool_reports(frame: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    domain = frame.domain.iloc[0]
    cms = domain == "cms"
    cluster = "case_id" if cms else "dataset_id"
    eligible = frame[frame.shift_mode != "no_shift"]
    agreement, ranks, coverage = [], [], []
    for pool, methods in config["pools"].items():
        selected = eligible[eligible.method.isin(methods)]
        sizes = selected.groupby("case_id").method.transform("size")
        matched = selected[sizes == len(methods)]
        coverage.append(
            {
                "domain": domain,
                "pool": pool,
                "methods": len(methods),
                "observed_cases": selected.case_id.nunique(),
                "matched_cases": matched.case_id.nunique(),
            }
        )
        if matched.empty:
            continue
        for axis, (oracle, canonical, alternative) in AXES.items():
            for family, metric in (("canonical", canonical), ("alternative", alternative)):
                grouped = matched.groupby("method")[metric]
                scores = grouped.mean()
                rank = scores.rank(ascending=False, method="average")
                valid = grouped.count()
                for method in scores.index:
                    ranks.append(
                        {
                            "domain": domain,
                            "pool": pool,
                            "axis": axis,
                            "metric_family": family,
                            "metric": metric,
                            "method": method,
                            "mean": scores[method],
                            "rank": rank[method],
                            "n_cases": matched.case_id.nunique(),
                            "valid_cases": valid[method],
                        }
                    )
            comparisons = {"canonical_practical_stability": canonical}
            if cms:
                comparisons["oracle_alignment"] = oracle
            for kind, target in comparisons.items():
                for statistic in ("spearman", "kendall"):
                    stream = (pool, axis, kind, statistic) if cms else ("rme", axis, statistic)
                    stats = _agreement(
                        matched,
                        cluster=cluster,
                        metrics=[target, alternative],
                        statistic=statistic,
                        seed=stable_seed(config["seed"], *stream),
                        repeats=config["bootstrap_repeats"],
                    )
                    agreement.append(
                        {
                            "domain": domain,
                            "pool": pool,
                            "axis": axis,
                            "comparison_kind": kind,
                            "target_metric": target,
                            "alternative_metric": alternative,
                            "rank_statistic": statistic,
                            **stats,
                        }
                    )
    return {
        "pool-coverage.csv": pd.DataFrame(coverage),
        "ranking-agreement.csv": pd.DataFrame(agreement, columns=AGREEMENT),
        "method-ranks.csv": pd.DataFrame(ranks, columns=RANKS),
    }


def _rank_changes(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    # The original failure analysis compares all candidates within each case.
    complete = frame[frame.shift_mode != "no_shift"]
    changes = []
    for axis, (_, canonical, alternative) in AXES.items():
        paired = complete.dropna(subset=[canonical, alternative])
        ranked = paired.groupby("case_id")[[canonical, alternative]].rank(ascending=False, method="average")
        rows = paired[["domain", "case_id", "method"]].assign(
            axis=axis,
            canonical_value=paired[canonical],
            alternative_value=paired[alternative],
            canonical_rank=ranked[canonical],
            alternative_rank=ranked[alternative],
            absolute_rank_change=(ranked[canonical] - ranked[alternative]).abs(),
        )
        changes.append(rows.nlargest(limit, "absolute_rank_change"))
    return pd.concat(changes, ignore_index=True)[CHANGES]


def reports(frame: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Aggregate raw scores. Keep the alternative family out of canonical ADTM."""
    if frame.duplicated(["case_id", "method"]).any() or frame.domain.nunique() != 1:
        raise ValueError("Each evaluator report needs unique case-method pairs from one regime.")
    frame = frame.copy()
    for axis in AXES.values():
        for metric in axis:
            if metric in frame:
                frame[metric] = pd.to_numeric(frame[metric], errors="raise").astype(float)
    frame["empty_reference"] = frame.alt_reference_density == 0
    frame["all_reference"] = frame.alt_reference_density == 1
    validity = frame.groupby("method", as_index=False).agg(
        cases=("case_id", "size"),
        valid_alt_ec_gu=("alt_ec_gu", "count"),
        valid_alt_bps=("alt_bps", "count"),
        valid_alt_profile=("alt_profile", "count"),
        empty_reference_signature=("empty_reference", "sum"),
        all_reference_signature=("all_reference", "sum"),
        invalid_slots=("alt_invalid_slots", "sum"),
        unseen_target_slots=("unseen_target_slots", "sum"),
        invalid_utility_cells=("invalid_utility_cells", "sum"),
    )
    rows = []
    for (mode, method), part in frame.groupby(["shift_mode", "method"]):
        row = {"shift_mode": mode, "method": method, "n_cases": len(part)}
        for key in (
            "alt_reference_density",
            "alt_candidate_density",
            "alt_recall",
            "alt_specificity",
            "alt_bps",
            "alt_profile",
            "alt_ec_gu",
            "alt_invalid_slots",
        ):
            row[key + "_mean"] = part[key].mean()
            row[key + "_std"] = part[key].std()
            row[key + "_valid"] = part[key].count()
        if mode == "no_shift":
            row["candidate_call_fpr_mean"] = row["alt_candidate_density_mean"]
        rows.append(row)
    size = frame.groupby("case_id").method.transform("size")
    expected = len(set().union(*config["pools"].values()))
    return {
        "case-metrics.csv": frame,
        "validity.csv": validity,
        "support.csv": pd.DataFrame(rows),
        "largest-rank-changes.csv": _rank_changes(frame[size == expected], config["largest_changes"]),
        **_pool_reports(frame, config),
    }
