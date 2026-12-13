"""RQ1 and RQ2 agreement across methods, after case-wise normalization."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

AXIS_PAIRS = (("O-EF", "P-EF"), ("O-BS", "P-BS"), ("O-PC", "P-PC"))
SUPPORT_PAIRS = (("PMSR", "Recall"), ("Oracle Specificity", "Practical Specificity"))
COMPONENTS = tuple(metric for pair in SUPPORT_PAIRS for metric in pair)


def pair_stats(means: pd.DataFrame, x: str, y: str) -> dict:
    """Count a pair only if both metrics order the two methods strictly."""
    values = means[[x, y]].dropna().to_numpy()
    agree = total = 0
    for (a, b), (c, d) in combinations(values, 2):
        if a != c and b != d:
            total += 1
            agree += int((a < c) == (b < d))
    result = {
        "oracle": x, "comparison": y, "n_variants": len(values),
        "concordant_pairs": agree, "total_pairs": total,
        "concordance": agree / total if total else np.nan,
    }
    if not total:
        reason = "insufficient_methods" if len(values) < 2 else "constant_metric"
        return dict(result, spearman=np.nan, pearson=np.nan, kendall=np.nan, reason=reason)
    a, b = values.T
    return dict(result, spearman=spearmanr(a, b).statistic, pearson=pearsonr(a, b).statistic,
                kendall=kendalltau(a, b, variant="b").statistic, reason="")


def alignment_tables(normalized: pd.DataFrame, regimes: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Use one normalization pool, then restrict methods for the subset comparisons."""
    means = normalized.groupby(["method", "metric"])[["value", "adtm"]].mean().unstack("metric")
    raw, scaled = means["value"], means["adtm"]
    groups = {"all14": scaled, "regimes": scaled.loc[list(regimes)], "baselines": scaled.drop(list(regimes))}
    pairs = AXIS_PAIRS + (SUPPORT_PAIRS if "PMSR" in scaled else ())
    rq1, aggregation = [], []
    for x, y in pairs:
        for name, subset in groups.items():
            rq1.append({"subset": name, **pair_stats(subset, x, y)})
        comparison = {"oracle": x, "comparison": y}
        for name, table in [("raw", raw), ("adtm", scaled)]:
            stats = pair_stats(table, x, y)
            for field in ("n_variants", "spearman", "pearson", "reason"):
                comparison[f"{name}_{field}"] = stats[field]
        aggregation.append(comparison)
    rq2 = [pair_stats(scaled, x, "Global Utility") for x, _ in AXIS_PAIRS]
    return {"rq1-alignment": pd.DataFrame(rq1), "rq1-aggregation": pd.DataFrame(aggregation),
            "rq2-alignment": pd.DataFrame(rq2)}
