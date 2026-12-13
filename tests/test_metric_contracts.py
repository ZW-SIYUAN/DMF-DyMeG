"""Small, CPU-only examples for the metric definitions and their boundary cases."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from dmf_dymeg import adtm
from dmf_dymeg.dmf.signature import Signature, _bh_reject, signature_scores
from dmf_dymeg.dmf.structural import (
    environment_conditioned_global_utility,
    local_markov_ci_score,
    metric_runtime,
)
from dmf_dymeg.dmf.utility import mixed_type_utility
from dmf_dymeg.pipeline.alignment import alignment_tables
from dmf_dymeg.pipeline.metrics import privacy


def _classification_table(period, rows):
    i = np.arange(2 * rows)
    x = i % 2
    return pd.DataFrame({"E": i // rows, "X0": np.where(x, "hot", "cold"), "X1": x ^ (i % period == 0)})


@pytest.mark.parametrize(("external", "expected"), [
    (False, 0.11728162650589102),
    (True, 0.17647058823508652),
])
def test_classification_utility_on_shared_test_rows(external, expected):
    # Original RME predictor and balanced-accuracy ratios for four environment/target cells.
    # The external case uses the same predictor with the supplied train/test partition.
    reference = _classification_table(5, 80)
    candidate = _classification_table(3, 80)
    candidate["X1"] = 1 - candidate["X1"]
    holdout = _classification_table(7, 40) if external else None
    score = mixed_type_utility(reference, candidate, environment="E", holdout=holdout, seed=11)
    assert score == pytest.approx(expected, abs=1e-12, rel=0)


def test_ec_gu_caps_each_regression_ratio():
    # Both targets are identical. Only the candidate has seen both levels at fit time.
    x = np.zeros(80, dtype=int)
    _, test = train_test_split(np.arange(len(x)), test_size=0.35, random_state=11)
    x[test] = 1
    y = np.arange(len(x)) % 2
    reference = pd.DataFrame({"E": 0, "X0": x, "X1": x})
    candidate = pd.DataFrame({"E": 0, "X0": y, "X1": y})
    with metric_runtime({"n_jobs": 1, "utility_estimators": 12}):
        assert environment_conditioned_global_utility(reference, candidate, seed=11)["ec_gu"] == 2.0


def test_oef_empty_families_get_full_credit():
    data = pd.DataFrame({"E": 0, "X0": [0, 1] * 20})
    scores = local_markov_ci_score(data, np.zeros((1, 1), dtype=int))
    assert scores["n_independence_tests"] == scores["n_dependence_tests"] == 0
    assert scores["ci_independence_score"] == scores["ci_dependence_score"] == 1.0
    assert scores["dgc_within"] == 1.0


def test_all14_alignment_averages_case_normalized_values():
    # The large case dominates raw means. After scaling, the two reversed cases
    # count equally with it, giving x and (x**2 + 2*(1-x))/3 for the two axes.
    pool = tuple(f"model_{i}" for i in range(14))
    rows = []
    for i, method in enumerate(pool):
        x = i / 13
        for case, y in enumerate((x**2, (1 - x) / 8, (1 - x) / 8)):
            for metric in ("O-EF", "P-EF", "O-BS", "P-BS", "O-PC", "P-PC", "Global Utility"):
                rows.append((case, method, metric, y if metric == "P-BS" else x))
    table = pd.DataFrame(rows, columns=["case", "method", "metric", "value"])
    reports = alignment_tables(adtm(table, pool=pool), pool[:8])
    all14 = reports["rq1-alignment"].set_index(["oracle", "subset"]).loc[("O-BS", "all14")]
    assert all14["n_variants"] == 14
    assert all14["spearman"] == pytest.approx(-1)
    assert all14["pearson"] == pytest.approx(-0.9641540122283004, abs=1e-12, rel=0)
    assert reports["rq1-aggregation"].set_index("oracle").loc["O-BS", "raw_pearson"] > 0


def test_dcr_uses_median_when_a_minority_are_outliers():
    reference = pd.DataFrame({"x": [0., 1., 2., 3., 4.]})
    sample = pd.DataFrame({"x": [0., 1., 2., 2.5, 3.5]})
    # Nearest distances are 0, 0, 0, 1/8, 1/8. Only the median is zero.
    scores = privacy(reference, sample, regime="srt", case_id="copies", target=None, task="regression")
    assert scores["DCR Score"].value == 0.0


def test_empty_reference_counts_false_positives_and_ranks_the_strongest_slot():
    slots = [(i, 0, 1) for i in range(4)]
    profile = dict(zip(slots, (1., 0., 3., 2.), strict=True))
    reference = Signature(slots, set(), profile, {}, {})
    generated = Signature(slots, {slots[2]}, profile, {}, {})
    support = signature_scores(reference, generated)
    assert support["syn_shift_density"] == 0.25
    assert support["spec_prac"] == 1 - support["syn_shift_density"]
    assert support["topk_overlap"] == 1.0


def test_bh_includes_exact_cutoff():
    # The smallest p-value equals q/2. The second one is above q.
    assert _bh_reject(np.array([0.50, 0.05]), 0.10).tolist() == [False, True]


def test_adtm_tiny_span_boundary():
    rows = [(case, model, "P-BS", value) for case, span in enumerate((1e-12, 2e-12))
            for model, value in (("a", 0.0), ("b", span))]
    cells = pd.DataFrame(rows, columns=["case", "method", "metric", "value"])
    values = adtm(cells, pool=["a", "b"])["adtm"]
    assert values.iloc[:2].isna().all()
    assert values.iloc[2:].tolist() == [0.0, 1.0]
