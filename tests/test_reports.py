import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg.cli import main
from dmf_dymeg.pipeline import experiments as exp
from dmf_dymeg.pipeline.alignment import COMPONENTS, pair_stats
from dmf_dymeg.pipeline.report import TABLES, build_table

ROOT = Path(__file__).resolve().parents[1] / "experiments/paper/02_generation_benchmark"


@pytest.mark.parametrize(("file", "key"), [
    ("methods.yaml", "cases"), ("08_evaluator_robustness/settings.yaml", "name"),
])
def test_referenced_yaml_has_actionable_error(file, key, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", str(ROOT.parent / file), "--dry-run"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and Path(file).name in captured.err and key in captured.err
    assert main(["run", str(ROOT / "cms_table.yaml"), "--method", "holdout", "--dry-run"]) == 0


@pytest.mark.parametrize("table", ["rq1", "rq3", "rq4"])
def test_table_has_complete_pools_and_correct_case_selection(table, tmp_path, capsys):
    regime, pool, metrics, _ = TABLES[table]
    ids = ["pos_a", "pos_b", "noshift_c"] if regime == "cms" else ["test_seed11", "test_seed22"]
    data = pd.DataFrame([
        dict(case=case, regime=regime, batch=0, metric=metric, value=i * scale, method=method, status="ok")
        for scale, case in enumerate(ids, start=1) for i, method in enumerate(pool) for metric in metrics
    ])
    data.to_csv(tmp_path / "raw-metrics.csv", index=False)
    args = ["report", str(tmp_path), "--table", table]
    with pytest.raises(SystemExit):
        main(args)
    assert main([*args, "--allow-partial"]) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["partial"] and response["cases"] == (3 if table == "rq1" else 2)
    if table == "rq1":
        assert not response["support_components"]
        assert len(pd.read_csv(response["rq1-alignment"])) == 9
        assert len(pd.read_csv(response["rq1-aggregation"])) == 3
        assert len(pd.read_csv(response["rq2-alignment"])) == 3
    matrix = pd.read_csv(response["output"], index_col=0)
    assert matrix.shape == {"rq1": (14, 9), "rq3": (6, 5), "rq4": (3, 5)}[table]
    stats = pd.read_csv(tmp_path / f"reports/{table}-partial-statistics.csv")
    assert set(stats.loc[stats.metric == "P-BS", "count"]) == {2}
    assert stats.loc[stats.method == pool[-1], "mean"].eq(1).all()
    assert stats.loc[stats.method == pool[0], "mean"].eq(0).all()
    with pytest.raises(ValueError, match="Incomplete"):
        build_table(data.iloc[1:], table, allow_partial=True)
    with pytest.raises(ValueError, match="Duplicate"):
        build_table(pd.concat([data, data.iloc[:1]]), table, allow_partial=True)
    if table != "rq1":
        separate = tmp_path / "holdout.csv"
        data[data.method == "holdout"].to_csv(separate, index=False)
        data[data.method != "holdout"].to_csv(tmp_path / "raw-metrics.csv", index=False)
        assert main([*args, "--allow-partial", "--holdout", str(separate)]) == 0
        pd.testing.assert_frame_equal(matrix, pd.read_csv(response["output"], index_col=0))


@pytest.mark.parametrize(("regime", "units"), [("cms", 765), ("rme", 75)])
def test_holdout_table_preserves_generator_offsets(regime, units):
    original = exp.load(ROOT / f"{regime}.yaml")
    protocol = exp.load(ROOT / f"{regime}_table.yaml")
    assert exp.plan(protocol, {})["units"] == units
    cases = exp._cases(protocol)
    for method in original["method_pool"]:
        assert exp._signature_index(protocol, cases[-1], method, cases) == exp._signature_index(
            original, cases[-1], method, cases
        )
    first = cases[0]
    settings = exp._method_spec(protocol, first, "holdout")
    setup, _ = exp._scoring_setup(protocol, first, settings, "holdout", type("Dummy", (), {"train": None})())
    if regime == "cms":
        assert setup["runtime"]["utility_estimators"] == 60
        assert setup["structural_seed"] == 11 + 100_003 + 2018 + 41
        assert settings["sample_offset"] == 1_000_031
        assert setup["synthetic_seed_offset"] == 20_006
    else:
        assert setup["synthetic_seed_offset"] - setup["reference_seed_offset"] == 10_000


def test_pair_statistics_exclude_ties_and_explain_undefined_results():
    data = pd.DataFrame({"a": [1, 2, 2, 3, 4], "b": [1, 3, 2, 2, np.nan]})
    result = pair_stats(data, "a", "b")
    assert result["n_variants"] == 4
    assert (result["concordant_pairs"], result["total_pairs"], result["concordance"]) == (3, 4, 0.75)
    assert result["kendall"] == pytest.approx(0.4)
    assert result["spearman"] == pytest.approx(0.5)
    assert result["pearson"] == pytest.approx(0.5)
    for part, reason in [(data.iloc[:1], "insufficient_methods"), (data.assign(b=1), "constant_metric")]:
        result = pair_stats(part, "a", "b")
        assert result["reason"] == reason
        assert all(pd.isna(result[name]) for name in ("spearman", "pearson", "kendall", "concordance"))


def test_rq1_components_masks_full_pool_normalization_and_sample_sd(tmp_path, capsys):
    _, pool, metrics, _ = TABLES["rq1"]
    rows = []
    for case in ("pos_a", "pos_b", "noshift_c"):
        for i, method in enumerate(pool):
            for metric in (*metrics, *COMPONENTS):
                value = i
                if case == "pos_b" and metric == "P-BS":
                    value = 13 - i
                if case == "noshift_c" and metric in ("Recall", "Practical Specificity", "Global Utility"):
                    value = (13 - i) * 100
                if case == "pos_b" and metric == "Practical Specificity":
                    value = (13 - i) * 20
                rows.append(dict(case=case, regime="cms", batch=0, method=method, metric=metric,
                                 value=value, status="ok"))
    data = pd.DataFrame(rows)
    raw = data[data.metric.isin(metrics)]
    diag = data[data.metric.isin(COMPONENTS)]
    raw.to_csv(tmp_path / "raw-metrics.csv", index=False)
    path = tmp_path / "raw-diagnostics.csv"
    diag.to_csv(path, index=False)
    args = ["report", str(tmp_path), "--table", "rq1", "--allow-partial"]
    assert main(args) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["support_components"]
    assert all(response[name].endswith("-partial.csv") for name in (
        "rq1-alignment", "rq1-aggregation", "rq2-alignment"
    ))
    stats = pd.read_csv(tmp_path / "reports/rq1-partial-statistics.csv").set_index(["method", "metric"])
    result = stats.loc[("oracle", "P-BS")]
    assert (result["count"], result["mean"]) == (2, 0.5)
    assert result["std"] == pytest.approx(2 ** -0.5)
    alignment = pd.read_csv(response["rq1-alignment"]).set_index(["oracle", "subset"])
    assert len(alignment) == 15
    for group, n in [("all14", 14), ("regimes", 8), ("baselines", 6)]:
        assert alignment.loc[("PMSR", group), "spearman"] == pytest.approx(1)
        assert alignment.loc[("Oracle Specificity", group), "spearman"] == pytest.approx(-1)
        assert alignment.loc[("O-EF", group), "n_variants"] == n
    assert pd.read_csv(response["rq2-alignment"]).spearman.iloc[0] == pytest.approx(1)
    assert len(pd.read_csv(response["rq1-aggregation"])) == 5
    for bad in (diag.iloc[1:], pd.concat([diag, diag.iloc[:1]]), diag.assign(status="unknown"),
                diag.replace({"case": {"pos_a": "pos_other"}})):
        bad.to_csv(path, index=False)
        with pytest.raises(SystemExit):
            main(args)
