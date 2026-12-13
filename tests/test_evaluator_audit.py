import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.stats import kendalltau, spearmanr
from threadpoolctl import threadpool_limits

from dmf_dymeg.audits import energy, ranking
from dmf_dymeg.cli import main
from dmf_dymeg.pipeline import experiments

PAPER = Path(__file__).resolve().parents[1] / "experiments" / "paper"
EVALUATOR = PAPER / "08_evaluator_robustness"


def test_ranking_interval_uses_central_95_percent_of_valid_draws():
    # Independent scipy.stats.spearmanr on the five resampled case means.
    frame = pd.DataFrame({
        "case_id": np.repeat(np.arange(5), 5), "method": np.tile(np.arange(5), 5),
        "a": [1, 2, 3, 4, 5, 3, 2, 4, 1, 5, 4, 1, 5, 2, 3, 5, 3, 4, 1, 2, 2, 1, 4, 5, 3],
        "b": [1, 3, 2, 4, 5, 5, 4, 1, 2, 3, 4, 2, 5, 3, 1, 1, 2, 3, 4, 5, 1, 4, 2, 3, 5],
    })
    result = ranking._agreement(frame, cluster="case_id", metrics=["a", "b"], seed=11,
                                repeats=200, statistic="spearman")
    assert result["bootstrap_valid"] == 198
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((-0.6668859288553503, 0.801558701125109))


def _settings():
    settings = experiments.load(EVALUATOR / "settings.yaml")["audit"]["settings"]
    settings["gbdt"].update(max_iter=3, min_samples_leaf=4)
    settings["context"]["permutation_repeats"] = 1
    settings["crossfit"]["folds"] = 2
    settings["energy_test"].update(
        environment_label_permutations=9, deterministic_residual_cap_per_environment=24
    )
    return settings


def _mixed():
    rng = np.random.default_rng(15)
    x = rng.normal(size=80)
    return pd.DataFrame(
        {
            "E": np.repeat([0, 1], 40),
            "x": x,
            "y": 0.4 * x + rng.normal(size=80),
            "target": np.tile(["a", "b"], 40),
        }
    )


def test_energy_scalar_vector_permutation_and_multiplicity():
    a = np.array([[0, 0], [0, 0]])
    b = np.array([[3, 4], [3, 4]])
    assert energy.energy_distance(a, a) == 0
    assert energy.energy_distance(a, b) == 10
    opts = dict(permutations=19, cap_per_group=10, seed=400)
    scalar = energy.permutation_energy_test(np.zeros(32), np.ones(14), **opts)
    assert scalar == (2, 0.05, 10, 10)
    assert scalar == energy.permutation_energy_test(np.zeros((32, 1)), np.ones((14, 1)), **opts)
    calls = energy.benjamini_hochberg(dict(a=0.04, b=0.05, c=0.9, d=np.nan), 0.1)
    assert calls == {"a", "b"}


def test_reference_frozen_and_unseen_target_invalidates_only_affected_slots():
    real = _mixed()
    candidate = real.copy()
    candidate.loc[0, "target"] = "unseen"
    with threadpool_limits(limits=1):
        judge = energy.IndependentEvaluator(real, case_id="fixture", seed=701, settings=_settings())
        assert all("E" not in columns and y not in columns for y, columns in judge.contexts.items())
        scores, slots, cells = judge.evaluate(candidate)
        assert scores["alt_n_slots"] == 2 and scores["alt_invalid_slots"] == 1
        assert scores["alt_ec_gu"] == pytest.approx(1.2831379782818308, rel=0, abs=1e-10)
        assert scores["unseen_target_slots"] == 1
        assert slots.loc[slots.target == "target", "status"].item().startswith("unseen_target_classes:")
        assert len(cells) == 6 and (cells.status == "unseen_target_class").sum() == 1
        assert judge.schema.level_map()["target"] == ("a", "b")
        assert cells.reference_fit_n.eq(26).all() and cells.reference_test_n.eq(14).all()
        again, repeated, other_cells = judge.evaluate(candidate)
        pd.testing.assert_frame_equal(slots, repeated)
        pd.testing.assert_frame_equal(cells, other_cells)
        assert scores["alt_ec_gu"] == again["alt_ec_gu"]
        with pytest.raises(ValueError, match="row counts"):
            judge.evaluate(candidate.iloc[1:])
        with pytest.raises(ValueError, match="ordered columns"):
            judge.evaluate(candidate[candidate.columns[::-1]])


def test_invalid_slots_and_constant_profiles_remain_undefined():
    slot = ("X", 0, 1)
    sig = energy.Signature([slot], {slot: 1.0}, {slot: 0.0}, set(), [], set())
    equal = energy.compare_signatures(sig, sig)
    assert equal["alt_bps"] == pytest.approx(1.0)
    assert np.isnan(equal["alt_profile"])
    sig.invalid_slots.add(slot)
    invalid = energy.compare_signatures(sig, sig)
    assert invalid["alt_n_slots"] == 0 and np.isnan(invalid["alt_bps"])


@pytest.mark.parametrize("statistic,reference", [("spearman", spearmanr), ("kendall", kendalltau)])
def test_vectorized_correlations_include_ties_missing_and_degenerate_cases(statistic, reference):
    x, y = [0, 0, 3, 7, 7], [4, 2, 3, 2, 1]
    values = np.array(
        [list(zip(x, y, strict=True)) + [(np.nan, 2)], [(1, 2)] * 6, [(1, 1), (2, 2)] + [(np.nan, 1)] * 4]
    )
    actual = ranking._correlations(values, statistic)
    assert actual[0] == pytest.approx(reference(x, y).statistic)
    assert np.isnan(actual[1:]).all()


def test_ranking_uses_paired_complete_pools_and_dataset_clusters():
    rows = []
    for dataset in range(4):
        for seed in (11, 22):
            for index, method in enumerate(["a", "b", "c"]):
                if dataset == 3 and method == "a":
                    continue
                rows.append(
                    {
                        "domain": "rme",
                        "case_id": f"{dataset}_{seed}",
                        "dataset_id": str(dataset),
                        "shift_mode": "real_multi_environment",
                        "method": method,
                        "P-EF": index,
                        "P-BS": index,
                        "P-PC": np.nan,
                        "alt_ec_gu": -index,
                        "alt_bps": index,
                        "alt_profile": np.nan,
                    }
                )
    config = {"seed": 17, "bootstrap_repeats": 30, "pools": {"test": ["a", "b", "c"]}}
    reports = ranking._pool_reports(pd.DataFrame(rows), config)
    agreement = reports["ranking-agreement.csv"]
    assert len(agreement) == 6 and agreement.n_clusters.eq(3).all() and agreement.n_cases.eq(6).all()
    assert agreement.loc[agreement.axis == "environment_wise", "estimate"].eq(-1).all()
    assert agreement.loc[agreement.axis == "shift_profile", "estimate"].isna().all()
    assert reports["pool-coverage.csv"].observed_cases.item() == 8


def test_formal_evaluator_sources_and_diagnostic_budget(tmp_path):
    cms = experiments.load(EVALUATOR / "cms.yaml")
    preview = experiments.plan(cms, {}, data_root=tmp_path)
    assert preview["units"] == 153 * 15 and preview["sampling_runs"] == 0
    assert not preview["ready"] and "--source table1=" in preview["methods"]["great"]
    assert "--source cms=" in preview["methods"]["dymeg"]
    subset = experiments.plan(cms, {}, pool="diagnostic_8", selected=["noshift_er_s11"])
    assert subset["units"] == 8 and set(subset["sources"].values()) == {"table1"}
    with pytest.raises(ValueError, match="declared evaluator pools"):
        experiments.plan(cms, {}, pool="undeclared")
    rme = experiments.load(EVALUATOR / "rme.yaml")
    preview = experiments.plan(rme, {}, data_root=tmp_path)
    assert preview["units"] == 60 and len(preview["missing_data"]) == 15
    assert not list(tmp_path.iterdir())
    table1 = cms["audit"]["sources"]["table1"]["protocol"]
    case = experiments._cases(table1)[0]
    data = experiments._load_case(table1, case, tmp_path, False)
    oracle, _ = experiments._scoring_setup(table1, case, table1["methods"]["oracle"], "oracle", data)
    great, _ = experiments._scoring_setup(table1, case, table1["methods"]["great"], "great", data)
    assert oracle["runtime"]["utility_estimators"] == 60 and great["runtime"]["utility_estimators"] == 30


def test_cli_rescores_without_generation_and_rejects_damaged_inputs(tmp_path, monkeypatch):
    folder = tmp_path / "splits/rme/Example/11"
    folder.mkdir(parents=True)
    for split in ("train", "valid", "test"):
        _mixed().to_csv(folder / f"{split}.csv", index=False)
    methods = ["resample", "other", "holdout"]
    generation = {
        "name": "fixture",
        "format": "paper",
        "dataset": "rme",
        "cases": [dict(case_id="example", dataset_name="Example", task="classification", n_envs=2, seed=11)],
        "methods": {
            "resample": {"adapter": "train_resample"},
            "other": {"adapter": "train_resample", "seed": 22},
            "holdout": {"adapter": "holdout"},
        },
        "method_pool": methods,
        "evaluation": {"practical": {"rf_estimators": 3, "k_fold": 2, "b_perm": 5}},
    }
    (tmp_path / "source.yaml").write_text(yaml.safe_dump(generation))
    protocol = tmp_path / "audit.yaml"
    audit = dict(
        kind="evaluator",
        sources={"rme": {"protocol": "source.yaml"}},
        pools={"test": methods},
        settings=_settings(),
        seed=101,
        bootstrap_repeats=8,
        largest_changes=3,
    )
    protocol.write_text(yaml.safe_dump({"name": "audit", "format": "paper", "audit": audit}))
    output = tmp_path / "audit"
    source = tmp_path / "generation"
    assert experiments.run(generation, {}, source, data_root=tmp_path)["completed"] == 3
    monkeypatch.setattr(experiments, "_generate", lambda *a: pytest.fail("generator invoked"))
    args = [
        "run",
        str(protocol),
        "--source",
        f"rme={source}",
        "--data-root",
        str(tmp_path),
        "--output",
        str(output),
    ]
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    with monkeypatch.context() as guarded:

        def fail_once(*args):
            raise RuntimeError("injected failure")

        guarded.setattr(energy.IndependentEvaluator, "evaluate", fail_once)
        assert main([*args, "--method", "holdout"]) == 1
    failure = output / "example/failures/holdout.json"
    assert "injected failure" in failure.read_text() and not (output / "example/holdout").exists()
    assert main([*args, "--method", "holdout"]) == 0
    assert not failure.exists()
    assert not json.loads((output / "audit.json").read_text())["complete_matrix"]
    assert pd.read_csv(output / "ranking-agreement.csv").empty
    assert main([*args, "--pool", "test"]) == 0
    assert json.loads((output / "audit.json").read_text())["complete_matrix"]
    assert len(pd.read_csv(output / "method-ranks.csv")) == 3 * 3 * 2
    assert not (output / "adtm.csv").exists()
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in original.items())
    monkeypatch.setattr(energy.IndependentEvaluator, "evaluate", lambda *a: pytest.fail("should reuse"))
    assert main(args) == 0
    spec = experiments.load(protocol)
    with pytest.raises(ValueError, match="non-overlapping"):
        experiments.run(spec, {}, source / "audit", sources={"rme": source}, data_root=tmp_path)
    path = source / "example/holdout/metrics.json"
    backup = path.read_bytes()
    content = json.loads(backup)
    content["metrics"]["0"]["P-EF"]["value"] = 12
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="source metrics"):
        experiments.run(spec, {}, output, sources={"rme": source}, data_root=tmp_path)
    path.write_bytes(backup)
    path.with_name("synthetic.csv").write_text("changed")
    with pytest.raises(ValueError, match="synthetic.csv has changed"):
        experiments.run(spec, {}, output, sources={"rme": source}, data_root=tmp_path)
