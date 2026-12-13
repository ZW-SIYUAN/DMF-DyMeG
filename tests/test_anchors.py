"""Small numerical and protocol fixtures. No external data, models or experiment outputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg.audits import energy
from dmf_dymeg.data.real import RealData
from dmf_dymeg.data.scm import sample_from_case
from dmf_dymeg.dymeg.gates import _mmd_threshold_from_base
from dmf_dymeg.dymeg.prompts import adapter_route_texts, local_prompt
from dmf_dymeg.pipeline import experiments as exp
from dmf_dymeg.pipeline import metrics

PAPER = Path(__file__).resolve().parents[1] / "experiments/paper"


def test_holdout_numbering_draws_and_signature_offsets(tmp_path):
    spec = exp.load(PAPER / "02_generation_benchmark/cms_table.yaml")
    cases = exp._cases(spec)
    positives = [c for c in cases if c["shift_count"]]
    assert len(positives) == 144
    assert [exp._formal_case_index(c) for c in positives] == list(range(1, 145))
    assert cases[71] == positives[71] and cases[81] == positives[72]
    assert all(not c["shift_count"] for c in cases[72:81])
    plan = exp.plan(spec, {}, selected=[positives[72]["case_id"]])
    assert plan["cases"][0]["method_seeds"] == {
        "holdout": 11, "great": 73001239, "paft": 73001239, "grade": 73001239, "dymeg": 101023
    }
    for index, seed, offset in (
        (1, 102073, 20006), (41, 4102193, 20014), (72, 7202286, 20010),
        (73, 7302289, 20012), (104, 10402382, 20002), (144, 14402502, 20016),
    ):
        case = dict(positives[index - 1], samples_per_env=20, generation_samples_per_env=15)
        data = exp._load_case(spec, case, tmp_path, False)
        options = exp._method_spec(spec, case, "holdout")
        cfg, reference = exp._scoring_setup(spec, case, options, "holdout", data)
        assert (cfg["structural_seed"], cfg["synthetic_seed_offset"]) == (seed, offset)
        assert cfg["signature_source"] == "paper_csv"
        assert reference is data.train
        batches, _ = exp._generate(data, case, options, case["seed"], [], {}, None, "holdout", tmp_path)
        expected = sample_from_case(data.oracle, samples_per_env=15, seed=case["seed"] + 1_000_031)
        pd.testing.assert_frame_equal(batches[0], expected, check_exact=True)
        generator = exp._method_spec(spec, case, "great")
        assert exp._seed(spec, case, "great", generator) == 11 + 1_000_003 * index + 1009
        setup, _ = exp._scoring_setup(spec, case, generator, "great", data)
        assert setup.get("signature_source", "memory") == "memory"


def test_protocol_seed_schedules_and_sorted_method_position(tmp_path):
    appendix = exp.load(PAPER / "06_direct_adaptation/cms.yaml")
    plan = exp.plan(appendix, {})
    assert plan["cases"][0]["method_seeds"] == {
        "great_pooled": 1391551030, "great_sep": 1222789679, "tabddpm_env": 1573361466,
        "radialgan": 405382003, "great": 73001239, "paft": 73001239, "grade": 73001239, "dymeg": 101023,
    }
    rme = exp.load(PAPER / "02_generation_benchmark/rme.yaml")
    cases = exp._cases(rme)
    assert exp.plan(rme, {})["cases"][0]["method_seeds"] == {
        "dymeg": 1020, "great": 2029, "paft": 3038, "grade": 4047
    }
    assert [exp._signature_index(rme, cases[0], m, cases) for m in ("dymeg", "great", "paft", "grade")] == [
        45, 47, 48, 49
    ]
    table = exp.load(PAPER / "01_metric_validation/table1.yaml")
    first = dict(exp._cases(table)[0], samples_per_env=24, generation_samples_per_env=15)
    data = exp._load_case(table, first, tmp_path, False)
    method = "dense_shift_corruption"
    settings = exp._method_spec(table, first, method)
    cfg, ref = exp._scoring_setup(table, first, settings, method, data)
    assert (cfg["structural_seed"], cfg["reference_seed_offset"], cfg["synthetic_seed_offset"]) == (
        311, 10001, 20103
    )
    assert cfg.get("signature_source", "memory") == "memory"
    pd.testing.assert_frame_equal(ref, sample_from_case(data.oracle, samples_per_env=15, seed=112), check_exact=True)
    case = {"seed": 11, "execution_seed": 22}
    assert exp._data_seed(case) == 11
    assert exp._seed({}, case, "custom", {"seed_offset": 7}) == 29
    assert exp._seed({}, case, "custom", {"seed": 9, "seed_offset": 7}) == 9


def test_gate_threshold_and_exact_training_and_decoding_strings():
    threshold = _mmd_threshold_from_base(
        np.linspace(-2, 2, 48), rng=np.random.default_rng(13), gamma=0.75,
        max_samples=36, n_splits=17, quantile=0.9, multiplier=1.25,
    )
    assert threshold == pytest.approx(0.1943125928947839, abs=1e-12, rel=0)
    values = {"X0": 12.34567, "X1": -0.00001}
    table = pd.DataFrame([{**values, "E": 1}])
    kwargs = dict(adjacency=np.array([[0, 1], [0, 0]]), gates=np.array([[0, 0], [0, 1]]), precision=4)
    shared, shifted = adapter_route_texts(table, **kwargs)
    assert shared == ["target X0, parents none, value = 12.3457"]
    assert shifted == ["E is 1, target X1, parents X0 is 12.3457, value = 0"]
    prefix = local_prompt(values, **kwargs, node=1, env=1, conditioning="adapter_shifted", include_value=False)
    assert shifted == [prefix + " 0"]
    for env, gate in [(0, "gate X1 shared"), (1, "E is 1, gate X1 shifted")]:
        prompt = local_prompt(values, **kwargs, node=1, env=env, conditioning="mechanism_gate", include_value=False)
        assert prompt == gate + ", target X1, parents X0 is 12.3457, value ="


def test_privacy_cap_copying_and_shape_trend():
    train = pd.DataFrame({"x": [0., 1., 2., 3., 4., 5.], "city": ["a", "b"] * 3})
    sample = pd.DataFrame({"x": [0., 1., 5.5, 5.6, 6., 6.1], "city": ["a", "b", "b", "a", "b", "b"]})
    config = dict(regime="srt", case_id="fixture", target=None, task="regression")
    scores = metrics.privacy(train, sample, **config)
    assert scores["Authenticity"].value == pytest.approx(1 / 6)
    assert scores["DCR Score"].value == 1
    assert all(score.value == 0 for score in metrics.privacy(train, train, **config).values())
    quality = metrics.shape_trend(train, sample)
    assert quality["Shape"].value == pytest.approx(7 / 12)
    assert quality["Trend"].value == pytest.approx(0.9393653431395736)


def test_rme_conversion_requires_both_columns_at_98_percent():
    train = pd.DataFrame({"E": [0, 1] * 25, "x": ["10", "20"] * 25})
    sample = train.copy()
    sample.loc[0, "x"] = "missing"
    a, b = metrics._real_signature_tables(train, sample)
    assert a.x.iloc[0] == 10 and b.x.iloc[0] == 15
    sample.loc[1, "x"] = "missing"
    for left, right in [(train, sample), (sample, train)]:
        a, b = metrics._real_signature_tables(left, right)
        assert {a.x.iloc[0], b.x.iloc[0]} == {0, 2}


def test_srt_random_subset_and_target_utility():
    rng = np.random.default_rng(17)

    def frame():
        return pd.DataFrame(rng.normal(size=(48, 14)), columns=[f"c{i}" for i in range(14)])

    data = RealData(frame(), pd.DataFrame(), frame(), "c0", "regression")
    scores = metrics.stationary_utility(data, frame(), seed=11)
    assert scores["TSTR"].value == pytest.approx(-0.07907284339521525, abs=1e-10, rel=0)
    assert scores["Global Utility"].value == pytest.approx(0.932929763061806, abs=1e-10, rel=0)


def test_independent_evaluator_uses_configured_bh_level(monkeypatch):
    frame = pd.DataFrame({"E": [0, 1], "x": [1.0, 2.0]})
    monkeypatch.setattr(energy, "_crossfit_pair_residuals", lambda *a, **kw: (None, None, "ok"))
    monkeypatch.setattr(energy, "permutation_energy_test", lambda *a, **kw: (0.4, 0.075, 20, 20))
    for q, expected in [(0.05, set()), (0.1, {("x", 0, 1)})]:
        config = {
            "schema": {"environment_column": "E"}, "crossfit": {}, "gbdt": {},
            "energy_test": {"environment_label_permutations": 99, "q": q,
                            "deterministic_residual_cap_per_environment": 24},
        }
        result = energy.compute_signature(
            frame, reference=frame, schema=energy.ColumnSchema(("x",), frozenset(), ()),
            contexts={"x": []}, config=config, seed=11,
        )
        assert result.shifted == expected
