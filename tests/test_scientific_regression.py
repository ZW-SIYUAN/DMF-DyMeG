"""Small synthetic benchmarks computed independently with the original research functions."""

import json
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg import DyMeGConfig, MetricScore, evaluate_dmf
from dmf_dymeg.cli import main
from dmf_dymeg.data.scm import make_scm_case, sample_from_case
from dmf_dymeg.dmf import evaluate
from dmf_dymeg.dmf.signature import DShiftConfig
from dmf_dymeg.dymeg.context import _static_predictive_context, prepare_contexts
from dmf_dymeg.dymeg.decoding import ReferencePools
from dmf_dymeg.dymeg.plan import prepare_plan
from dmf_dymeg.pipeline import experiments

ROOT = Path(__file__).resolve().parents[1] / "experiments/paper/02_generation_benchmark"
METRICS = ("O-EF", "P-EF", "O-BS", "P-BS", "O-PC", "P-PC")


def tables(family, kind, seed, count):
    case = make_scm_case(
        graph_family=family, mechanism_family="nonlinear", n_vars=5, n_envs=3,
        shift_count=count, shift_type=kind, seed=seed,
    )
    return case, *(sample_from_case(case, samples_per_env=160, seed=seed + v) for v in (31, 73))


def scores(case, train, generated, policy="preserve", **kwargs):
    return evaluate_dmf(
        train, generated, oracle=case, seed=11, missing_policy=policy,
        practical=DShiftConfig(seed=11, k_fold=3, rf_estimators=10, b_perm=99),
        runtime={"n_jobs": 1, "default_estimators": 10, "residual_estimators": 8, "utility_estimators": 12},
        **kwargs,
    )


@pytest.mark.parametrize(("args", "expected"), [
    (("er", "coefficient", 11, 2),
     (1.0, 1.1086293891172967, 0.6666666666662222, 0.9090909090904131, 0.26031794185495777, 0.8170378927070379)),
    (("motif", "mixed", 22, 2),
     (0.9166666666666666, 1.1051473202516617, 0.9999999999995, 0.899999999999505, 0.8075477946699258, 0.8138831307799679)),
    (("er", "noise", 22, 1),
     (1.0, 0.9957848302748297, 0.9999999999995, 0.0, 0.4121711418306757, 0.6021505376344087)),
])
def test_six_raw_metrics(args, expected):
    case, train, generated = tables(*args)
    if case.shift_type == "coefficient":
        # Last-bit differences in sin can change a P-EF tree split for X1 in environment 2.
        # Match the rounded inputs used to compute this fixture's independent reference scores.
        train, generated = train.round(8), generated.round(8)
    result = scores(case, train, generated)
    assert set(result) == set(METRICS)
    assert all(x.status == "ok" for x in result.values())
    assert tuple(result[k].value for k in METRICS) == pytest.approx(expected, abs=1e-10, rel=0)


def test_empty_signature_end_to_end():
    inputs = tables("scale_free", "noise", 33, 0)
    components = {}
    original = scores(*inputs, diagnostics=components)
    legacy_components = {}
    legacy = scores(*inputs, policy="legacy_zero_fill", diagnostics=legacy_components)
    assert components == legacy_components
    assert components["Recall"] == MetricScore(None, "undefined", "real_signature_empty")
    # The original detector marked zero of the 15 synthetic slots as shifted.
    assert components["Practical Specificity"] == MetricScore(1.0, "ok")
    assert components["Oracle Specificity"].status == "ok"
    assert original["P-BS"] == MetricScore(None, "undefined", "real_signature_empty")
    assert legacy["P-BS"] == MetricScore(0.0, "imputed", "real_signature_empty")
    assert original["O-PC"].status == "undefined"
    assert {**original, "P-BS": legacy["P-BS"]} == legacy


def test_generation_reorders_the_projected_cyclic_context():
    # Two independent pairs of copies create cycles 0 <-> 2 and 1 <-> 3.
    i = np.arange(160)
    train = pd.DataFrame({"X0": i % 2, "X1": i // 2 % 2, "X2": i % 2, "X3": i // 2 % 2, "E": i // 80})
    config = DyMeGConfig.from_dict({
        "context": {"max_context_size": 1, "n_estimators": 8, "n_jobs": 1},
        "forest": {"n_estimators": 8, "n_jobs": 1},
    })
    raw = _static_predictive_context(train, config.context, seed=101)
    expected = np.zeros((4, 4), dtype=int)
    expected[0, 2] = expected[1, 3] = 1
    np.testing.assert_array_equal(raw, expected + expected.T)
    graph, projection, order = prepare_contexts(train, config.context, seed=101)
    np.testing.assert_array_equal(graph, expected)
    assert projection == [0, 2, 1, 3]
    assert order == [0, 1, 2, 3]
    plan = prepare_plan(train, config, seed=101)
    assert (plan.projection_order, plan.order) == (projection, order)
    assert plan.route_digest() == "c0abe4d21dcab1194fb3123dce8ddb13ecb142e30c0a8f95b35c576d85caace0"


def test_environment_fallback_uses_only_local_values():
    reference = pd.DataFrame({"E": [0, 1], "X0": [0., 9.]})
    pools = ReferencePools.fit(reference, mode="env")
    for env, expected in [(0, 0.), (1, 9.)]:
        assert pools.fallback(env, "X0", np.random.default_rng(0)) == expected


def test_single_scm_environment_has_no_support_or_profile_comparisons():
    case = make_scm_case(graph_family="motif", mechanism_family="nonlinear", n_vars=4,
                         n_envs=1, shift_count=0, shift_type="noise", seed=11)
    train = sample_from_case(case, samples_per_env=40, seed=12)
    sample = sample_from_case(case, samples_per_env=40, seed=13)
    components = {}
    result = scores(case, train, sample, diagnostics=components)
    assert len(components) == 4
    assert {k for k, v in result.items() if v.status == "ok"} == {"O-EF", "P-EF"}
    missing = MetricScore(None, "not_applicable", "no_environment_pairs")
    assert all(value == missing for value in components.values())
    assert all(result[k] == missing for k in METRICS[2:])


def test_holdout_precision_boundary_and_environment_seeds(monkeypatch):
    case, train, sample = tables("er", "coefficient", 11, 2)
    original_ci = evaluate.local_markov_ci_score
    original_signature = evaluate.practical_signatures
    observed = []

    def capture_ci(frame, *args, **kwargs):
        observed.append(kwargs["seed"])
        expected = sample.loc[sample.E.eq(frame.E.iloc[0])]
        pd.testing.assert_frame_equal(frame, expected, check_exact=True, check_like=True)
        return original_ci(frame, *args, **kwargs)

    def capture_signature(real, generated, *args, **kwargs):
        for actual, original in [(real, train), (generated, sample)]:
            expected = pd.read_csv(StringIO(original.to_csv(index=False)))
            assert not original.equals(expected)
            pd.testing.assert_frame_equal(actual, expected, check_exact=True, check_like=True)
        return original_signature(real, generated, *args, **kwargs)

    monkeypatch.setattr(evaluate, "local_markov_ci_score", capture_ci)
    monkeypatch.setattr(evaluate, "practical_signatures", capture_signature)
    components = {}
    result = scores(case, train, sample, signature_source="paper_csv", structural_seed=101, diagnostics=components)
    assert observed == [101, 102, 103]
    assert set(components) == {"PMSR", "Recall", "Oracle Specificity", "Practical Specificity"}
    for axis, recall, specificity in (("O-BS", "PMSR", "Oracle Specificity"),
                                      ("P-BS", "Recall", "Practical Specificity")):
        a, b = components[recall].value, components[specificity].value
        assert result[axis].value == pytest.approx(2 * a * b / (a + b + 1e-12))


@pytest.mark.parametrize(("args", "multiplier", "count", "digest"), [
    (("er", "coefficient", 11, 2), 1.25, 3, "0e3fd2446efca0d35ac726fc29fcc8981cd39028a3543c7132393acac3e807df"),
    (("motif", "mixed", 22, 2), 1.25, 1, "1be57c56d17abdd767e06f9f08eeaa2f16b1cf9c34bf9c6369eec219119f943e"),
    (("er", "mixed", 7, 2), 1.25, 3, "4d95fabe6bf222cec17785459b04ceceb91fc477571a6dafed49c51de769ecf3"),
    (("er", "mixed", 7, 2), 1.0, 4, "d377f481b8126a934dc307c36c75952415d5d174562dee49a424f301e932c658"),
])
def test_order_and_gate_locations(args, multiplier, count, digest):
    _, train, _ = tables(*args)
    config = DyMeGConfig.from_dict({
        "context": {"n_estimators": 16, "n_jobs": 1}, "forest": {"n_estimators": 16, "n_jobs": 1},
        "gate": {"threshold_multiplier": multiplier},
    })
    plan = prepare_plan(train, config, seed=101023)
    assert not plan.gates[0].any()
    assert plan.routing_stats()["gate_density"] == count / 10
    assert plan.route_digest() == digest


@pytest.mark.parametrize("regime", ["cms", "rme", "srt"])
def test_paper_recipe_matches_expanded_protocol(regime):
    protocol = experiments.load(ROOT / f"{regime}.yaml")
    for case in experiments._cases(protocol):
        options = experiments._method_spec(protocol, case, "dymeg")
        preset = DyMeGConfig.paper(regime, dataset=case.get("dataset_name"))
        assert preset == DyMeGConfig.from_dict(options["config"])
    assert DyMeGConfig.paper(regime) == DyMeGConfig.from_dict(protocol["methods"]["dymeg"]["config"])


def test_cli_dymeg_preflight_without_datasets(monkeypatch, capsys):
    from importlib import util

    installed = util.find_spec
    def simulate(name, *args, **kwargs):
        if name in {"torch", "transformers", "peft"}:
            return object()
        return None if name == "datasets" else installed(name, *args, **kwargs)

    monkeypatch.setattr(util, "find_spec", simulate)
    assert main(["run", str(ROOT / "cms.yaml"), "--method", "dymeg", "--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ready"] and result["methods"] == {"dymeg": None} and result["units"] == 153
