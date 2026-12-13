import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg.audits import gate
from dmf_dymeg.data.scm import make_scm_case
from dmf_dymeg.dymeg.plan import DyMeGConfig, GenerationPlan, prepare_plan
from dmf_dymeg.pipeline import experiments

PAPER = Path(__file__).resolve().parents[1] / "experiments" / "paper"


def test_gate_interval_uses_central_95_percent_of_finite_draws():
    assert gate._interval(np.r_[np.nan, np.arange(41), np.inf]) == pytest.approx((1, 39))


def _fixture():
    case = dict(
        graph_family="motif",
        mechanism_family="nonlinear",
        n_vars=4,
        n_envs=3,
        shift_count=2,
        shift_target_kind="roots",
        shift_type="noise",
        seed=19,
    )
    scm = make_scm_case(**case)
    # This motif has only one root. The requested second change cannot be injected.
    plan = GenerationPlan(
        np.zeros((4, 4)),
        list(range(4)),
        list(range(4)),
        np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float),
    )
    return plan, scm, dict(case_id="example", shift_mode="positive", **case)


def test_exact_count_is_per_case_and_does_not_use_reference():
    plan, truth, case = _fixture()
    slots, record = gate.audit_case(
        plan,
        truth,
        case,
        index=8,
        seed=77,
        representative_seed=123,
        recorded={"gate_density": 0.25, "order_and_gate_sha256": plan.route_digest(), "route_policy": "mmd"},
    )
    assert record["verification"] == "order_and_gates"
    assert record["true_gate_count"] == 2
    learned = slots[slots.method == gate.LEARNED]
    assert list(learned.environment.unique()) == [1, 2]
    assert learned.shift_count.eq(2).all() and learned.actual_shift_targets_per_env.eq(1).all()
    assert (learned.target_role.eq("root") == learned.target.eq(0)).all()
    assert learned.outcome.value_counts().to_dict() == {"tp": 1, "fp": 1, "fn": 1, "tn": 5}
    controls = slots.groupby("method").prediction.sum()
    assert controls["density_matched_random_rep0"] == controls[gate.LEARNED] == 2
    assert (controls["all_closed"], controls["all_open"]) == (0, 8)
    for seed in range(30):
        assert gate.exact_count(8, 2, seed).sum() == 2
    scores = gate.measures([1, 1, 1, 5])
    assert scores["f1"] == 0.5 and scores["fpr"] == pytest.approx(1 / 6)
    empty = gate.measures([0, 0, 0, 8])
    assert np.isnan(empty["precision"]) and np.isnan(empty["f1"]) and np.isnan(empty["recall"])
    assert empty["fpr"] == 0


@pytest.mark.parametrize(
    "record",
    [
        {"gate_density": 0.5, "route_policy": "mmd"},
        {"gate_density": 0.25, "order_and_gate_sha256": "other", "route_policy": "mmd"},
    ],
)
def test_mismatched_record_blocks_gate_attribution(record):
    with pytest.raises(ValueError, match="Reconstructed"):
        gate.audit_case(*_fixture(), index=0, seed=11, representative_seed=11, recorded=record)


def test_gate_protocol_trains_no_generator_and_validates_resume(tmp_path, monkeypatch):
    spec = experiments.load(PAPER / "07_gate_audit/cms.yaml")
    preview = experiments.plan(spec, {})
    assert preview["ready"] and preview["units"] == 153 and preview["sampling_runs"] == 0
    audit = spec["audit"]
    audit.update(random_repeats=8, bootstrap_repeats=15)
    source = audit["sources"]["cms"]["protocol"]
    source["case_defaults"].update(n_vars=4, n_envs=3, samples_per_env=36)
    settings = source["methods"]["dymeg"]["config"]
    settings["forest"]["n_estimators"] = settings["context"]["n_estimators"] = 3
    settings["gate"].update(max_samples=15, null_splits=3)
    monkeypatch.setattr(experiments, "_generate", lambda *a: pytest.fail("generator invoked"))
    selected = ["noshift_er_s11", "pos_sc1_motif_noise_roots_s11"]
    first = experiments.run(spec, {}, tmp_path, selected=selected[:1])
    assert first == {"completed": 1, "reused": 0, "failed": 0}
    assert pd.read_csv(tmp_path / "reconstruction.csv").case_index.item() == 72
    second = experiments.run(spec, {}, tmp_path, selected=selected)
    assert second == {"completed": 1, "reused": 1, "failed": 0}
    slots = pd.read_csv(tmp_path / "gate-slots.csv")
    assert len(slots) == 2 * 2 * 4 * 4
    assert not (tmp_path / "adtm.csv").exists()
    summary = pd.read_csv(tmp_path / "random-summary.csv")
    p = summary.query("dimension == 'pool' and group == 'positive'").p_as_good_or_better.dropna()
    assert (p >= 1 / 9).all()
    record = json.loads((tmp_path / selected[0] / "dymeg" / "metrics.json").read_text())
    assert record["method_seed"] == 101023 and record["mmd_seed"] == 101046
    (tmp_path / selected[0] / "dymeg" / "gate-slots.csv").write_text("changed")
    with pytest.raises(ValueError, match="artifact has changed"):
        experiments.run(spec, {}, tmp_path, selected=selected)


def test_optional_source_checks_the_fitted_route_locations(tmp_path, monkeypatch):
    spec = experiments.load(PAPER / "07_gate_audit/cms.yaml")
    audit = spec["audit"]
    audit.update(bootstrap_repeats=10, random_repeats=5)
    protocol = audit["sources"]["cms"]["protocol"]
    protocol["case_defaults"].update(n_vars=4, n_envs=3, samples_per_env=32, generation_samples_per_env=32)
    protocol["evaluation"]["enabled"] = False
    config = protocol["methods"]["dymeg"]["config"]
    config["forest"]["n_estimators"] = config["context"]["n_estimators"] = 2
    config["gate"]["null_splits"] = 2
    selected = ["pos_sc2_motif_noise_roots_s11"]

    # Supply a deterministic fixture at the generator boundary, without a language model.
    def fixture(data, case, options, seed, *args):
        plan = prepare_plan(data.schema.encode(data.train), DyMeGConfig.from_dict(options["config"]), seed=seed)
        return {0: data.train}, {
            **plan.routing_stats(),
            "order_and_gate_sha256": plan.route_digest(),
            "route_policy": "mmd",
        }

    monkeypatch.setattr(experiments, "_adapter_issue", lambda *args: None)
    monkeypatch.setattr(experiments, "_generate", fixture)
    source = tmp_path / "source"
    assert experiments.run(protocol, {}, source, selected=selected, only="dymeg")["completed"] == 1
    output = tmp_path / "verified"
    assert experiments.run(spec, {}, output, sources={"cms": source}, selected=selected)["completed"] == 1
    assert pd.read_csv(output / "reconstruction.csv").verification.item() == "order_and_gates"
    with pytest.raises(ValueError, match="different protocol"):
        experiments.run(spec, {}, output, selected=selected)
