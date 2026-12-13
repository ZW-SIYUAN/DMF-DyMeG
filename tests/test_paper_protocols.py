from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg.data.real import _environment_table, _stationary
from dmf_dymeg.dymeg.plan import apply_route_policy
from dmf_dymeg.pipeline import experiments

PAPER = Path(__file__).resolve().parents[1] / "experiments" / "paper"


@pytest.mark.parametrize(("protocol", "fits", "samples"), [
    ("01_metric_validation/table1", 2142, 2142),
    ("02_generation_benchmark/cms", 612, 612),
    ("02_generation_benchmark/rme", 60, 60),
    ("02_generation_benchmark/srt", 84, 84),
    ("03_ablation/configurations", 795, 795),
    ("04_runtime/comparison", 84, 168),
    ("04_runtime/locality", 42, 84),
    ("06_direct_adaptation/cms", 240, 240),
])
def test_formal_protocols_expand_without_fetching_data(tmp_path, protocol, fits, samples):
    plan = experiments.plan(experiments.load(PAPER / f"{protocol}.yaml"), {}, data_root=tmp_path, download=True)
    assert (plan["units"], plan["sampling_runs"]) == (fits, samples)
    assert not list(tmp_path.iterdir())
    if protocol == "03_ablation/configurations":
        cms = [row for row in plan["cases"] if row["regime"] == "cms"]
        assert len(cms) == 144 and all(row["case_id"].startswith("pos_") for row in cms)
        assert sum(row["regime"] == "rme" for row in plan["cases"]) == 15
    if protocol == "04_runtime/comparison":
        case = next(row for row in plan["cases"] if row["case_id"] == "Electricity-timeblock_seed22")
        assert case["method_seeds"] == dict.fromkeys(("dymeg", "great", "paft", "grade"), 22)
        assert case["batches"] == [32, 16]


def test_paper_tables_resolve_their_original_pbs_policies():
    validation = experiments.load(PAPER / "01_metric_validation/table1.yaml")
    assert validation["evaluation"]["missing_policy"] == "legacy_zero_fill"
    assert "dymeg" not in validation["method_pool"]
    for regime in ("cms", "rme"):
        comparison = experiments.load(PAPER / f"02_generation_benchmark/{regime}_table.yaml")
        assert comparison["evaluation"]["missing_policy"] == "preserve"
        assert set(comparison["method_pool"]) == {"holdout", "great", "paft", "grade", "dymeg"}


def test_real_environment_source_is_removed_and_stationary_fills_use_training_only():
    raw = pd.DataFrame({"V11": ["Jan", "Apr", "Jul", "Oct"], "value": [4, 3, 2, 1], "Class": ["1", "0", "0", "1"]})
    payload = _environment_table("BankMarketing-season", raw, "Class")
    assert payload.columns.tolist() == ["E", "value", "target"]
    assert payload["E"].tolist() == [0, 1, 2, 3]

    frame = pd.DataFrame({"x": np.arange(100, dtype=float), "target": np.repeat(["x", "y"], 50)})
    frame.loc[::3, "x"] = np.nan
    data = _stationary(frame, "classification", (50, 10, 10), 11)
    assert [len(data.train), len(data.valid), len(data.test)] == [50, 10, 10]
    assert not data.train.isna().any().any()
    assert not data.test.isna().any().any()
    assert data.train.groupby("target").size().tolist() == [25, 25]


def test_routing_ablation_uses_same_seed_and_excludes_reference():
    gates = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0]], dtype=float)
    random = apply_route_policy(gates, "random_density_matched", seed=11)
    expected = np.random.default_rng(11 + 77_177).random((2, 4)) < 0.5
    np.testing.assert_array_equal(random[1:], expected)
    assert not random[0].any()
    np.testing.assert_array_equal(apply_route_policy(gates, "all_shifted", seed=11)[1:], np.ones((2, 4)))
    assert not apply_route_policy(gates, "all_shared", seed=11).any()


def test_real_case_runs_and_rejects_changed_input_on_resume(tmp_path):
    case = {"case_id": "example", "regime": "rme", "dataset_name": "Example", "task": "classification", "n_envs": 2}
    protocol = {
        "name": "real-test", "cases": [case], "methods": {"copy": {"adapter": "train_resample"}},
        "evaluation": {"practical": {"rf_estimators": 4, "b_perm": 5, "k_fold": 2}},
    }
    folder = tmp_path / "splits/rme/Example/11"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(24)
    frame = pd.DataFrame({
        "E": np.repeat([0, 1], 28), "feature": rng.normal(size=56),
        "target": np.tile(["a", "b"], 28),
    })
    for split in ("train", "valid", "test"):
        frame.to_csv(folder / f"{split}.csv", index=False)
    out = tmp_path / "outputs"
    assert experiments.run(protocol, {}, out, data_root=tmp_path) == {"completed": 1, "reused": 0, "failed": 0}
    scores = pd.read_csv(out / "raw-metrics.csv")
    assert set(scores["metric"]) == {"P-EF", "P-BS", "P-PC"}
    assert experiments.run(protocol, {}, out, data_root=tmp_path)["reused"] == 1
    frame.loc[0, "feature"] += 4
    frame.to_csv(folder / "train.csv", index=False)
    with pytest.raises(ValueError, match="different recipe or input"):
        experiments.run(protocol, {}, out, data_root=tmp_path)
